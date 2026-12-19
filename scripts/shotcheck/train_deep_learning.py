"""
Shotcheck deep learning model: ResNet-50 transfer learning (runs on Colab, needs torch + torchvision).

Transfer learning (CV I): an ImageNet ResNet-50 already knows faces, bodies and rooms; shot scale is
a question about how big those things are in the frame, so a new 5-class head on top of its features
should get most of the way. Three freeze modes are compared:
  - features: whole backbone frozen, only the new head trains (feature extraction)
  - partial:  stem and layer1-3 frozen, layer4 + head train (same split as the UAV Faster R-CNN)
  - full:     everything trains (fine-tuning, wants a lower learning rate)
Frozen layers also keep their BatchNorm statistics frozen (eval mode), otherwise the running means
drift toward CineScale even though the weights are frozen.

Augmentation on TRAIN ONLY. Domain rule: nothing that changes scale. RandomResizedCrop, zoom and
crops make a medium shot look like a close-up while keeping the medium label, so they are banned.
Allowed: horizontal flip, color jitter, random grayscale (many CineScale films are black and white,
generated stills are color, so the model should not tie scale to color), small rotation.
Frames are resized to a fixed 224 x 384 without cropping, so the whole composition stays in.

Loss: class-weighted cross-entropy (weights from train frequencies). Optimizer: AdamW, cosine decay.
Early stopping on val macro-F1.

Focused experiment (2026-12-10; every option defaults to the original behaviour). The first A100 run
peaked after epoch 1 of full fine-tuning and then overfit, with the cosine schedule set for 15 epochs
still at 90% of its peak when early stopping ended the run. Three options target that:
  - head_lr: discriminative learning rates. The new head is random and should learn fast; the
    pretrained backbone should barely move. Two AdamW parameter groups instead of one LR for both.
  - schedule "warmup_cosine" / "one_cycle": stepped per batch over schedule_epochs, so the decay
    happens inside the epochs that are actually run. one_cycle with SGD + momentum is the course's
    comparison against Adam.
  - frames_per_shot: 13,596 train frames are only 2,315 shots (2,195 with 6 near-identical frames), so
    an epoch shows each shot ~6 times. k = 1 draws one random frame per shot, a new draw every epoch. Checkpoint goes to models/ (on Drive when run from the notebook) and
its sha256, parameter count and inference ms/image are logged through save_results.

Anime extension (2026-12-18, every option defaults to the original behaviour):
  - device: CUDA, then Apple's GPU (MPS), then CPU, so the anime runs train on the Mac.
  - init_checkpoint: start from a saved shotcheck model (sequential transfer, ImageNet -> live-action
    -> anime). The 5-class head is kept: same classes, same meaning, so it is a warm start.
  - domain: a prefix for every file name ("anime" -> models/shotcheck_anime_resnet50_*.pt and
    data/outputs/shotcheck_anime_deep_learning_train_*.json), so anime runs can never overwrite or
    join the live-action rows (evaluate.py globs shotcheck_resnet50_*.pt).
  - keep_checkpoint=False: experiment runs keep their results JSON but write no 94 MB checkpoint.
  - adapt_batchnorm: AdaBN, BatchNorm running statistics recomputed on target-domain images with no
    labels and no gradients, a diagnostic for where the domain shift sits.
"""

import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from scripts.shotcheck.frames import load_frame, resolve_frame
from scripts.shotcheck.labels import SCALE5
from scripts.shotcheck.make_dataset import load_split
from scripts.shotcheck.scorecard import file_sha256, score
from src.almighty.runlog import ROOT, save_results

MODELS_DIR = ROOT / "models"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CODE_FILES = ["scripts/shotcheck/labels.py", "scripts/shotcheck/make_dataset.py",
              "scripts/shotcheck/frames.py", "scripts/shotcheck/scorecard.py",
              "scripts/shotcheck/train_deep_learning.py"]

# Top-level ResNet children that stay frozen in each mode.
FREEZE_PLANS = {
    "features": ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4"),
    "partial": ("conv1", "bn1", "layer1", "layer2", "layer3"),
    "full": (),
}
# Transforms that change apparent shot scale. Never allowed in any pipeline here.
SCALE_CHANGING = (transforms.RandomResizedCrop, transforms.RandomCrop, transforms.CenterCrop,
                  transforms.FiveCrop, transforms.TenCrop, transforms.RandomAffine,
                  transforms.RandomPerspective)


@dataclass
class TrainConfig:
    freeze: str = "partial"
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 15
    patience: int = 3
    batch_size: int = 64
    image_size: tuple = (224, 384)
    num_workers: int = 8
    pretrained: bool = True
    seed: int = 0
    max_train: int | None = None   # cap the train frames for a quick smoke run
    head_lr: float | None = None   # None = one LR for every parameter; else the head's LR (lr = backbone)
    optimizer: str = "adamw"       # "adamw" or "sgd" (momentum 0.9, Nesterov)
    schedule: str = "cosine_epochs"  # "cosine_epochs" (per epoch over `epochs`), "warmup_cosine", "one_cycle"
    schedule_epochs: int | None = None  # horizon of the per-batch schedules; None = epochs
    warmup_frac: float = 0.1       # warmup_cosine only; one_cycle uses its standard 30% ramp
    frames_per_shot: int | None = None  # None = every frame each epoch; k = k random frames per shot
    tag: str = ""                  # experiment runs: files are named resnet50_{freeze}_{tag}
    domain: str = ""               # "" = live-action; "anime" prefixes every file name
    init_checkpoint: str | None = None  # start from this shotcheck checkpoint instead of ImageNet
    keep_checkpoint: bool = True   # False: no .pt written (experiment runs), results JSON only

    @property
    def run_name(self) -> str:
        return f"{self.freeze}_{self.tag}" if self.tag else self.freeze

    @property
    def name(self) -> str:
        return f"{self.domain}_resnet50_{self.run_name}" if self.domain else f"resnet50_{self.run_name}"


def checkpoint_path(run_name: str, domain: str = "") -> Path:
    prefix = f"{domain}_" if domain else ""
    return MODELS_DIR / f"shotcheck_{prefix}resnet50_{run_name}.pt"


def pick_device() -> torch.device:
    """CUDA (Colab A100), then Apple's GPU (MPS, the Mac), then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(0) if device.type == "cuda" else device.type


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)   # also seeds MPS
    torch.cuda.manual_seed_all(seed)


# --- data -----------------------------------------------------------------------------------

def build_transforms(image_size=(224, 384), train: bool = False):
    """Fixed resize (no crop), then train-only augmentations, then ImageNet normalization."""
    steps = [transforms.Resize(tuple(image_size))]
    if train:
        steps += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomRotation(degrees=5),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    pipeline = transforms.Compose(steps)
    assert not any(isinstance(t, SCALE_CHANGING) for t in pipeline.transforms)
    return pipeline


class FrameDataset(Dataset):
    """Frames from a split DataFrame (path, label5) or a plain list of image paths (label -1)."""

    def __init__(self, paths: list, labels: list[str] | None, transform, root=None):
        self.paths = [resolve_frame(p, root) for p in paths]
        self.targets = [SCALE5.index(y) for y in labels] if labels is not None else [-1] * len(paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = Image.fromarray(load_frame(self.paths[i]))
        return self.transform(image), self.targets[i]


class ShotSampler(torch.utils.data.Sampler):
    """k random frames per shot, shuffled; a new draw each epoch (call set_epoch), seeded."""

    def __init__(self, groups: list, k: int, seed: int = 0):
        by_shot: dict = {}
        for i, g in enumerate(groups):
            by_shot.setdefault(g, []).append(i)
        self.shots, self.k, self.seed, self.epoch = list(by_shot.values()), k, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self):
        return sum(min(self.k, len(s)) for s in self.shots)

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        picks = [int(i) for s in self.shots for i in rng.choice(s, size=min(self.k, len(s)), replace=False)]
        return iter(rng.permutation(picks).tolist())


def shot_ids(df: pd.DataFrame) -> list[str]:
    return [f"{s}/{f}/{n}" for s, f, n in zip(df["source"], df["film"], df["shot"])]


def class_weights(labels: list[str]) -> torch.Tensor:
    """n / (k * count_c): the inverse-frequency weights sklearn calls 'balanced'.
    A class missing from train is counted once so its weight stays finite."""
    counts = np.array([max(1, sum(1 for y in labels if y == c)) for c in SCALE5], dtype=float)
    return torch.tensor(len(labels) / (len(SCALE5) * counts), dtype=torch.float32)


# --- model ----------------------------------------------------------------------------------

def build_model(freeze: str = "partial", pretrained: bool = True, n_classes: int = len(SCALE5)) -> nn.Module:
    """ResNet-50, ImageNet weights, new n_classes head, the chosen children frozen."""
    if freeze not in FREEZE_PLANS:
        raise ValueError(f"freeze must be one of {list(FREEZE_PLANS)}, got {freeze!r}")
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    net = models.resnet50(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, n_classes)
    for name in FREEZE_PLANS[freeze]:
        for p in getattr(net, name).parameters():
            p.requires_grad = False
    return net


def model_path(path: str | Path) -> Path:
    """Checkpoint paths in configs are stored relative to the repo, so results JSONs hold no home folder."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def read_checkpoint(path: str | Path) -> dict:
    """A shotcheck checkpoint on CPU, refusing one trained on other classes."""
    ckpt = torch.load(model_path(path), map_location="cpu", weights_only=True)
    if list(ckpt["classes"]) != SCALE5:
        raise ValueError(f"{path} has classes {ckpt['classes']}, expected {SCALE5}")
    return ckpt


def init_from_checkpoint(net: nn.Module, path: str | Path) -> None:
    """Load every weight, head included, from a shotcheck checkpoint. requires_grad is untouched,
    so the freeze plan set by build_model still holds."""
    net.load_state_dict(read_checkpoint(path)["state_dict"])


@torch.no_grad()   # not inference_mode: the BatchNorm buffers are updated in place
def adapt_batchnorm(net: nn.Module, loader, device) -> nn.Module:
    """AdaBN (Li et al., 2016): replace every BatchNorm layer's running mean and variance with the
    plain average over the target images in `loader` (labels unused, no weights change).
    momentum=None makes PyTorch keep a cumulative average instead of an exponential one."""
    bns = [m for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    net.eval()
    for m in bns:
        m.train()
    for images, _ in loader:
        net(images.to(device, non_blocking=True))
    for m, mom in zip(bns, saved):
        m.momentum = mom
    return net.eval()


def set_train_mode(net: nn.Module, freeze: str) -> None:
    """train() for the trainable part, eval() for frozen children so their BatchNorm stats stay put."""
    net.train()
    for name in FREEZE_PLANS[freeze]:
        getattr(net, name).eval()


def count_params(net: nn.Module) -> dict:
    return {"total": sum(p.numel() for p in net.parameters()),
            "trainable": sum(p.numel() for p in net.parameters() if p.requires_grad)}


def param_groups(net: nn.Module, cfg: TrainConfig) -> list[dict]:
    """One group at cfg.lr, or (discriminative) the head at cfg.head_lr and the backbone at cfg.lr."""
    head = [p for p in net.fc.parameters() if p.requires_grad]
    body = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("fc.")]
    if cfg.head_lr is None:
        return [{"params": head + body, "lr": cfg.lr, "name": "all"}]
    return [{"params": head, "lr": cfg.head_lr, "name": "head"}] + (
        [{"params": body, "lr": cfg.lr, "name": "backbone"}] if body else [])


def make_optimizer(groups: list[dict], cfg: TrainConfig):
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=0.9, nesterov=True, weight_decay=cfg.weight_decay)
    raise ValueError(f"optimizer must be adamw or sgd, got {cfg.optimizer!r}")


def make_scheduler(optimizer, cfg: TrainConfig, steps_per_epoch: int):
    """(scheduler, per_batch, total_batches). cosine_epochs is the original per-epoch schedule."""
    import math
    if cfg.schedule == "cosine_epochs":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs), False, cfg.epochs
    total = max(1, (cfg.schedule_epochs or cfg.epochs) * steps_per_epoch)
    if cfg.schedule == "warmup_cosine":
        warmup = max(1, int(cfg.warmup_frac * total))
        def factor(step):
            if step < warmup:
                return (step + 1) / warmup
            return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor), True, total
    if cfg.schedule == "one_cycle":
        return torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[g["lr"] for g in optimizer.param_groups],
                                                   total_steps=total), True, total
    raise ValueError(f"unknown schedule {cfg.schedule!r}")


def train_step(net, images, targets, optimizer, loss_fn, device) -> float:
    """One forward/backward/update. bfloat16 autocast on GPU (A100), full precision on CPU."""
    images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        loss = loss_fn(net(images), targets)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


@torch.inference_mode()
def predict_loader(net, loader, device) -> list[str]:
    net.eval()
    out = []
    for images, _ in loader:
        logits = net(images.to(device, non_blocking=True))
        out += [SCALE5[i] for i in logits.argmax(dim=1).tolist()]
    return out


@torch.inference_mode()
def time_inference(net, image_size, device, n: int = 50) -> float:
    """Forward-pass ms per image at batch size 1 (what one grading call costs), after warm-up."""
    net.eval()
    x = torch.randn(1, 3, *image_size, device=device)
    for _ in range(5):
        net(x)
    synchronize(device)
    t0 = time.perf_counter()
    for _ in range(n):
        net(x)
    synchronize(device)
    return (time.perf_counter() - t0) / n * 1000


# --- training -------------------------------------------------------------------------------

def train(cfg: TrainConfig | None = None, train_df: pd.DataFrame | None = None,
          val_df: pd.DataFrame | None = None, root=None, out_path: str | Path | None = None,
          log: bool = True) -> dict:
    """Train one ResNet-50 run, keep the best epoch by val macro-F1, save the checkpoint."""
    cfg = cfg or TrainConfig()
    t_start = time.time()
    seed_everything(cfg.seed)
    device = pick_device()
    train_df = load_split("train") if train_df is None else train_df
    val_df = load_split("val") if val_df is None else val_df
    if cfg.max_train:
        train_df = train_df.sample(n=min(cfg.max_train, len(train_df)), random_state=cfg.seed)

    workers = min(cfg.num_workers, os.cpu_count() or 1)
    g = torch.Generator().manual_seed(cfg.seed)
    sampler = ShotSampler(shot_ids(train_df), cfg.frames_per_shot, cfg.seed) if cfg.frames_per_shot else None
    train_loader = DataLoader(
        FrameDataset(list(train_df["path"]), list(train_df["label5"]), build_transforms(cfg.image_size, True), root),
        batch_size=cfg.batch_size, shuffle=sampler is None, sampler=sampler,
        generator=g if sampler is None else None, num_workers=workers,
        pin_memory=device.type == "cuda", drop_last=False, persistent_workers=workers > 0)
    val_loader = DataLoader(
        FrameDataset(list(val_df["path"]), list(val_df["label5"]), build_transforms(cfg.image_size, False), root),
        batch_size=cfg.batch_size * 2, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda")

    net = build_model(cfg.freeze, cfg.pretrained and not cfg.init_checkpoint)
    if cfg.init_checkpoint:
        init_from_checkpoint(net, cfg.init_checkpoint)
    net = net.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(list(train_df["label5"])).to(device))
    optimizer = make_optimizer(param_groups(net, cfg), cfg)
    scheduler, per_batch, total_batches = make_scheduler(optimizer, cfg, len(train_loader))

    history, best, best_state, stale, batches = [], -1.0, None, 0, 0
    for epoch in range(1, cfg.epochs + 1):
        # "lr" is the backbone's (or the only group's) LR at the start of the epoch, as before.
        t0, lr, head_lr = time.time(), optimizer.param_groups[-1]["lr"], optimizer.param_groups[0]["lr"]
        if sampler is not None:
            sampler.set_epoch(epoch)
        set_train_mode(net, cfg.freeze)
        losses = []
        for x, y in train_loader:
            losses.append(train_step(net, x, y, optimizer, loss_fn, device))
            if per_batch and batches < total_batches - 1:   # OneCycleLR raises past its last step
                scheduler.step()
            batches += 1
        if not per_batch:
            scheduler.step()
        val = score(list(val_df["label5"]), predict_loader(net, val_loader, device))
        if device.type == "mps":
            # The val pass (batch 2x) and training keep separate cached buffers; on the 16 GB Mac
            # holding both put the process at 11 GB and into swap (2026-12-18). Results unchanged.
            torch.mps.empty_cache()
        f1 = val["scale5"]["macro_f1"]
        history.append({"epoch": epoch, "lr": lr, **({"head_lr": head_lr} if cfg.head_lr is not None else {}),
                        "train_loss": round(float(np.mean(losses)), 4), "train_frames": len(train_loader.dataset)
                        if sampler is None else len(sampler),
                        "val_macro_f1": f1, "val_accuracy": val["scale5"]["accuracy"],
                        "seconds": round(time.time() - t0, 1)})
        print(history[-1])
        if f1 > best:
            best, stale = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                print(f"early stop: val macro-F1 has not improved for {cfg.patience} epochs")
                break

    net.load_state_dict(best_state)
    if cfg.keep_checkpoint:
        out_path = Path(out_path or checkpoint_path(cfg.run_name, cfg.domain))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "config": asdict(cfg), "classes": SCALE5,
                    "best_val_macro_f1": best}, out_path)
    else:
        out_path = None
    result = {
        "checkpoint": str(out_path) if out_path else None,
        "checkpoint_sha256": file_sha256(out_path) if out_path else None,
        "best_val_macro_f1": best, "history": history, "epochs_run": len(history), "params": count_params(net),
        "ms_per_image_forward": round(time_inference(net, cfg.image_size, device), 3),
        "device": device_name(device),
        "init_checkpoint_sha256": file_sha256(model_path(cfg.init_checkpoint)) if cfg.init_checkpoint else None,
    }
    if log:
        best_val = score(list(val_df["label5"]), predict_loader(net, val_loader, device))
        prefix = f"{cfg.domain}_" if cfg.domain else ""
        save_results(
            f"shotcheck_{prefix}deep_learning_train_{cfg.run_name}", stage="shotcheck", model=cfg.name, split="val",
            n={"train_frames": len(train_df), "val_frames": len(val_df)},
            metrics={"best_val_macro_f1": best, "val": best_val, "history": history},
            code_files=CODE_FILES, config=asdict(cfg), seed=cfg.seed, seconds=time.time() - t_start,
            extra={k: result[k] for k in ("checkpoint_sha256", "params", "ms_per_image_forward", "device",
                                          "init_checkpoint_sha256", "epochs_run")}
            | {"checkpoint": os.path.relpath(out_path, ROOT) if out_path else None},
        )
    saved = f"saved {out_path} sha256 {result['checkpoint_sha256'][:12]}" if out_path else "no checkpoint kept"
    print(f"best val macro-F1 {best:.4f}; {saved}")
    return result


# --- grading with a trained checkpoint --------------------------------------------------------

def load_checkpoint(path: str | Path, device=None) -> tuple[nn.Module, dict]:
    """Rebuild the network from a checkpoint (no ImageNet download needed)."""
    device = device or pick_device()
    ckpt = read_checkpoint(path)
    net = build_model(ckpt["config"]["freeze"], pretrained=False)
    net.load_state_dict(ckpt["state_dict"])
    return net.to(device).eval(), ckpt["config"]


def predict_paths(checkpoint: str | Path, paths: list, root=None, batch_size: int = 128,
                  num_workers: int = 8) -> tuple[list[str], dict]:
    """Shot-scale labels for frames or generated stills, plus timing and parameter info."""
    device = pick_device()
    net, cfg = load_checkpoint(checkpoint, device)
    loader = DataLoader(FrameDataset(paths, None, build_transforms(cfg["image_size"], False), root),
                        batch_size=batch_size, shuffle=False,
                        num_workers=min(num_workers, os.cpu_count() or 1), pin_memory=device.type == "cuda")
    t0 = time.time()
    preds = predict_loader(net, loader, device)
    info = {"params": count_params(net), "config": cfg,
            "ms_per_image_end_to_end": round((time.time() - t0) / max(1, len(paths)) * 1000, 3),
            "ms_per_image_forward": round(time_inference(net, cfg["image_size"], device), 3),
            "device": device_name(device),
            "checkpoint_sha256": file_sha256(checkpoint)}
    return preds, info


def main():
    freeze = os.environ.get("SHOTCHECK_FREEZE", "partial")
    lr = float(os.environ.get("SHOTCHECK_LR", 1e-4))
    train(TrainConfig(freeze=freeze, lr=lr))


if __name__ == "__main__":
    main()
