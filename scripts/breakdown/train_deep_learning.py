"""
Breakdown stage, DEEP LEARNING model: ModernBERT fine-tuned as a multitask sequence labeler.

ModernBERT-base (answerdotai/ModernBERT-base, 149M parameters, 8,192-token context, Apache 2.0,
Warner et al. 2024) is a BERT-style encoder. A window of consecutive units from one film is packed
into one sequence, [CLS] unit [SEP] unit [SEP] ..., and four linear heads read the hidden state at
the first token of every unit:

  boundary (2)   does a new scene start at this unit
  int_ext  (3)   INT / EXT / INT/EXT of the unit's scene
  tod      (2)   DAY / NIGHT of the unit's scene
  shot     (3)   close / medium / wide, only where a camera direction gave a weak label

Missing labels are masked out of the loss (ignore index -100). Class-weighted cross-entropy, because
~10% of units are boundaries and close shots outnumber wide ~7 to 1. Transfer learning modes, as
taught in CV I / NLP I: "head" (frozen backbone, feature extraction), "partial" (embeddings and the
first N encoder layers frozen), "full" (everything trained, lower LR).

A unit's boundary decision needs the unit before it, so the first unit of a window (unless it is a
film's first unit) is masked in training and ignored at inference; inference windows overlap by half
so every unit is scored with left context. Scene labels are scored per gold scene by averaging the
unit probabilities in that scene. The boundary threshold is tuned on val (F1 within +-1 unit).

Runs on Colab A100 (notebooks/breakdown_train.ipynb). The CPU mini-fit test in
tests/test_breakdown_dl.py uses a tiny random-weight config so nothing is downloaded.
"""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from scripts.breakdown.build_features import load_scenes, load_units
from scripts.breakdown.metrics import boundary_scores
from scripts.breakdown.train_classical import INT_EXT, SHOTS, TOD, _per_film
from scripts.breakdown.train_naive import PREDS

IGNORE = -100
HEADS = {"boundary": 2, "int_ext": 3, "tod": 2, "shot": 3}
LABELS = {"int_ext": INT_EXT, "tod": TOD, "shot": SHOTS}


@dataclass
class Config:
    model_name: str = "answerdotai/ModernBERT-base"
    max_len: int = 512
    unit_max_tokens: int = 48
    batch_size: int = 16
    lr: float = 3e-5
    epochs: int = 1
    freeze: str = "partial"          # head | partial | full
    freeze_layers: int = 11          # encoder layers frozen in "partial" (ModernBERT-base has 22)
    warmup_ratio: float = 0.06
    max_train_films: int | None = None
    eval_every: int = 2000
    eval_films: int = 40
    seed: int = 0
    run_name: str = "deep_learning"   # names preds, checkpoint and log, so sweep runs do not overwrite
    predict: int = 1                  # 0 for the mini-fit gate: train and log only, skip full val/test prediction
    allow_cpu: int = 0                # full fine-tuning belongs on the A100; 1 only for debugging


# --- data ------------------------------------------------------------------------------------

def unit_labels(units: pd.DataFrame, scenes: pd.DataFrame) -> pd.DataFrame:
    """Attach per-unit label ids. Scene labels are copied to every unit of the scene."""
    s = scenes.set_index(["film", "scene"])[["int_ext", "tod"]]
    df = units.join(s, on=["film", "scene"])
    out = pd.DataFrame({"boundary": df["boundary"].astype(int)})
    for task, labels in LABELS.items():
        idx = {lab: k for k, lab in enumerate(labels)}
        out[task] = df[task].map(idx).fillna(IGNORE).astype(int)
    return out


def tokenize_units(units: pd.DataFrame, tokenizer, unit_max_tokens: int) -> list[list[int]]:
    enc = tokenizer(units["text"].tolist(), add_special_tokens=False, truncation=True,
                    max_length=unit_max_tokens)["input_ids"]
    return [ids if ids else [tokenizer.unk_token_id] for ids in enc]


def make_windows(units: pd.DataFrame, max_len: int, unit_max_tokens: int, overlap: bool) -> list[np.ndarray]:
    """Row-index windows of consecutive units within a film. Each unit costs its tokens + 1 [SEP]."""
    windows = []
    budget = max_len - 1  # [CLS]
    for _, idx in units.groupby("film", sort=False).indices.items():
        n = len(idx)
        start = 0
        while start < n:
            end, used = start, 0
            while end < n and used + unit_max_tokens + 1 <= budget:
                used += unit_max_tokens + 1
                end += 1
            end = max(end, start + 1)
            windows.append(idx[start:end])
            if end >= n:
                break
            start = start + max(1, (end - start) // 2) if overlap else end
    return windows


def pack(window: np.ndarray, token_ids: list[list[int]], tokenizer) -> tuple[list[int], list[int]]:
    ids, markers = [tokenizer.cls_token_id], []
    for r in window:
        markers.append(len(ids))
        ids.extend(token_ids[r])
        ids.append(tokenizer.sep_token_id)
    return ids, markers


def collate(batch: list[tuple[list[int], list[int], np.ndarray]], pad_id: int, labels: pd.DataFrame | None,
            units_i: np.ndarray):
    """Pad a batch. Returns tensors plus the unit row index behind every marker."""
    L = max(len(ids) for ids, _, _ in batch)
    input_ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    attn = torch.zeros((len(batch), L), dtype=torch.long)
    m_batch, m_pos, rows, first = [], [], [], []
    for b, (ids, markers, window) in enumerate(batch):
        input_ids[b, :len(ids)] = torch.tensor(ids)
        attn[b, :len(ids)] = 1
        for k, (pos, r) in enumerate(zip(markers, window)):
            m_batch.append(b)
            m_pos.append(pos)
            rows.append(r)
            # First unit of a window has no left context unless it opens the film.
            first.append(k == 0 and units_i[r] != 0)
    out = {"input_ids": input_ids, "attention_mask": attn,
           "m_batch": torch.tensor(m_batch), "m_pos": torch.tensor(m_pos),
           "rows": np.array(rows), "first": torch.tensor(first)}
    if labels is not None:
        lab = labels.iloc[out["rows"]]
        for task in HEADS:
            y = torch.tensor(lab[task].to_numpy(), dtype=torch.long)
            if task == "boundary":
                y = torch.where(out["first"], torch.full_like(y, IGNORE), y)
            out[task] = y
    return out


# --- model -----------------------------------------------------------------------------------

class BreakdownTagger(nn.Module):
    def __init__(self, backbone: nn.Module, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({t: nn.Linear(hidden, k) for t, k in HEADS.items()})

    def forward(self, input_ids, attention_mask, m_batch, m_pos):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        z = self.dropout(h[m_batch, m_pos])
        return {t: head(z) for t, head in self.heads.items()}


def apply_freeze(model: BreakdownTagger, mode: str, n_layers: int) -> None:
    bb = model.backbone
    for p in bb.parameters():
        p.requires_grad = mode == "full"
    if mode == "partial":
        layers = getattr(bb, "layers", None)
        for k, layer in enumerate(layers if layers is not None else []):
            for p in layer.parameters():
                p.requires_grad = k >= n_layers
        for name in ("final_norm",):
            if hasattr(bb, name):
                for p in getattr(bb, name).parameters():
                    p.requires_grad = True


def class_weights(labels: pd.DataFrame) -> dict[str, torch.Tensor]:
    w = {}
    for task, k in HEADS.items():
        y = labels[task].to_numpy()
        y = y[y != IGNORE]
        counts = np.bincount(y, minlength=k).astype(float)
        counts[counts == 0] = 1
        w[task] = torch.tensor(len(y) / (k * counts), dtype=torch.float)
    return w


def loss_fn(logits: dict, batch: dict, weights: dict, device) -> torch.Tensor:
    total = 0.0
    for task in HEADS:
        y = batch[task].to(device)
        if (y != IGNORE).any():
            total = total + nn.functional.cross_entropy(logits[task].float(), y, weight=weights[task].to(device),
                                                        ignore_index=IGNORE)
    return total


# --- train / predict -------------------------------------------------------------------------

def _batches(windows, token_ids, tokenizer, labels, units_i, batch_size, shuffle, rng):
    order = np.arange(len(windows))
    if shuffle:
        rng.shuffle(order)
    for k in range(0, len(order), batch_size):
        batch = []
        for w in order[k:k + batch_size]:
            ids, markers = pack(windows[w], token_ids, tokenizer)
            batch.append((ids, markers, windows[w]))
        yield collate(batch, tokenizer.pad_token_id, labels, units_i)


@torch.no_grad()
def predict_probs(model, units: pd.DataFrame, tokenizer, cfg: Config, device) -> dict[str, np.ndarray]:
    """Per-unit class probabilities, averaged over overlapping windows."""
    model.eval()
    token_ids = tokenize_units(units, tokenizer, cfg.unit_max_tokens)
    windows = make_windows(units, cfg.max_len, cfg.unit_max_tokens, overlap=True)
    units_i = units["i"].to_numpy()
    sums = {t: np.zeros((len(units), k)) for t, k in HEADS.items()}
    counts = {t: np.zeros(len(units)) for t in HEADS}
    for batch in _batches(windows, token_ids, tokenizer, None, units_i, cfg.batch_size, False, None):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                           batch["m_batch"].to(device), batch["m_pos"].to(device))
        rows, first = batch["rows"], batch["first"].numpy()
        for t in HEADS:
            p = torch.softmax(logits[t].float(), dim=-1).cpu().numpy()
            use = ~first if t == "boundary" else np.ones(len(rows), dtype=bool)
            np.add.at(sums[t], rows[use], p[use])
            np.add.at(counts[t], rows[use], 1)
    out = {}
    for t in HEADS:
        c = np.maximum(counts[t], 1)[:, None]
        out[t] = sums[t] / c
    out["boundary"][units_i == 0] = [0.0, 1.0]
    return out


def tune_threshold(units: pd.DataFrame, p_boundary: np.ndarray) -> tuple[float, float]:
    truth = _per_film(units, units["boundary"].to_numpy())
    best = (0.5, -1.0)
    for thr in np.round(np.arange(0.1, 0.96, 0.05), 2):
        pred = (p_boundary >= thr).astype(int)
        f1 = boundary_scores(truth, _per_film(units, pred))["within_1"]["f1"]
        if f1 > best[1]:
            best = (float(thr), f1)
    return best


def write_preds(name: str, split: str, units: pd.DataFrame, scenes: pd.DataFrame, probs: dict, threshold: float):
    up = units[["film", "i"]].copy()
    up["boundary"] = (probs["boundary"][:, 1] >= threshold).astype(int)
    shot = np.array(SHOTS)[probs["shot"].argmax(1)].astype(object)
    shot[(units["kind"] != "action").to_numpy()] = None
    up["shot"] = shot
    sp_ = scenes[["film", "scene"]].copy()
    key = pd.MultiIndex.from_frame(units[["film", "scene"]])
    for t in ("int_ext", "tod"):
        mean = pd.DataFrame(probs[t], index=key).groupby(level=[0, 1]).mean()
        mean = mean.reindex(pd.MultiIndex.from_frame(scenes[["film", "scene"]]))
        sp_[t] = np.array(LABELS[t])[mean.to_numpy().argmax(1)]
    PREDS.mkdir(parents=True, exist_ok=True)
    up.to_parquet(PREDS / f"{name}_{split}_units.parquet", index=False)
    sp_.to_parquet(PREDS / f"{name}_{split}_scenes.parquet", index=False)


def build_model(cfg: Config, backbone: nn.Module | None = None) -> BreakdownTagger:
    if backbone is None:
        from transformers import AutoModel
        backbone = AutoModel.from_pretrained(cfg.model_name)
    model = BreakdownTagger(backbone, backbone.config.hidden_size)
    apply_freeze(model, cfg.freeze, cfg.freeze_layers)
    return model


def train(cfg: Config, train_units, train_scenes, val_units, val_scenes, tokenizer, model, device,
          log=print) -> dict:
    """Fine-tune and return history. Model is updated in place; best val checkpoint restored."""
    from transformers import get_linear_schedule_with_warmup
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    labels = unit_labels(train_units, train_scenes)
    weights = class_weights(labels)
    token_ids = tokenize_units(train_units, tokenizer, cfg.unit_max_tokens)
    windows = make_windows(train_units, cfg.max_len, cfg.unit_max_tokens, overlap=False)
    units_i = train_units["i"].to_numpy()
    val_films = val_units["film"].unique()[:cfg.eval_films]
    vu = val_units[val_units["film"].isin(val_films)]

    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.01)
    steps = cfg.epochs * ((len(windows) + cfg.batch_size - 1) // cfg.batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * steps), steps)
    history, best, step = [], {"f1": -1.0, "state": None}, 0
    t0 = time.time()
    for _ in range(cfg.epochs):
        model.train()
        for batch in _batches(windows, token_ids, tokenizer, labels, units_i, cfg.batch_size, True, rng):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                               batch["m_batch"].to(device), batch["m_pos"].to(device))
            loss = loss_fn(logits, batch, weights, device)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            history.append({"step": step, "loss": loss.item()})
            if cfg.eval_every and step % cfg.eval_every == 0:
                p = predict_probs(model, vu, tokenizer, cfg, device)["boundary"][:, 1]
                thr, f1 = tune_threshold(vu, p)
                history[-1].update({"val_f1_within_1": f1, "val_threshold": thr})
                log(f"step {step}/{steps} loss {loss.item():.4f} val F1@1 {f1:.4f} ({time.time() - t0:.0f}s)")
                if f1 > best["f1"]:
                    best = {"f1": f1, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                model.train()
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return {"history": history, "best_val_f1_within_1_subset": best["f1"], "steps": step,
            "seconds": time.time() - t0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for f, v in asdict(Config()).items():
        ap.add_argument(f"--{f.replace('_', '-')}", type=type(v) if v is not None else int, default=v)
    cfg = Config(**vars(ap.parse_args(argv if argv is not None else [])))
    from transformers import AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not cfg.allow_cpu:
        print("No CUDA GPU here. Run notebooks/breakdown_train.ipynb on a Colab A100 (or pass --allow-cpu 1).")
        return
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    tu, ts = load_units("train"), load_scenes("train")
    if cfg.max_train_films:
        keep = tu["film"].unique()[:cfg.max_train_films]
        tu, ts = tu[tu["film"].isin(keep)], ts[ts["film"].isin(keep)]
    vu, vs = load_units("val"), load_scenes("val")
    model = build_model(cfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"config {asdict(cfg)} | trainable params {n_train:,} | device {device}")
    hist = train(cfg, tu, ts, vu, vs, tok, model, device)
    if not cfg.predict:
        meta = {"config": asdict(cfg), "trainable_params": n_train, **{k: v for k, v in hist.items() if k != "history"}}
        Path(f"data/outputs/breakdown_{cfg.run_name}_training.json").write_text(json.dumps({**meta, "history": hist["history"]}))
        print(json.dumps(meta, indent=1))
        return
    p_val = predict_probs(model, vu, tok, cfg, device)
    thr, f1 = tune_threshold(vu, p_val["boundary"][:, 1])
    write_preds(cfg.run_name, "val", vu, vs, p_val, thr)
    te_u, te_s = load_units("test"), load_scenes("test")
    write_preds(cfg.run_name, "test", te_u, te_s, predict_probs(model, te_u, tok, cfg, device), thr)
    checkpoint = Path(f"models/breakdown_{cfg.run_name}.pt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(cfg), "state_dict": model.state_dict(), "threshold": thr}, checkpoint)
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    meta = {"config": asdict(cfg), "threshold": thr, "val_f1_within_1": f1, "checkpoint_sha256": sha,
            "trainable_params": n_train, **{k: v for k, v in hist.items() if k != "history"}}
    Path(f"data/outputs/breakdown_{cfg.run_name}_training.json").write_text(json.dumps({**meta, "history": hist["history"]}))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
