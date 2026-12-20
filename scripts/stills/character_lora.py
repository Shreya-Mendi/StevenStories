"""
Per-character LoRA, the deep tier: fine-tune the winning base model on one character's sheet so the
character looks the same in every shot.

LoRA (Hu et al. 2021) freezes every base weight W and learns a low-rank update, W' = W + (alpha / r) B A
with B (d x r) starting at zero and A (r x k), on the attention projections to_q, to_k, to_v and to_out.0
(the diffusers DreamBooth default for all three bases). At rank r = 16 that is ~0.5 to 1% of the
transformer's weights (inferred from the layer shapes), so three pictures do not overwrite the base
model, which is the point: a small adaptation, the same transfer-learning idea as partial freezing,
pushed to its cheapest form. Training is DreamBooth-style: the captions start with the character's
rare trigger word (character_sheets.trigger_word), so the word comes to mean that character.

The trainer is diffusers' own DreamBooth LoRA script at tag v0.43.0 (Apache-2.0), downloaded as code
on Colab and run as a subprocess:
    Qwen-Image-2.1   train_dreambooth_lora_qwenimage21.py
    Z-Image-Turbo    train_dreambooth_lora_z_image.py
    SDXL, Animagine  train_dreambooth_lora_sdxl.py
Settings follow the Qwen-Image and Z-Image READMEs at that tag (learning rate 1e-4, 500 steps,
resolution 1024, --cache_latents, --offload); rank 16 with alpha 16 is our choice (their example uses
rank 4; 16 gives an identity more room, inferred, not measured).

Weights: models/stills_lora/<candidate>/<mode>/<slug>/<CHARACTER>/pytorch_lora_weights.safetensors,
sha256 logged in data/outputs/stills_loras_<slug>_<mode>.json, and pushed to the private run store the
moment training ends (CLAUDE.md: checkpoints leave Colab right after training).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from scripts.stills.models import DIFFUSERS_VERSION, SDXL_VAE_FIX, get_candidate
from scripts.stills.shot_list import ROOT
from src.almighty.runlog import OUTPUTS, git_commit

SCRIPT_URL = "https://raw.githubusercontent.com/huggingface/diffusers/v{version}/examples/dreambooth/{name}"
LORA_DIR = ROOT / "models" / "stills_lora"
SCRIPTS_DIR = ROOT / "runs" / "stills" / "trainers"
WEIGHTS = "pytorch_lora_weights.safetensors"


@dataclass(frozen=True)
class LoraConfig:
    rank: int = 16
    alpha: int = 16
    learning_rate: float = 1e-4
    max_train_steps: int = 500
    resolution: int = 1024
    train_batch_size: int = 1
    seed: int = 540
    mixed_precision: str = "bf16"


def _portable(p) -> str:
    p = Path(p).resolve()
    return p.relative_to(ROOT.resolve()).as_posix() if p.is_relative_to(ROOT.resolve()) else str(p)


def lora_path(cand_key: str, mode: str, slug: str, char_key: str) -> Path:
    return LORA_DIR / cand_key / mode / slug / char_key / WEIGHTS


def fetch_trainer(name: str, dest: Path = SCRIPTS_DIR) -> Path:
    """diffusers' training script at the pinned tag (code, not weights)."""
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / name
    if not path.exists():
        urllib.request.urlretrieve(SCRIPT_URL.format(version=DIFFUSERS_VERSION, name=name), path)
    return path


def command(cand_key: str, base_dir: str, train_dir: str, out_dir: str, instance_prompt: str, script: str,
            cfg: LoraConfig = LoraConfig(), vae_dir: str | None = None) -> list[str]:
    cand = get_candidate(cand_key)
    args = [sys.executable, script, "--pretrained_model_name_or_path", base_dir, "--dataset_name", train_dir,
            "--image_column", "image", "--caption_column", "text", "--instance_prompt", instance_prompt,
            "--output_dir", out_dir, "--rank", str(cfg.rank), "--learning_rate", str(cfg.learning_rate),
            "--max_train_steps", str(cfg.max_train_steps), "--resolution", str(cfg.resolution),
            "--train_batch_size", str(cfg.train_batch_size), "--gradient_accumulation_steps", "1",
            "--gradient_checkpointing", "--lr_scheduler", "constant", "--lr_warmup_steps", "0",
            "--mixed_precision", cfg.mixed_precision, "--seed", str(cfg.seed),
            "--checkpointing_steps", str(cfg.max_train_steps + 1)]
    if cand.family == "sdxl_union":
        # the SDXL script has no --lora_alpha (alpha = rank); SDXL base's files are the fp16 variant
        args += ["--pretrained_vae_model_name_or_path", vae_dir or SDXL_VAE_FIX.repo_id]
        if cand.key == "sdxl_base":
            args += ["--variant", "fp16"]
    else:
        args += ["--lora_alpha", str(cfg.alpha), "--cache_latents", "--offload", "--skip_final_inference"]
    return args


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record(slug: str, mode: str, char_key: str, entry: dict) -> Path:
    """Add one trained LoRA (path, sha256, config, seconds) to data/outputs/stills_loras_<slug>_<mode>.json."""
    path = OUTPUTS / f"stills_loras_{slug}_{mode}.json"
    data = json.loads(path.read_text()) if path.exists() else {"stage": "stills", "slug": slug, "mode": mode, "loras": {}}
    data["loras"][char_key] = entry
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))
    return path


def train(cand_key: str, mode: str, slug: str, char_key: str, train_dir: str | Path, instance_prompt: str,
          cfg: LoraConfig = LoraConfig(), runner=None, log=print) -> dict:
    """Train one character's LoRA (skipped if its weights exist). runner(cmd) replaces the subprocess in tests."""
    out = lora_path(cand_key, mode, slug, char_key)
    if out.exists():
        log(f"  LoRA {char_key}: already trained")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        cand = get_candidate(cand_key)
        if runner is None:
            from scripts.stills.renderers import fetch
            base = str(fetch(cand.base))
            vae = str(fetch(SDXL_VAE_FIX)) if cand.family == "sdxl_union" else None
            script = str(fetch_trainer(cand.lora_script))
            cmd = command(cand_key, base, str(train_dir), str(out.parent), instance_prompt, script, cfg, vae)

            def runner(c):
                subprocess.run(c, check=True)
        else:
            cmd = command(cand_key, "<base>", str(train_dir), str(out.parent), instance_prompt, "<script>", cfg)
        t0 = time.time()
        runner(cmd)
        if not out.exists():
            raise RuntimeError(f"training finished but {out} is missing")
        seconds = round(time.time() - t0, 1)
        entry = {"candidate": cand_key, "path": _portable(out), "sha256": file_sha256(out),
                 "bytes": out.stat().st_size, "seconds": seconds, "config": asdict(cfg), "trainer": cand.lora_script,
                 "diffusers": DIFFUSERS_VERSION, "train_dir": _portable(train_dir),
                 "instance_prompt": instance_prompt, "git_commit": git_commit(),
                 "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        record(slug, mode, char_key, entry)
        log(f"  LoRA {char_key}: {entry['bytes'] / 1e6:.1f} MB in {seconds / 60:.1f} min, sha256 {entry['sha256'][:12]}")
    return {"path": str(out), "sha256": file_sha256(out)}
