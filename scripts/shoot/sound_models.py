"""
Sound effects and music for the shoot, each from an open model run in its own Python environment.

Why separate environments: HunyuanVideo-Foley pins a SigLIP-2 build of transformers 4.49 and
ACE-Step pins transformers 4.50.0, while the video model needs a recent transformers. Each sound model
gets its own venv (made with uv, which can fetch the Python it needs) and runs as a subprocess, so no
pin reaches the video stack. Same pattern as Chatterbox on the Mac (.venv-voice).

- Sound effects: HunyuanVideo-Foley (Tencent, tencent-hunyuan-community license, the video model's
  family). A video-to-audio diffusion model: it watches the clip (SigLIP2 visual features plus a
  Synchformer for sync with motion) and reads a text hint (CLAP), then generates 48 kHz audio that
  lines up with what moves on screen. Run as its own infer.py over a CSV (index, video, prompt), which
  writes <index:04d>.wav.
- Music: ACE-Step v1 3.5B (Apache-2.0). A text-to-music diffusion model over a compressed audio
  latent (deep compression autoencoder + vocoder), conditioned on style tags; "[instrumental]" as
  the lyrics makes an instrumental. Run through scripts/shoot/music_runner.py in its venv.

Both repos are pinned to the commits read on 2026-12-19, so a rerun installs the same code.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from scripts import colab_session

FOLEY_REPO = "https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley"
FOLEY_COMMIT = "df7b005b5023df2a9b73e1d66dd51d452799884e"     # main on 2026-12-19 (2025-09-28)
FOLEY_WEIGHTS = "tencent/HunyuanVideo-Foley"
# xxl model + its VAE + the sync model (sizes from the HF API, 2026-12-19): 10.30 + 1.49 + 0.95 GB.
# infer.py also pulls google/siglip2-base-patch16-512 and laion/larger_clap_general at load time.
FOLEY_FILES = ["hunyuanvideo_foley.pth", "vae_128d_48k.pth", "synchformer_state_dict.pth", "config.yaml"]
FOLEY_SIZE = "xxl"
FOLEY_STEPS = 50                 # infer.py default
FOLEY_GUIDANCE = 4.5             # infer.py default
# xxl wants 20 GB, or 12 GB with --enable_offload (its README). An L4 has ~24 GB, which leaves too little
# room beside the SigLIP2 and CLAP models it also loads, so smaller cards offload. Same model either way.
FOLEY_OFFLOAD_BELOW_GB = 30.0

MUSIC_PACKAGE = "git+https://github.com/ace-step/ACE-Step.git@2571b814cadfee592e10db0daa14a629148981e9"
MUSIC_WEIGHTS = "ACE-Step/ACE-Step-v1-3.5B"   # 8.3 GB, Apache-2.0
MUSIC_STEPS = 60                 # the pipeline's default; the card lists an A100 at 12.27x real time at 60 steps
MUSIC_GUIDANCE = 15.0            # the pipeline's default
PYTHON = "3.10"                  # ACE-Step's README makes its environment with Python 3.10
# Both sound models get a torch from when their code was written, not the host's. From torchaudio 2.9 on, torchaudio.save needs
# TorchCodec, which neither project installs, so on Kaggle's 2.11 every sound would have been made and then not saved. An older
# CUDA build runs on a newer driver, so cu126 works on Kaggle and Colab.
TORCH_PINS = ["torch==2.7.1", "torchvision==0.22.1", "torchaudio==2.7.1"]
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
AS_OF = "2025-10-01"             # everything unpinned resolves as of the week Foley's pinned commit was written
SILENT_BELOW = 1e-4              # RMS on a -1..1 scale (-80 dB): no real sound is this quiet


def _run(cmd: list[str], log=print, cwd: str | Path | None = None, env: dict | None = None) -> str:
    log("$ " + " ".join(str(c) for c in cmd)[:300])
    out = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True,
                         env={**os.environ, **(env or {})})
    tail = (out.stdout[-3000:] + "\n" + out.stderr[-3000:]).strip()
    if out.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({out.returncode}):\n{tail}")
    return tail


def uv() -> str:
    path = shutil.which("uv")
    if path:
        return path
    _run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    return shutil.which("uv") or str(Path(sys.executable).with_name("uv"))


def make_env(path: str | Path, packages: list[str], requirements: str | Path | None = None, log=print) -> Path:
    """A fresh venv at path: the pinned torch build first, then the requirements and packages (which
    then find torch already satisfied). Returns its python."""
    path = Path(path)
    py = path / "bin" / "python"
    if not py.exists():
        _run([uv(), "venv", "--python", PYTHON, str(path)], log)
    args = [uv(), "pip", "install", "--python", str(py)]
    _run(args + ["--index-url", TORCH_INDEX] + TORCH_PINS, log)                # PyTorch's own install line
    args = args + ["--constraint", str(_constraints(path, TORCH_PINS)), "--exclude-newer", AS_OF]
    if requirements:
        _run(args + ["-r", str(requirements)], log)
    if packages:
        _run(args + packages, log)
    return py


def _constraints(env_dir: Path, pins: list[str]) -> Path:
    """A constraints file so later installs cannot swap the pinned torch for another build."""
    f = Path(env_dir) / "torch_constraints.txt"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join(pins) + "\n")
    return f


def is_silent(path: str | Path) -> bool:
    """True for a wav with nothing in it, or with values that are not numbers: a half-precision overflow sounds like this."""
    import numpy as np
    from scipy.io import wavfile
    _, x = wavfile.read(path)
    x = x.astype(np.float64) / (np.iinfo(x.dtype).max if np.issubdtype(x.dtype, np.integer) else 1.0)
    return x.size == 0 or not np.isfinite(x).all() or float(np.sqrt((x ** 2).mean())) < SILENT_BELOW


# --- sound effects -----------------------------------------------------------------------------

def setup_effects(root: str | Path, log=print) -> dict:
    """Clone the pinned Foley code, make its venv, download its weights. Returns paths."""
    root = Path(root)
    code = root / "HunyuanVideo-Foley"
    if not (code / "infer.py").exists():
        _run(["git", "clone", "-q", FOLEY_REPO, str(code)], log)
    _run(["git", "-C", str(code), "checkout", "-q", FOLEY_COMMIT], log)
    py = make_env(root / "env_effects", [], requirements=code / "requirements.txt", log=log)
    from huggingface_hub import snapshot_download
    weights = Path(snapshot_download(FOLEY_WEIGHTS, local_dir=str(root / "foley_weights"),
                                     allow_patterns=FOLEY_FILES + ["*.yaml", "*.json"]))
    return {"python": str(py), "code": str(code), "weights": str(weights)}


def write_effects_csv(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["index", "video", "prompt"])
        w.writeheader()
        for r in rows:
            w.writerow({"index": r["index"], "video": r["video"], "prompt": r["prompt"]})
    return path


def run_effects(env: dict, rows: list[dict], out_dir: str | Path, negative: str, log=print) -> dict[str, str]:
    """Generate every shot's effects in one infer.py call. Returns shot id -> wav path."""
    out_dir = Path(out_dir)
    raw = out_dir / "raw"
    csv_path = write_effects_csv(rows, out_dir / "effects.csv")
    cmd = [env["python"], "infer.py", "--model_path", env["weights"], "--model_size", FOLEY_SIZE,
           "--csv_path", str(csv_path), "--output_dir", str(raw), "--neg_prompt", negative,
           "--num_inference_steps", str(FOLEY_STEPS), "--guidance_scale", str(FOLEY_GUIDANCE)]
    gb = colab_session.gpu_gb()
    if gb is not None and gb < FOLEY_OFFLOAD_BELOW_GB:
        cmd.append("--enable_offload")
    _run(cmd, log, cwd=env["code"])
    made = {}
    for r in rows:
        src = raw / f"{int(r['index']):04d}.wav"
        if src.exists():
            dst = out_dir / f"{r['shot_id']}.wav"
            shutil.copyfile(src, dst)
            made[r["shot_id"]] = str(dst)
            if is_silent(dst):
                log(f"effects: {r['shot_id']} is silent")
        else:
            log(f"effects: no audio for {r['shot_id']} ({src.name} missing)")
    return made


# --- music -------------------------------------------------------------------------------------

def setup_music(root: str | Path, log=print) -> dict:
    root = Path(root)
    py = make_env(root / "env_music", [MUSIC_PACKAGE], log=log)
    from huggingface_hub import snapshot_download
    weights = Path(snapshot_download(MUSIC_WEIGHTS, local_dir=str(root / "music_weights")))
    return {"python": str(py), "weights": str(weights)}


def run_music(env: dict, brief: dict, out_dir: str | Path, seeds=(1, 2, 3), log=print) -> dict:
    """One cue per seed (ACE-Step output varies a lot by seed, per its card). Returns {"load_s", "cues"}. A card that runs
    out of memory gets a second try with the model's own offloading."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    job = {"weights": env["weights"], "brief": brief, "seeds": list(seeds), "out_dir": str(out_dir),
           "steps": MUSIC_STEPS, "guidance_scale": MUSIC_GUIDANCE}
    job_path = out_dir / "music_job.json"
    job_path.write_text(json.dumps(job, indent=2))
    runner = Path(__file__).with_name("music_runner.py")
    try:
        _run([env["python"], str(runner), str(job_path)], log)
    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise
        log("music: out of GPU memory, trying again with offloading")
        job_path.write_text(json.dumps({**job, "offload": True}, indent=2))
        _run([env["python"], str(runner), str(job_path)], log)
    out = json.loads((out_dir / "music_cues.json").read_text())
    for cue in out["cues"]:
        if is_silent(out_dir / cue["file"]):
            log(f"music: {cue['file']} is silent")
    return out
