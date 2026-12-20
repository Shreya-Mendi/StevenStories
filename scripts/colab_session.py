"""
Running everything in ONE Colab A100 session without wasting it.

  require_a100()        stop at once if the runtime is not an A100 (training notebooks)
  require_gpu(min_gb)   stop at once if the GPU has less memory than that (the shoot: A100 or G4)
  status()              GPU memory, disk, elapsed time, printed between steps
  free_gpu()            drop loaded models so the next stage gets the whole GPU
  clear_model_cache()   delete downloaded weights a finished stage no longer needs (disk)
  pack_results(...)     one zip per stage with checkpoints, result JSONs and predictions, so a
                        disconnect later in the session never loses a finished stage
"""

import fnmatch
import gc
import shutil
import time
import zipfile
from pathlib import Path

from src.almighty.runlog import ROOT

T0 = time.time()


def require_a100() -> str:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU. Runtime -> Change runtime type -> A100 GPU.")
    name = torch.cuda.get_device_name(0)
    if "A100" not in name:
        raise RuntimeError(f"This session has {name}, not an A100. Switch the runtime type to A100 and rerun.")
    return name


def require_gpu(min_gb: float = 40.0) -> str:
    """Stop at once unless the GPU has at least min_gb of memory. The shoot needs memory, not a brand:
    an A100 (40 or 80 GB) or a G4 (Colab's newest card, ~96 GB, inferred) both pass; L4 and T4 do not.
    The training notebooks keep require_a100 so their timings stay comparable."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU. Runtime -> Change runtime type -> A100 or G4 GPU.")
    name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if total_gb < min_gb:
        raise RuntimeError(f"This session has {name} with {total_gb:.1f} GB; the shoot needs at least "
                           f"{min_gb:.0f} GB. Switch the runtime type to A100 or G4 and rerun.")
    return f"{name}, {total_gb:.1f} GB"


def status(label: str = "") -> dict:
    out = {"elapsed_min": round((time.time() - T0) / 60, 1)}
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            out["gpu_free_gb"] = round(free / 1e9, 1)
            out["gpu_total_gb"] = round(total / 1e9, 1)
    except ImportError:
        pass
    du = shutil.disk_usage("/content" if Path("/content").exists() else ROOT)
    out["disk_free_gb"] = round(du.free / 1e9, 1)
    print(f"[{label}] {out}")
    return out


def free_gpu() -> None:
    """Release every model the shotcheck VLM loader is holding, then empty the CUDA cache."""
    try:
        from scripts.shotcheck import vlm_reference
        vlm_reference._LOADED.clear()
    except ImportError:
        pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def clear_model_cache(repo_ids: list[str]) -> float:
    """Delete these repos from the Hugging Face cache. Returns GB freed."""
    from huggingface_hub import scan_cache_dir
    cache = scan_cache_dir()
    hashes = [rev.commit_hash for repo in cache.repos if repo.repo_id in repo_ids for rev in repo.revisions]
    if not hashes:
        return 0.0
    strategy = cache.delete_revisions(*hashes)
    strategy.execute()
    return round(strategy.expected_freed_size / 1e9, 1)


def pack_results(name: str, patterns: list[str], root: str | Path = ROOT, out_dir: str | Path | None = None) -> Path:
    """Zip every file under root matching a glob pattern (relative paths kept). Returns the zip path."""
    root = Path(root)
    out = Path(out_dir or root) / f"{name}.zip"
    files = sorted({p for pat in patterns for p in root.glob(pat) if p.is_file()})
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(root).as_posix())
    print(f"{out} ({len(files)} files, {out.stat().st_size / 1e6:.1f} MB)")
    return out


def matching(names: list[str], pattern: str) -> list[str]:
    return [n for n in names if fnmatch.fnmatch(n, pattern)]
