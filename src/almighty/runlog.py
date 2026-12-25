"""
Every result JSON goes through save_results, so each number traces back to the run that made it.

Records: stage, model, split, n, metrics, config, seed, timing, the git commit if there is one,
and a sha256 over the code files that produced the result (there are no commits yet, so the
code hash is what ties a number to the exact code).
"""

import hashlib
import json
import platform
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "data" / "outputs"


def code_hash(paths: list[str | Path]) -> str:
    """sha256 over the given source files, in sorted order."""
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        p = p if p.is_absolute() else ROOT / p
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip() if out.returncode == 0 else None
    except FileNotFoundError:
        return None


def without_home(text: str) -> str:
    """Paths inside the project become relative to it: the result files are public, this computer's folders are not."""
    return re.sub(re.escape(str(ROOT)) + r"/(?:\.claude/worktrees/[^/\s\"]+/)?", "", text)


def save_results(name: str, *, stage: str, model: str, split: str, n: dict, metrics: dict,
                 code_files: list[str | Path], config: dict | None = None, seed: int | None = None,
                 seconds: float | None = None, extra: dict | None = None) -> Path:
    """Write data/outputs/<name>.json and return its path."""
    record = {
        "stage": stage, "model": model, "split": split, "n": n, "metrics": metrics,
        "config": config or {}, "seed": seed,
        "seconds": None if seconds is None else round(seconds, 2),
        "git_commit": git_commit(),
        "code_sha256": code_hash(code_files),
        "code_files": sorted(str(Path(p)) for p in code_files),
        "python": platform.python_version(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **(extra or {}),
    }
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS / f"{name}.json"
    path.write_text(without_home(json.dumps(record, indent=2)))
    return path
