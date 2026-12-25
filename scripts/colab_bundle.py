"""
Zip the code for Colab (no raw data, no models, no context/, no venv), plus the few small data files
the Colab run needs. Upload it next to notebooks/colab_a100_run.ipynb; the first cell unzips it.

  python scripts/colab_bundle.py   ->  dist/almighty-steven-code.zip
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["scripts", "src", "tests", "notebooks", "docs", "setup.py", "requirements.txt", "CLAUDE.md", "README.md",
           # small files Colab needs: the Mac-built shotcheck splits (so Colab uses identical splits),
           # dataset stats (expected counts to check against) and the naive row (the shotcheck gate)
           "data/processed/shotcheck/train.csv", "data/processed/shotcheck/val.csv",
           "data/processed/shotcheck/test.csv", "data/processed/shotcheck/shotbench.csv",
           "data/outputs/shotcheck_dataset_stats.json", "data/outputs/breakdown_dataset_stats.json",
           "data/outputs/shotcheck_naive_train.json", "data/examples",
           # animate: the grader's instrument check (its thresholds) and the model file report
           "data/outputs/animate_grader_check.json", "data/outputs/animate_model_files.json",
           # stills: the two shot-size graders (94 MB each; *.pt is git-ignored, so they are listed here),
           # the round-one story, and the control images built on the Mac by scripts.stills.structure.
           # Control images are pose skeletons and depth maps only: no trailer pixel is ever bundled.
           "models/shotcheck_resnet50_full.pt", "models/shotcheck_anime_resnet50_full_la_lr9e-05.pt",
           "stories/round-one", "stories/round-one-pickups", "data/processed/stills/structure"]
# The graders are optional here: when a checkpoint is not in the zip, the stills code pulls it from the
# Hugging Face store (story_stills.fetch_from_store) and checks its sha256.
STILLS_REQUIRED = {"data/processed/stills/structure"}
SKIP_PARTS = {"__pycache__", ".pytest_cache"}
SKIP_SUFFIXES = {".mp4", ".wav"}            # clips and sounds already made: no run reads them back from the zip


def main(checkpoints: bool = True) -> Path:
    """checkpoints=False leaves the *.pt files out (the stills and shoot code pull the grader from the
    store and check its sha256), so the zip stays a few MB."""
    out = ROOT / "dist" / "almighty-steven-code.zip"
    out.parent.mkdir(exist_ok=True)
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            p = ROOT / item
            if not p.exists() and item in STILLS_REQUIRED:
                raise FileNotFoundError(f"{item} is missing; the stills notebook needs it (control images: "
                                        "`python -m scripts.stills.structure --slug eval` and `--slug round-one`)")
            files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
            for f in files:
                if SKIP_PARTS & set(f.parts) or f.suffix in SKIP_SUFFIXES or (not checkpoints and f.suffix == ".pt"):
                    continue
                z.write(f, Path("almighty-steven") / f.relative_to(ROOT))
                n += 1
    print(f"{out} ({n} files, {out.stat().st_size / 1e6:.2f} MB)")
    return out


if __name__ == "__main__":
    import sys
    main(checkpoints="--no-checkpoints" not in sys.argv[1:])
