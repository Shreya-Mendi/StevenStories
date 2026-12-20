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
           "data/outputs/animate_grader_check.json", "data/outputs/animate_model_files.json"]
SKIP_PARTS = {"__pycache__", ".pytest_cache"}


def main() -> Path:
    out = ROOT / "dist" / "almighty-steven-code.zip"
    out.parent.mkdir(exist_ok=True)
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            p = ROOT / item
            files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
            for f in files:
                if SKIP_PARTS & set(f.parts):
                    continue
                z.write(f, Path("almighty-steven") / f.relative_to(ROOT))
                n += 1
    print(f"{out} ({n} files, {out.stat().st_size / 1e6:.2f} MB)")
    return out


if __name__ == "__main__":
    main()
