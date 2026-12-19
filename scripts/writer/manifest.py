"""
Writer data on the private hub: built once on the Mac, pulled on Colab, every file checked by sha256.

The built data (~313 MB) is too big for the code zip, so it lives in the private results repo under
data/writer/ (MovieSum is CC BY-NC 4.0: it never goes to a public repo). The manifest records each
file's size and sha256 at build time; fetch() refuses a file whose hash differs, so Colab can never
train on a half-downloaded or stale parquet.

  Mac, after `hf auth login`:   python -m scripts.writer.manifest --upload
  Colab (inside run_writer):     fetch(HubStore(..., prefix="data"))
"""

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

from src.almighty.runlog import ROOT

REPO_ID = "ShreyaMendi/almighty-steven-runs"
FILES = ["data/processed/writer/films.jsonl",
         "data/processed/writer/train_scenes.parquet", "data/processed/writer/val_scenes.parquet",
         "data/processed/writer/test_scenes.parquet",
         "data/processed/writer/train_packs.parquet", "data/processed/writer/val_packs.parquet",
         "data/processed/writer/test_packs.parquet",
         "data/raw/wikidata/genres.csv"]
PREFIX = "writer"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_manifest(root: Path = ROOT, files=FILES) -> dict:
    entries = [{"local": rel, "name": Path(rel).name, "bytes": (root / rel).stat().st_size,
                "sha256": sha256(root / rel)} for rel in files]
    return {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "files": entries,
            "total_bytes": sum(e["bytes"] for e in entries)}


def upload(store, root: Path = ROOT, files=FILES) -> dict:
    """One commit: every data file plus the manifest, under <store prefix>/writer/."""
    man = build_manifest(root, files)
    store.commit({f"{PREFIX}/{e['name']}": root / e["local"] for e in man["files"]},
                 {f"{PREFIX}/manifest.json": json.dumps(man, indent=1)}, "writer data")
    return man


def _matches(root: Path, man: dict) -> bool:
    return all((root / e["local"]).exists() and (root / e["local"]).stat().st_size == e["bytes"]
               and sha256(root / e["local"]) == e["sha256"] for e in man["files"])


def fetch(store, root: Path = ROOT) -> dict:
    """Pull the data into its local paths, verify every hash, and return the manifest.
    Skips the download when every local file already matches (a resumed session)."""
    text = store.read_text(f"{PREFIX}/manifest.json")
    if text is None:
        raise FileNotFoundError(f"no {PREFIX}/manifest.json in {store.describe()}; run --upload on the Mac first")
    man = json.loads(text)
    if _matches(root, man):
        return {**man, "downloaded": False}
    with tempfile.TemporaryDirectory() as tmp:
        store.pull(PREFIX, Path(tmp))
        for e in man["files"]:
            src = Path(tmp) / e["name"]
            got = sha256(src) if src.exists() else "missing"
            if got != e["sha256"]:
                raise ValueError(f"{e['name']}: sha256 {got[:12]} does not match the manifest {e['sha256'][:12]}")
            (root / e["local"]).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), root / e["local"])
    return {**man, "downloaded": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true", help="push the writer data to the private repo")
    args = ap.parse_args()
    man = build_manifest()
    for e in man["files"]:
        print(f"{e['bytes'] / 1e6:8.1f} MB  {e['sha256'][:12]}  {e['local']}")
    print(f"{man['total_bytes'] / 1e6:8.1f} MB total")
    if args.upload:
        from scripts.colab_run import HubStore
        store = HubStore(REPO_ID, prefix="data")          # login from `hf auth login`; private repo
        upload(store)
        print(f"uploaded to {store.describe()}/{PREFIX}")


if __name__ == "__main__":
    main()
