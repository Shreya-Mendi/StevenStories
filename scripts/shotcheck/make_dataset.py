"""
Shotcheck stage: download the shot-scale data and build the frame index.

Train / val / test: trailerShotScale (huggingface.co/datasets/emanuelebezzecchi/trailerShotScale).
20,266 frames from 3,378 shots of 785 films' trailers, 6 frames per shot, every frame labeled with
the MovieShots classes ECS / CS / MS / FS / LS. The card states no license and no source. Its class
codes are exactly MovieShots' (Rao et al., ECCV 2020), so it is treated as research-use data and
MovieShots is credited (docs/decisions.md).

Cross-dataset test: ShotBench (huggingface.co/datasets/Vchitect/ShotBench, Apache 2.0), the
shot-size questions only: 485 frames from 200+ films, mostly Oscar-nominated for cinematography,
labeled by trained annotators in 7 classes (mapped in labels.py).

Rules (from the data look on 2026-10-16):
  - trailerShotScale is split BY FILM (IMDb id in the file name) 70/15/15, seeded. The 6 frames of a
    shot are near-duplicates, and one trailer shares actors, sets and grading.
  - train keeps all 6 frames of a shot; val and test keep only the middle frame, so their n counts
    independent shots, not near-copies.
  - trailer frames with no visible content (99th-percentile gray level under BLACK_P99) are dropped:
    3.6% of train frames are fades and cuts that inherited their shot's label. Val and test take the
    middle VISIBLE frame of each shot; a shot with no visible frame is dropped. ShotBench is left as
    labeled (its one dark frame is an expert-labeled night long shot).
  - a ShotBench answer that spans two of our classes is ambiguous for this task and dropped.
Writes data/processed/shotcheck/{train,val,test,shotbench}.csv and
data/outputs/shotcheck_dataset_stats.json. Frame paths are relative to the data root (data/raw).
"""

import ast
import json
import math
import re
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.shotcheck.frames import data_root
from scripts.shotcheck.labels import SCALE5, scale5_to_scale3, shotbench_to_scale5
from src.almighty.runlog import ROOT

SPLITS = ["train", "val", "test"]
EXTRA_TESTS = ["shotbench"]
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
OUT_DIR = ROOT / "data" / "processed" / "shotcheck"
STATS = ROOT / "data" / "outputs" / "shotcheck_dataset_stats.json"
COLUMNS = ["source", "film", "shot", "frame", "path", "label_raw", "label5", "label3"]
SEED = 0
# A frame whose 99th-percentile gray level (0-255) is under this shows nothing to classify.
BLACK_P99 = 20

TRAILER = {"repo": "emanuelebezzecchi/trailerShotScale", "dir": "trailershotscale",
           "files": ["data.json", "images.tar.gz"]}
SHOTBENCH = {"repo": "Vchitect/ShotBench", "dir": "shotbench", "files": ["test.tsv", "images.tar"]}
SHOTBENCH_IMAGES = "extracted"

_TRAILER_NAME = re.compile(r"^(?P<film>tt\d+)_shot_(?P<shot>\d+)_(?P<frame>\d+)\.\w+$")


# --- download and unpack --------------------------------------------------------------------

def download(root: str | Path | None = None) -> None:
    """Fetch both datasets from the Hugging Face hub into the data root (skips files already there)."""
    from huggingface_hub import hf_hub_download
    root = Path(root or data_root())
    for ds in (TRAILER, SHOTBENCH):
        for name in ds["files"]:
            hf_hub_download(repo_id=ds["repo"], repo_type="dataset", filename=name, local_dir=root / ds["dir"])


def unpack(root: str | Path | None = None) -> None:
    """Unpack trailerShotScale fully and only ShotBench's shot-size frames (485 of 3,049)."""
    root = Path(root or data_root())
    tdir = root / TRAILER["dir"]
    if not any(tdir.rglob("tt*_shot_*_*.jpg")):
        with tarfile.open(tdir / "images.tar.gz") as tar:
            tar.extractall(tdir, filter="data")
    sdir = root / SHOTBENCH["dir"]
    want = {shotbench_path(p) for p in shotbench_questions(sdir / "test.tsv")["path"]}
    missing = [w for w in want if not (sdir / SHOTBENCH_IMAGES / w).exists()]
    if missing:
        with tarfile.open(sdir / "images.tar") as tar:
            keep = [m for m in tar.getmembers() if m.name in want]
            tar.extractall(sdir / SHOTBENCH_IMAGES, members=keep, filter="data")


# --- trailerShotScale -----------------------------------------------------------------------

def parse_trailer_name(name: str) -> dict | None:
    """'tt0444850_shot_0014_2.jpg' -> {film: tt0444850, shot: 14, frame: 2}. None if it does not match."""
    m = _TRAILER_NAME.match(Path(name).name)
    if not m:
        return None
    return {"film": m["film"], "shot": int(m["shot"]), "frame": int(m["frame"])}


def visible_level(path: str | Path) -> float:
    """99th-percentile gray level of a frame, on a 64x36 thumbnail (fast, enough to spot a black frame)."""
    from PIL import Image
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((64, 36)), dtype=np.float32)
    return float(np.percentile(g, 99))


def _find_images(folder: Path) -> dict[str, Path]:
    return {p.name: p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}


def index_trailer(root: Path) -> pd.DataFrame:
    tdir = root / TRAILER["dir"]
    meta = json.loads((tdir / "data.json").read_text())
    found = _find_images(tdir)
    rows, missing = [], []
    for name, label in zip(meta["images"], meta["labels"]):
        parsed = parse_trailer_name(name)
        if parsed is None or label not in SCALE5:
            raise ValueError(f"unexpected trailerShotScale record: {name!r} {label!r}")
        if name not in found:
            missing.append(name)
            continue
        rows.append({"source": "trailershotscale", **parsed, "path": found[name].relative_to(root).as_posix(),
                     "label_raw": label, "label5": label, "level": visible_level(found[name])})
    if missing:
        sample = ", ".join(sorted(found)[:3]) or "none"
        raise FileNotFoundError(
            f"Frames missing: {len(missing)} of {len(meta['images'])} listed in data.json "
            f"(e.g. {missing[0]}). Found {len(found)} image files under {tdir} (e.g. {sample}). "
            f"Run make_dataset.unpack() or check the archive.")
    return pd.DataFrame(rows)


def split_films(films: list[str], seed: int = SEED) -> dict[str, str]:
    """Film -> split. Counts: val and test each get round(15%) of films (at least 1), train the rest."""
    films = sorted(films)
    order = np.random.default_rng(seed).permutation(len(films))
    n_val = max(1, math.floor(FRACTIONS["val"] * len(films) + 0.5))
    n_test = max(1, math.floor(FRACTIONS["test"] * len(films) + 0.5))
    out = {}
    for rank, k in enumerate(order):
        out[films[k]] = "val" if rank < n_val else "test" if rank < n_val + n_test else "train"
    return out


def middle_frames(df: pd.DataFrame) -> pd.DataFrame:
    """One row per shot: the middle frame (index len // 2 of the shot's sorted frames)."""
    df = df.sort_values(["film", "shot", "frame"])
    pos = df.groupby(["film", "shot"]).cumcount()
    size = df.groupby(["film", "shot"])["frame"].transform("size")
    return df[pos == size // 2]


# --- ShotBench ------------------------------------------------------------------------------

def shotbench_path(raw: str) -> str:
    """test.tsv stores paths as a Python list literal: "['image/YWE9AAUK.jpg']"."""
    value = ast.literal_eval(raw) if str(raw).startswith("[") else raw
    return value[0] if isinstance(value, list) else str(value)


def shotbench_questions(tsv: Path) -> pd.DataFrame:
    t = pd.read_csv(tsv, sep="\t")
    return t[t["category"] == "shot size"]


def index_shotbench(root: Path) -> tuple[pd.DataFrame, list[dict]]:
    sdir = root / SHOTBENCH["dir"]
    rows, dropped, missing = [], [], []
    for _, q in shotbench_questions(sdir / "test.tsv").iterrows():
        rel = shotbench_path(q["path"])
        answer = json.loads(q["options"])[str(q["answer"]).strip()]
        label = shotbench_to_scale5(answer)
        if label is None:
            dropped.append({"path": rel, "answer": answer})
            continue
        if not (sdir / SHOTBENCH_IMAGES / rel).exists():
            missing.append(rel)
            continue
        rows.append({"source": "shotbench", "film": Path(rel).stem, "shot": int(q["index"]), "frame": 0,
                     "path": f"{SHOTBENCH['dir']}/{SHOTBENCH_IMAGES}/{rel}", "label_raw": answer,
                     "label5": label})
    if missing:
        raise FileNotFoundError(f"ShotBench frames missing: {len(missing)} (e.g. {missing[0]}). "
                                f"Run make_dataset.unpack().")
    return pd.DataFrame(rows), dropped


# --- build ----------------------------------------------------------------------------------

def build_dataset(root: str | Path | None = None, out_dir: str | Path = OUT_DIR, stats_path: str | Path = STATS,
                  seed: int = SEED) -> dict:
    root, out_dir = Path(root or data_root()), Path(out_dir)
    trailer = index_trailer(root)
    black = trailer["level"] < BLACK_P99
    n_black = int(black.sum())
    which = split_films(trailer["film"].unique().tolist(), seed)   # split before dropping: a film's split never depends on its fades
    trailer = trailer[~black]
    trailer["split"] = trailer["film"].map(which)
    parts = {"train": trailer[trailer["split"] == "train"].sort_values(["film", "shot", "frame"])}
    for s in ("val", "test"):
        parts[s] = middle_frames(trailer[trailer["split"] == s])
    parts["shotbench"], dropped = index_shotbench(root)

    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"seed": seed, "fractions": FRACTIONS, "black_p99": BLACK_P99, "trailer_black_frames_dropped": n_black,
             "splits": {},
             "shotbench_dropped_ambiguous": {"count": len(dropped), "items": dropped}}
    for name, df in parts.items():
        df = df.assign(label3=df["label5"].map(scale5_to_scale3))[COLUMNS].reset_index(drop=True)
        df.to_csv(out_dir / f"{name}.csv", index=False)
        stats["splits"][name] = {"frames": len(df), "films": int(df["film"].nunique()),
                                 "shots": int(df[["film", "shot"]].drop_duplicates().shape[0]),
                                 "label5": dict(Counter(df["label5"])), "label3": dict(Counter(df["label3"]))}
    Path(stats_path).parent.mkdir(parents=True, exist_ok=True)
    Path(stats_path).write_text(json.dumps(stats, indent=2))
    return stats


def load_split(split: str, out_dir: str | Path = OUT_DIR) -> pd.DataFrame:
    path = Path(out_dir) / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not built yet. Run: python setup.py --stage shotcheck --data")
    return pd.read_csv(path)


def pack_frames(archive: str | Path = OUT_DIR / "frames.tar", out_dir: str | Path = OUT_DIR,
                root: str | Path | None = None) -> Path:
    """One tar with exactly the frames the splits use (paths relative to the data root), for Colab."""
    root = Path(root or data_root())
    paths = sorted(set(pd.concat(load_split(s, out_dir) for s in SPLITS + EXTRA_TESTS)["path"]))
    with tarfile.open(archive, "w") as tar:
        for p in paths:
            tar.add(root / p, arcname=p)
    return Path(archive)


def main():
    download()
    unpack()
    stats = build_dataset()
    for name, s in stats["splits"].items():
        print(f"{name:9s}: {s['frames']:6d} frames, {s['shots']:5d} shots, {s['films']:4d} films, {s['label5']}")
    print(f"ShotBench dropped as ambiguous: {stats['shotbench_dropped_ambiguous']['count']}")


if __name__ == "__main__":
    main()
