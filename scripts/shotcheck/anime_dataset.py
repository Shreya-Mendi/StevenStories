"""
Shotcheck, anime extension, step 3: drop near-duplicate frames and split by franchise.

Input: the kept frames in data/processed/anime/frames_log.csv (anime_frames.py) and the franchise of
each clip in catalog.csv (anime_catalog.py).

  - near-duplicates: the same cut is sometimes posted twice (a TV and a Blu-ray version, or a longer
    and a shorter clip). Two frames are one picture when their 64-bit difference hash differs in at
    most DUP_BITS bits (same threshold as the trailer data look, inspect_data.DUP_BITS) AND their
    32x32 grayscale thumbnails correlate at DUP_MIN_CORR or more. The hash alone is not enough here:
    on the full run it flagged 204 pairs, every one two different shots from different shows (best
    correlation 0.84), because an 8x8 hash of a frame with a bright centered subject comes out as
    "rising left half, falling right half" whatever the picture is. The frame with the lower post id
    is kept. This runs across franchises, so a copy cannot leak across splits.
  - split by franchise, seeded, with the trailer fractions (70 / 15 / 15 of franchises): a show's art
    style, character designs and color grading would otherwise appear in train and test.
  - each split is shuffled with the seed, so the labeling page shows test frames in a fixed random
    order and a partly labeled test set is still a random sample.

Rows use the shotcheck split schema (make_dataset.COLUMNS) with film = franchise, shot = post id,
frame = the frame index inside the clip. Labels stay empty here; anime_labels.py fills them.

Writes data/processed/anime/frames_{train,val,test}.csv and data/outputs/anime_dataset_stats.json.
"""

import time
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

from scripts.shotcheck.anime_catalog import OUT as ANIME_DIR
from scripts.shotcheck.anime_frames import DATA_ROOT, LOG
from scripts.shotcheck.inspect_data import DUP_BITS, dhash
from scripts.shotcheck.make_dataset import COLUMNS, FRACTIONS, SEED, split_films
from src.almighty.runlog import save_results

SPLITS = ("train", "val", "test")
DUP_MIN_CORR = 0.9   # a re-encode of one frame correlates ~0.98+ (inferred); worst false pair seen: 0.84
THUMB = 32


def thumb_vector(path) -> np.ndarray:
    """32x32 grayscale thumbnail, zero mean and unit length, so a dot product is a correlation."""
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((THUMB, THUMB), Image.BOX), dtype=np.float32).ravel()
    g = g - g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def near_duplicates(hashes: np.ndarray, vectors: np.ndarray | None = None, max_bits: int = DUP_BITS,
                    min_corr: float = DUP_MIN_CORR) -> tuple[np.ndarray, int]:
    """Mask of frames that repeat an earlier one (input order decides "earlier"), and how many
    hash matches the correlation check turned down. Without vectors the hash alone decides."""
    h = hashes.astype(np.uint64)
    drop = np.zeros(len(h), dtype=bool)
    rejected = 0
    for i in range(len(h)):
        if drop[i]:
            continue
        later = np.arange(i + 1, len(h))
        later = later[~drop[later]]
        cand = later[np.bitwise_count(h[i] ^ h[later]) <= max_bits]
        if vectors is not None and len(cand):
            same = vectors[cand] @ vectors[i] >= min_corr
            rejected += int((~same).sum())
            cand = cand[same]
        drop[cand] = True
    return drop, rejected


def build(log: pd.DataFrame, catalog: pd.DataFrame, root=DATA_ROOT, seed: int = SEED) -> tuple[dict, dict]:
    kept = log[log["status"] == "kept"].merge(catalog[["post_id", "franchise"]], on="post_id")
    kept = kept.sort_values("post_id").reset_index(drop=True)
    on_disk = kept["path"].map(lambda p: (root / p).is_file())   # cv2.imwrite fails silently on a full disk
    missing = int((~on_disk).sum())
    kept = kept[on_disk].reset_index(drop=True)
    hashes = np.array([dhash(root / p) for p in kept["path"]], dtype=np.uint64)
    vectors = np.stack([thumb_vector(root / p) for p in kept["path"]]) if len(kept) else None
    dup, rejected = near_duplicates(hashes, vectors)
    frames = kept[~dup]
    which = split_films(sorted(frames["franchise"].unique()), seed=seed)
    frames = frames.assign(split=frames["franchise"].map(which))
    out = {}
    for name in SPLITS:
        part = frames[frames["split"] == name]
        part = part.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        out[name] = pd.DataFrame({
            "source": "sakuga", "film": part["franchise"], "shot": part["post_id"],
            "frame": part["frame_idx"], "path": part["path"],
            "label_raw": "", "label5": "", "label3": ""})[COLUMNS]
    stats = {
        "seed": seed, "fractions_of_franchises": FRACTIONS, "dup_bits": DUP_BITS,
        "dup_min_corr": DUP_MIN_CORR,
        "frames_kept_by_extractor": int(len(kept)) + missing,
        "frames_missing_on_disk": missing,
        "hash_matches_rejected_by_corr": rejected,
        "near_duplicates_dropped": int(dup.sum()),
        "frames": {n: int(len(out[n])) for n in SPLITS},
        "franchises": {n: int(out[n]["film"].nunique()) for n in SPLITS},
        "largest_franchise_share": {n: round(float(out[n]["film"].value_counts(normalize=True).iloc[0]), 4)
                                    for n in SPLITS if len(out[n])},
        "aspect_ratios": dict(Counter((kept["width"] / kept["height"]).round(2).astype(str)).most_common(6)),
    }
    return out, stats


def main():
    t0 = time.time()
    log = pd.read_csv(LOG)
    catalog = pd.read_csv(ANIME_DIR / "catalog.csv")
    out, stats = build(log, catalog)
    for name, df in out.items():
        df.to_csv(ANIME_DIR / f"frames_{name}.csv", index=False)
    save_results("anime_dataset_stats", stage="shotcheck", model="anime_dataset", split="all",
                 n=stats["frames"], metrics={}, seed=SEED, code_files=[__file__],
                 seconds=time.time() - t0, extra=stats)
    print(stats)


if __name__ == "__main__":
    main()
