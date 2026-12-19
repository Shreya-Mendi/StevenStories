"""
Hand-made features for the classical shot-scale model: HOG + an HSV color histogram.

Why HOG (CV I): shot scale is mostly about how big the main subject is in the frame. A close-up has
a few long, strong edges (the outline of a face); a long shot has many short edges spread across
the frame. HOG on a coarse grid (16 px cells on a 96 x 160 image) captures that layout and ignores
fine texture. The frame is resized to a fixed 5:3 size (between the 1.37 and 1.85 film ratios)
without cropping, because cropping would change the shot scale.

Why a color histogram: close-ups are dominated by a few large color regions (skin, a wall), wide
shots mix many. It is a weak cue, and many CineScale films are black and white, where it carries
almost nothing beyond brightness. Kept small (8 x 4 x 4 bins) so it cannot swamp HOG.

Features are cached per split in data/processed/shotcheck/features/{split}.npz, keyed by a hash of
the feature settings and the frame list, so a changed setting or split rebuilds the cache.
"""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.feature import hog

from scripts.shotcheck.frames import load_frame, resolve_frame
from scripts.shotcheck.labels import SCALE5
from scripts.shotcheck.make_dataset import OUT_DIR

FEATURE_CONFIG = {
    "size_hw": [96, 160],
    "orientations": 9,
    "pixels_per_cell": 16,
    "cells_per_block": 2,
    "hsv_bins": [8, 4, 4],
    "trim_bars": True,
}
CACHE_DIR = OUT_DIR / "features"


def hog_dim(cfg: dict = FEATURE_CONFIG) -> int:
    """Length of the HOG vector: blocks x cells per block x orientations."""
    h, w = cfg["size_hw"]
    cells_h, cells_w = h // cfg["pixels_per_cell"], w // cfg["pixels_per_cell"]
    b = cfg["cells_per_block"]
    return (cells_h - b + 1) * (cells_w - b + 1) * b * b * cfg["orientations"]


def hist_dim(cfg: dict = FEATURE_CONFIG) -> int:
    return int(np.prod(cfg["hsv_bins"]))


def extract_features(rgb: np.ndarray, cfg: dict = FEATURE_CONFIG) -> np.ndarray:
    """One frame (H, W, 3) uint8 RGB, or (H, W) grayscale, to a float32 vector of hog_dim + hist_dim."""
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[:, :, None], 3, axis=2)
    h, w = cfg["size_hw"]
    small = cv2.resize(np.ascontiguousarray(rgb), (w, h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    ppc, cpb = cfg["pixels_per_cell"], cfg["cells_per_block"]
    edges = hog(gray, orientations=cfg["orientations"], pixels_per_cell=(ppc, ppc),
                cells_per_block=(cpb, cpb), block_norm="L2-Hys", feature_vector=True)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, cfg["hsv_bins"], [0, 180, 0, 256, 0, 256]).ravel()
    hist = hist / max(hist.sum(), 1.0)
    return np.concatenate([edges, hist]).astype(np.float32)


def featurize_path(path: str | Path, cfg: dict = FEATURE_CONFIG) -> np.ndarray:
    return extract_features(load_frame(path, trim_bars=cfg["trim_bars"]), cfg)


def featurize_paths(paths: list, cfg: dict = FEATURE_CONFIG, n_jobs: int = -1) -> np.ndarray:
    """Feature matrix (n, d) for a list of absolute frame paths."""
    if not len(paths):
        return np.zeros((0, hog_dim(cfg) + hist_dim(cfg)), dtype=np.float32)
    rows = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(featurize_path)(p, cfg) for p in paths)
    return np.stack(rows)


def _cache_key(paths: list, cfg: dict) -> str:
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    h.update("\n".join(map(str, paths)).encode())
    return h.hexdigest()


def split_features(df: pd.DataFrame, cache_path: str | Path, root: str | Path | None = None,
                   cfg: dict = FEATURE_CONFIG, n_jobs: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """(X, y) for one split, from the cache when the settings and frame list still match.

    y holds class indices into SCALE5.
    """
    cache_path = Path(cache_path)
    key = _cache_key(list(df["path"]), cfg)
    if cache_path.exists():
        cached = np.load(cache_path)
        if str(cached["key"]) == key:
            return cached["X"], cached["y"]
    X = featurize_paths([resolve_frame(p, root) for p in df["path"]], cfg, n_jobs=n_jobs)
    y = np.array([SCALE5.index(c) for c in df["label5"]], dtype=np.int64)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, X=X, y=y, key=np.array(key))
    return X, y
