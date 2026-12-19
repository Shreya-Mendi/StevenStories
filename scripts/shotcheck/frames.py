"""
Film frames: where they live and how one is loaded, the same way for every model.

Split CSVs store each frame path relative to the data root (data/raw), e.g.
trailershotscale/images/tt0444850_shot_0014_2.jpg or shotbench/extracted/image/YWE9AAUK.jpg, so the
same CSV works on the Mac and on Colab after the frames are unpacked to local disk
(SHOTCHECK_DATA_DIR).

Black bars: trailer and film frames are often letterboxed (bars top and bottom) or pillarboxed (bars left and
right). Generated stills have no bars. Bars shrink the picture inside the frame, which reads as a
wider shot, so they are trimmed before any model sees the frame. Trimming is only done when bars
are near-black AND on both opposite sides with similar size, because a dark sky on top alone is
part of the shot, and cutting it would change the shot scale.
"""

import os
from pathlib import Path

import numpy as np
from PIL import Image

from src.almighty.runlog import ROOT

DEFAULT_DATA_DIR = ROOT / "data" / "raw"

# A row or column counts as bar if no pixel in it is brighter than this (0-255).
BAR_MAX_VALUE = 24
# Bars must cover at least this fraction of the side, and the two sides must match within
# BAR_TOLERANCE of the frame size (a letterbox is centered).
BAR_MIN_FRACTION = 0.02
BAR_TOLERANCE = 0.05
# Never trim to less than this fraction of the frame (fade-to-black frames stay whole).
MIN_KEEP_FRACTION = 0.4


def data_root() -> Path:
    """SHOTCHECK_DATA_DIR if set, else data/raw. Read at call time so notebooks can set it late."""
    return Path(os.environ.get("SHOTCHECK_DATA_DIR", DEFAULT_DATA_DIR))


def resolve_frame(path: str | Path, root: str | Path | None = None) -> Path:
    """Absolute path of a frame stored relative to the data root."""
    p = Path(path)
    return p if p.is_absolute() else Path(root or data_root()) / p


# --- black bars -----------------------------------------------------------------------------

def _bar_run(dark: np.ndarray) -> int:
    """Length of the run of True values at the start of a 1-D mask."""
    if dark.all():
        return len(dark)
    return int(np.argmin(dark))


def _paired_bars(dark: np.ndarray) -> tuple[int, int]:
    """(start, end) bar sizes on two opposite sides, or (0, 0) if they do not look like a letterbox."""
    n = len(dark)
    a, b = _bar_run(dark), _bar_run(dark[::-1])
    if min(a, b) < BAR_MIN_FRACTION * n or abs(a - b) > BAR_TOLERANCE * n:
        return 0, 0
    if n - a - b < MIN_KEEP_FRACTION * n:
        return 0, 0
    return a, b


def trim_black_bars(rgb: np.ndarray) -> np.ndarray:
    """Remove centered letterbox and pillarbox bars. Returns the input unchanged if none are found."""
    gray = rgb.max(axis=2) if rgb.ndim == 3 else rgb
    top, bottom = _paired_bars(gray.max(axis=1) <= BAR_MAX_VALUE)
    left, right = _paired_bars(gray.max(axis=0) <= BAR_MAX_VALUE)
    h, w = gray.shape
    return rgb[top:h - bottom, left:w - right]


# --- loading --------------------------------------------------------------------------------

def load_frame(path: str | Path, trim_bars: bool = True) -> np.ndarray:
    """RGB uint8 array (H, W, 3). Black-and-white frames are expanded to 3 equal channels."""
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    return trim_black_bars(rgb) if trim_bars else rgb
