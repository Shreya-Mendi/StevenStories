"""Which trailer frames go into the reference index, and how their black bars are cropped.

One frame per shot: the middle frame of each train shot (train keeps up to 6 per shot) and the single
frame of each val shot. Test shots never enter, so shotcheck's test numbers stay clean.

Letterbox bars are a property of the trailer, not of the frame. A row (or column) counts as bar when it
is near-black across its whole width. Per frame we take the smaller of the two opposite bars (a
letterbox is symmetric), then cap it at the film's median bar over all its train and val frames: a
night frame can be as black as a bar, and without the cap the crop ate real content (2026-12-19 look:
a dark alley shrank to a box in the middle).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "processed" / "shotcheck"
INDEX_SPLITS = ("train", "val")
SMALL = (480, 270)          # bars are measured on a downscaled grayscale copy
BAR_MEAN, BAR_P98 = 12, 24  # a bar row is dark on average and has no bright pixels


def split_frames(splits=INDEX_SPLITS) -> pd.DataFrame:
    """Every labeled frame of the given splits, with its split name."""
    return pd.concat([pd.read_csv(SPLITS / f"{s}.csv").assign(split=s) for s in splits], ignore_index=True)


def index_shots(frames: pd.DataFrame) -> pd.DataFrame:
    """One row per shot: its middle frame (frame list sorted, index len // 2)."""
    if (frames.split == "test").any():
        raise ValueError("test frames must stay out of the reference index")
    rows = []
    for (film, shot), g in frames.sort_values(["film", "shot", "frame"]).groupby(["film", "shot"], sort=True):
        r = g.iloc[len(g) // 2]
        rows.append({"ref_id": f"{film}_{int(shot):04d}", "split": r.split, "film": film, "shot": int(shot),
                     "frame": int(r.frame), "n_frames": len(g), "path": r.path, "label5": r.label5,
                     "label3": r.label3})
    return pd.DataFrame(rows)


def _run(mean: np.ndarray, p98: np.ndarray) -> int:
    """Length of the leading run of bar-like lines."""
    bar = (mean < BAR_MEAN) & (p98 < BAR_P98)
    return len(bar) if bar.all() else int(np.argmin(bar))


def symmetric_bars(gray: np.ndarray) -> tuple[float, float]:
    """(top/bottom, left/right) bar as a fraction of height and width; min of the two sides each."""
    g = gray.astype(np.float32)
    rm, rp = g.mean(1), np.percentile(g, 98, axis=1)
    cm, cp = g.mean(0), np.percentile(g, 98, axis=0)
    tb = min(_run(rm, rp), _run(rm[::-1], rp[::-1])) / g.shape[0]
    lr = min(_run(cm, cp), _run(cm[::-1], cp[::-1])) / g.shape[1]
    return tb, lr


def frame_bars(path: str) -> tuple[float, float]:
    return symmetric_bars(np.asarray(Image.open(RAW / path).convert("L").resize(SMALL)))


def crop_fractions(index: pd.DataFrame, frames: pd.DataFrame, bars=frame_bars) -> pd.DataFrame:
    """Add crop_tb and crop_lr to the index: own symmetric bar capped at the film's median bar."""
    measured = pd.DataFrame([bars(p) for p in frames.path], columns=["tb", "lr"], index=frames.index)
    film = measured.join(frames.film).groupby("film")[["tb", "lr"]].median()
    own = measured.join(frames.path).drop_duplicates("path").set_index("path")
    out = index.join(own, on="path").join(film.add_prefix("film_"), on="film")
    out["crop_tb"] = np.minimum(out.tb, out.film_tb)
    out["crop_lr"] = np.minimum(out.lr, out.film_lr)
    return out.drop(columns=["tb", "lr", "film_tb", "film_lr"])


def crop_box(width: int, height: int, crop_tb: float, crop_lr: float) -> tuple[int, int, int, int]:
    """Pixel box (x0, y0, x1, y1) of the picture inside the bars."""
    dy, dx = round(height * crop_tb), round(width * crop_lr)
    return dx, dy, width - dx, height - dy


def load_picture(row) -> Image.Image:
    """The frame as RGB with its bars cropped off."""
    im = Image.open(RAW / row.path).convert("RGB")
    return im.crop(crop_box(*im.size, row.crop_tb, row.crop_lr))
