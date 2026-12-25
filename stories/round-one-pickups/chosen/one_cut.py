"""
Shot 9's second clip (S01_09B) cuts the thread between the blades, but also grows a third, loose bit of thread sideways out
of the cut. This takes that bit out of every frame and changes nothing else. Its pixels are filled along the direction of the
blade it lies on, from the first clear pixel on each side, so the blade's edge carries on straight through.
--hold repeats the first frame, so the blades close after the line is said.

  python stories/round-one-pickups/chosen/one_cut.py <S01_09B.mp4 from Kaggle> <out.mp4> [--hold 0.5]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.animate.clips import read_clip, write_clip  # noqa: E402

FIRST, LAST = 29, 65            # frames in which the loose bit shows
LEFT, TOP = 395, 195            # nothing left of or above this is touched: the hand and the thread's upper end are there
KEEP = 15                       # px kept to the left of the thread's right edge: the thread and its glow
ANGLES = np.radians(np.arange(16, 38, 2))   # the lower blade's slope, closed to open
REACH = 170                     # px searched along the blade for a clear pixel


def red(rgb):
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    return (r > 70) & (r - g > 45) & (r - b > 35)


def grow(mask, px):
    return cv2.dilate(mask.astype(np.uint8), np.ones((px, px), np.uint8)).astype(bool)


def track(rgb, line, near=14):
    """The lower thread's right edge as x = a*y + b, followed from the last frame's line; None once it has left the picture."""
    m = red(rgb)
    ys = np.arange(300, rgb.shape[0])
    ys = ys[m[ys].any(1)]
    xs = rgb.shape[1] - 1 - m[ys, ::-1].argmax(1)
    ok = np.abs(xs - np.polyval(line, ys)) < near
    if ok.sum() < 6:
        return None
    if ok.sum() > 60:
        return np.polyfit(ys[ok], xs[ok], 1)
    return np.array([line[0], np.median(xs[ok] - line[0] * ys[ok])])


def loose_bit(rgb, line):
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    edge = np.polyval(line, yy) if line is not None else np.full((h, w), 700.0)
    seed = red(rgb) & (xx > LEFT) & (yy > TOP) & (xx < edge - KEEP - 12)
    if seed.sum() < 8:
        seed = red(rgb) & (xx > LEFT) & (yy > TOP) & (xx < edge - KEEP)
    if not seed.any():
        return seed
    rows = np.nonzero(seed.any(1))[0]
    return grow(red(rgb), 9) & (xx > LEFT) & (xx < edge - KEEP) & (yy >= rows[0] - 8) & (yy <= rows[-1] + 8)


def fill(rgb, mask):
    if not mask.any():
        return rgb
    img, busy = rgb.astype(np.float32), grow(red(rgb), 9) | mask
    h, w = mask.shape
    py, px = np.nonzero(mask)
    best = None
    for angle in ANGLES:
        ends = []
        for way in (-1, 1):
            found, value, dist = np.zeros(len(py), bool), np.zeros((len(py), 3), np.float32), np.full(len(py), 1e6, np.float32)
            for k in range(2, REACH, 2):
                y = np.rint(py + way * k * np.sin(angle)).astype(int)
                x = np.rint(px + way * k * np.cos(angle)).astype(int)
                hit = ~found & (y >= 0) & (y < h) & (x >= 0) & (x < w)
                hit[hit] = ~busy[y[hit], x[hit]]
                value[hit], dist[hit], found[hit] = img[y[hit], x[hit]], k, True
                if found.all():
                    break
            ends.append((found, value, dist))
        (fl, vl, dl), (fr, vr, dr) = ends
        both = fl & fr
        cost = float(np.abs(vl[both] - vr[both]).mean()) if both.any() else np.inf
        if best is None or cost < best[0]:
            t = (dl / (dl + dr))[:, None]
            best = (cost, np.where(both[:, None], vl * (1 - t) + vr * t, np.where(fl[:, None], vl, vr)))
    filled = img.copy()
    filled[py, px] = best[1]
    calm = cv2.GaussianBlur(filled, (3, 3), 0)
    filled[py, px] = calm[py, px]
    return np.clip(filled, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--hold", type=float, default=0.0, help="seconds the first frame is held; the end is cut by as much")
    a = ap.parse_args()
    frames, fps = read_clip(a.clip)
    out = frames.copy()
    line = track(frames[FIRST - 1], np.array([-0.17, 622.0]), near=30)
    for i in range(FIRST, LAST + 1):
        line = track(frames[i], line) if line is not None else None
        out[i] = fill(frames[i], loose_bit(frames[i], line))
    n = round(a.hold * fps)
    if n:
        out = np.concatenate([np.repeat(out[:1], n, 0), out[:-n]])
    write_clip(out, a.out, fps, codec="h264")


if __name__ == "__main__":
    main()
