"""
Shot 9's still: the picture model drew open scissors but never a thread between them, so the thread is drawn here.

Takes S01_09_s3 (hand and open blades), crops to the hand and the blades, and draws one taut strand of red yarn across the gap:
behind the upper blade, in front of the lower one, the way a thread sits in scissors about to close.

    python stories/round-one-pickups/chosen/thread.py <S01_09_s3.png> <out.png>
"""

import sys

import cv2
import numpy as np

CROP = (644, 36, 700, 400)                        # x, y, w, h in the 1344x768 picture: leaves out the second handle, which is broken
SIZE = (1344, 768)
TOP, BOTTOM = (1010.0, -20.0), (872.0, 790.0)     # the strand, in the finished picture
WIDTH = 13.0
UPPER_BLADE_Y = (60, 210)                         # where the strand crosses the upper blade, and may be hidden by it


def strand(size, top, bottom, width, scale=3):
    """(colour, alpha) of a two-ply yarn: a tube shaded across its width, with slanted plies along it and a few stray fibres."""
    w, h = size[0] * scale, size[1] * scale
    a, b = np.array(top) * scale, np.array(bottom) * scale
    d = (b - a) / np.linalg.norm(b - a)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    along = (x - a[0]) * d[0] + (y - a[1]) * d[1]
    across = (x - a[0]) * -d[1] + (y - a[1]) * d[0]
    r = width * scale / 2 * (1 + 0.07 * np.sin(along / (5.5 * scale)))
    u = across / r
    alpha = np.clip((1 - np.abs(u)) * r / scale + 0.5, 0, 1)
    round_ = np.sqrt(np.clip(1 - u ** 2, 0, 1))
    ply = 0.5 + 0.5 * np.sin(along / (3.6 * scale) + 2.4 * u)
    light = np.clip(0.32 + 0.45 * round_ + 0.30 * ply * round_ + 0.22 * np.clip(-u, 0, 1), 0, 1.25)
    colour = light[..., None] * np.array([48, 34, 226], np.float32) + (np.clip(light - 0.95, 0, 1) * 260)[..., None]
    small = lambda m: cv2.resize(m, size, interpolation=cv2.INTER_AREA)        # noqa: E731
    return small(colour), small(alpha)


def blade_mask(img):
    """The bright steel of the upper blade, where the strand passes behind it."""
    grey = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
    m = np.zeros(grey.shape, np.uint8)
    y0, y1 = UPPER_BLADE_Y
    m[y0:y1] = (grey[y0:y1] > 74) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return cv2.GaussianBlur(m, (0, 0), 1.0).astype(np.float32) / 255


def main(src, out):
    x, y, w, h = CROP
    img = cv2.resize(cv2.imread(src)[y: y + h, x: x + w], SIZE, interpolation=cv2.INTER_LANCZOS4)
    colour, alpha = strand(SIZE, TOP, BOTTOM, WIDTH)
    alpha = alpha * (1 - blade_mask(img))
    shade = cv2.GaussianBlur(np.roll(alpha, (6, 9), (0, 1)), (0, 0), 5)[..., None]
    glow = cv2.GaussianBlur(alpha, (0, 0), 16)[..., None] * np.array([18, 12, 90], np.float32)
    base = img.astype(np.float32) * (1 - 0.35 * shade) + glow
    done = base * (1 - alpha[..., None]) + colour * alpha[..., None]
    cv2.imwrite(out, np.clip(done, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    main(*sys.argv[1:])
