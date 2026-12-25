"""
Shot 0's still, from two pictures of the same run.

S01_00_s5 has the desk, the rain and a big frame, but the boy in it has his eyes closed and his head bowed, which can read as a
memorial portrait, and a second small photo stands beside him. So:
  1. the small photo is taken away: each row of its box is refilled from the picture just left of it to the picture just right of it (the
     wall and the desk both run straight across), with a little grain on top;
  2. KENJI_boy_s2, the same boy laughing in the snow in a red and navy scarf, goes into the frame, dimmed to the room's light, with the
     frame's shadow along its top and left edge.

    python stories/round-one-pickups/chosen/one_photo.py <S01_00_s5.png> <KENJI_boy_s2.png> <out.png> [<photo alone.png>]
"""

import sys

import cv2
import numpy as np

BOX = (916, 396, 1180, 700)          # x0, y0, x1, y1 around the small photo and its reflection
EDGE = 14                            # columns averaged on each side
FRAME = [[443, 143], [840, 143], [846, 616], [434, 616]]        # the frame's opening: top left, top right, bottom right, bottom left
SNAP = (452, 14, 560, 644)           # x, y, w, h of the boy in KENJI_boy_s2
LIGHT = np.array([0.80, 0.80, 0.84], np.float32)                # blue, green, red: a dim room, a little warm from the lamp


def snapshot(boy):
    x, y, w, h = SNAP
    return cv2.resize(boy[y: y + h, x: x + w], (824, 948), interpolation=cv2.INTER_AREA)


def framed(room, snap):
    h, w = snap.shape[:2]
    to = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(FRAME))
    size = room.shape[1::-1]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    shadow = 1 - 0.55 * np.exp(-y / 26) - 0.35 * np.exp(-x / 22) - 0.12 * np.exp(-(w - x) / 14)
    sheen = 14 * np.clip(1 - np.abs((x + 0.55 * y) / w - 1.18) / 0.10, 0, 1)            # a faint reflection across the glass
    lit = np.clip(snap.astype(np.float32) * LIGHT * shadow[..., None] + sheen[..., None], 0, 255)
    laid = cv2.warpPerspective(cv2.GaussianBlur(lit, (0, 0), 0.8), to, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    free = np.zeros(room.shape[:2], np.uint8)
    cv2.fillConvexPoly(free, np.int32(FRAME), 255, cv2.LINE_AA)
    a = cv2.GaussianBlur(free, (0, 0), 0.7).astype(np.float32)[..., None] / 255
    return room * (1 - a) + laid * a


def main(src, boy, out, alone=None):
    img = cv2.imread(src).astype(np.float32)
    x0, y0, x1, y1 = BOX
    left = cv2.GaussianBlur(img[y0:y1, x0 - EDGE: x0].mean(1, keepdims=True), (1, 3), 0).reshape(-1, 1, 3)
    right = cv2.GaussianBlur(img[y0:y1, x1: x1 + EDGE].mean(1, keepdims=True), (1, 3), 0).reshape(-1, 1, 3)
    t = np.linspace(0, 1, x1 - x0, dtype=np.float32)[None, :, None]
    grain = np.random.default_rng(0).normal(0, 1.0, (y1 - y0, x1 - x0, 1)).astype(np.float32)
    fill = left * (1 - t) + right * t + cv2.GaussianBlur(grain, (0, 0), 0.8)[..., None]
    soft = np.zeros(img.shape[:2], np.float32)
    soft[y0 + 6: y1 - 6, x0 + 6: x1 - 6] = 1
    soft = cv2.GaussianBlur(soft, (0, 0), 3)[..., None]
    whole = img.copy()
    whole[y0:y1, x0:x1] = fill
    snap = snapshot(cv2.imread(boy))
    if alone:
        cv2.imwrite(alone, snap)
    cv2.imwrite(out, np.clip(framed(img * (1 - soft) + whole * soft, snap), 0, 255).astype(np.uint8))


if __name__ == "__main__":
    main(*sys.argv[1:])
