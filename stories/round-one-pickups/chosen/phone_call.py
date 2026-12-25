"""
Shot 11B, made on the Mac: the picture model's phone with a blank lit screen, and on it the call to Kenji.

The hand holds still for these three seconds, so no video model is needed. The calling screen (his photo, his name, "calling...",
then the seconds once he picks up) is drawn here, laid onto the screen in the picture's own perspective, and kept under the thumb and
the notch by the screen's own mask. The camera is a slow push in.

    python stories/round-one-pickups/chosen/phone_call.py <S01_11B_s3.png> <kenji photo.png> <out.mp4> [--still out.png]
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.animate.clips import write_clip  # noqa: E402

QUAD = np.float32([[639, 20], [881, 100], [658, 566], [427, 472]])       # the screen's corners: top left, top right, bottom right, bottom left
SCREEN = (1012, 2080)
FONT = "/System/Library/Fonts/Avenir Next.ttc"
FPS, SECONDS, ANSWERED_AT = 24, 3.0, 1.75                                # he picks up just before "Dad?"
SIZE = (1280, 720)
PUSH = 1.10
FACE = (0.5, 0.37, 0.70)                                                 # centre x, centre y, width of the face crop, as shares of the photo


def font(px, index=0):
    return ImageFont.truetype(FONT, px, index=index)


def calling(photo: Image.Image, t: float) -> np.ndarray:
    """The phone's screen, t seconds into the shot."""
    w, h = SCREEN
    ramp = np.linspace(0, 1, h)[:, None, None]
    img = Image.fromarray((np.array([250, 244, 234]) * (1 - ramp) + np.array([226, 232, 240]) * ramp).repeat(w, 1).astype(np.uint8))
    d = ImageDraw.Draw(img)
    r, cx, cy = 215, w // 2, 470
    if t < ANSWERED_AT:                                                  # rings going out from the photo while it calls
        for k in range(2):
            p = (t / 1.2 + k / 2) % 1
            q, shade = r + 24 + 120 * p, int(236 - 40 * (1 - p))
            d.ellipse([cx - q, cy - q, cx + q, cy + q], outline=(shade, shade - 14, shade - 26), width=9)
    pw, ph = photo.size
    side = FACE[2] * pw
    box = [FACE[0] * pw - side / 2, FACE[1] * ph - side / 2, FACE[0] * pw + side / 2, FACE[1] * ph + side / 2]
    face = photo.crop([int(v) for v in box]).resize((2 * r, 2 * r), Image.LANCZOS)
    mask = Image.new("L", (4 * r, 4 * r), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, 4 * r - 1, 4 * r - 1], fill=255)
    img.paste(face, (cx - r, cy - r), mask.resize((2 * r, 2 * r), Image.LANCZOS))
    d.text((cx, 850), "Kenji", font=font(230), fill=(38, 34, 34), anchor="mm")
    says = "calling" + "." * (1 + int(t / 0.4) % 3) if t < ANSWERED_AT else f"00:0{int(t - ANSWERED_AT)}"
    d.text((cx - (0 if t >= ANSWERED_AT else 150), 1015), says, font=font(92), fill=(120, 112, 110), anchor="mm" if t >= ANSWERED_AT else "lm")
    d.ellipse([cx - 120, 1700, cx + 120, 1940], fill=(206, 40, 46))
    d.rounded_rectangle([cx - 66, 1800, cx + 66, 1840], 20, fill=(255, 250, 244))
    return np.asarray(img)


def screen_mask(picture: np.ndarray) -> np.ndarray:
    """The lit part of the screen: what the thumb, the notch and the bezel leave free."""
    white = (picture.min(2) > 215).astype(np.uint8)
    _, labels = cv2.connectedComponents(white, connectivity=4)
    m = (labels == labels[420, 730]).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), 0.8)[..., None]


def frame(picture, mask, photo, t):
    to = cv2.getPerspectiveTransform(np.float32([[0, 0], [SCREEN[0], 0], [SCREEN[0], SCREEN[1]], [0, SCREEN[1]]]), QUAD)
    small = 4                                                            # the screen is drawn 4x larger than it lands, so blur first
    ui = cv2.GaussianBlur(calling(photo, t), (0, 0), small / 2.6)
    laid = cv2.warpPerspective(ui, to, picture.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    lit = picture.astype(np.float32) * (1 - mask) + laid * mask
    u = t / SECONDS
    z = 1.04 + (PUSH - 1.0) * u * u * (3 - 2 * u)
    h, w = picture.shape[:2]
    fx, fy = 660, 30                                                     # push toward the screen, keeping the phone's top edge in frame
    cw, ch = w / z, h / z
    x0, y0 = np.clip(fx - cw * fx / w, 0, w - cw), np.clip(fy - ch * fy / h, 0, h - ch)
    m = np.float32([[SIZE[0] / cw, 0, -x0 * SIZE[0] / cw], [0, SIZE[1] / ch, -y0 * SIZE[1] / ch]])
    return np.clip(cv2.warpAffine(lit, m, SIZE, flags=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("picture"), ap.add_argument("photo"), ap.add_argument("out"), ap.add_argument("--still")
    a = ap.parse_args()
    pic = np.asarray(Image.open(a.picture).convert("RGB"))
    face, free = Image.open(a.photo).convert("RGB"), screen_mask(pic)
    write_clip(np.stack([frame(pic, free, face, i / FPS) for i in range(round(FPS * SECONDS))]), a.out, FPS, codec="h264")
    if a.still:
        Image.fromarray(frame(pic, free, face, 1.0)).save(a.still)
