"""
The naive animate tier: Ken Burns. One still plus one camera move becomes a clip by sliding and
scaling a crop window over the still. No model, no learned motion, no parallax.

How each move is faked (the crop window always keeps the output aspect ratio):
  - dolly_in: the window shrinks around the center, so the content grows (progressive center zoom).
  - dolly_out: the reverse, the window grows back to the full frame.
  - dolly_left / pan_left: the window slides left across the still, so the content moves right.
  - dolly_right / pan_right: the window slides right.
  - jib_up / tilt_up: the window slides up, so the content moves down.
  - jib_down / tilt_down: the window slides down.
  - static: the window does not move.
These follow the sign conventions in camera_moves.py, so the camera grader reads a Ken Burns
dolly_left as "left".

Motion is eased with a cosine ease-in-out, the way an editor would keyframe it, and zoom is
interpolated in log scale so the zoom speed looks constant. Each frame is rendered with a sub-pixel
affine warp (cv2.warpAffine, bilinear) instead of an integer crop, so slow moves do not stutter.

This tier is the floor the classical and deep learning tiers have to beat. It always hits the
requested camera move, because the move is applied by geometry. What it cannot do is anything a
real camera move shows: parallax, occlusion, a subject that moves.
"""

import cv2
import numpy as np

from scripts.animate.camera_moves import GRADED_CLASS, normalize_move
from scripts.animate.clips import write_clip

DEFAULT_FPS = 24
DEFAULT_SECONDS = 3.0
DEFAULT_SIZE = (832, 480)  # (width, height), 480p 16:9-ish, divisible by 32 like the video models
DEFAULT_ZOOM = 1.25  # dolly_in ends with the window 1/1.25 of its start size
DEFAULT_TRAVEL = 0.15  # lateral and vertical moves cross 15% of the output frame


def ease_in_out(t: np.ndarray | float) -> np.ndarray | float:
    """Cosine ease-in-out on [0, 1]: starts and ends at zero speed."""
    return 0.5 - 0.5 * np.cos(np.pi * np.asarray(t, dtype=np.float64))


def num_frames_for(fps: float, seconds: float) -> int:
    return max(1, int(round(fps * seconds)))


def crop_windows(move: str, n: int, src_size: tuple[int, int], out_size: tuple[int, int], *,
                 zoom: float = DEFAULT_ZOOM, travel: float = DEFAULT_TRAVEL,
                 ease: bool = True) -> np.ndarray:
    """Per-frame crop window as rows of (center_x, center_y, scale) in source pixels.

    scale is source pixels per output pixel, so the window is (scale * out_w) x (scale * out_h).
    """
    move = normalize_move(move)
    src_w, src_h = src_size
    out_w, out_h = out_size
    t = np.linspace(0.0, 1.0, n) if n > 1 else np.zeros(1)
    p = ease_in_out(t) if ease else t
    s_fit = min(src_w / out_w, src_h / out_h)  # largest window that fits inside the still
    cx, cy = src_w / 2.0, src_h / 2.0
    cls = GRADED_CLASS[move]

    if cls == "static":
        rows = [(cx, cy, s_fit)] * n
    elif cls in ("in", "out"):
        q = p if cls == "in" else 1.0 - p
        scale = s_fit * np.power(zoom, -q)  # log-scale interpolation
        rows = [(cx, cy, s) for s in scale]
    else:
        s = s_fit / (1.0 + travel)  # leave room to slide by `travel` of the frame
        if cls in ("left", "right"):
            span = travel * out_w * s
            # camera left: window center goes from right of center to left of center
            sign = -1.0 if cls == "left" else 1.0
            xs = cx + sign * span * (p - 0.5)
            rows = [(x, cy, s) for x in xs]
        else:
            span = travel * out_h * s
            sign = -1.0 if cls == "up" else 1.0  # camera up: window moves toward y = 0
            ys = cy + sign * span * (p - 0.5)
            rows = [(cx, y, s) for y in ys]
    return np.asarray(rows, dtype=np.float64)


def render_window(image: np.ndarray, window, out_size: tuple[int, int]) -> np.ndarray:
    """Render one crop window to an out_size frame with a sub-pixel affine warp."""
    cx, cy, s = window
    out_w, out_h = out_size
    x0 = cx - s * out_w / 2.0
    y0 = cy - s * out_h / 2.0
    # Output pixel center (u + 0.5) maps to source x0 + (u + 0.5) * s, in pixel-center coordinates.
    m = np.array([[s, 0.0, x0 + 0.5 * s - 0.5], [0.0, s, y0 + 0.5 * s - 0.5]], dtype=np.float64)
    return cv2.warpAffine(image, m, (out_w, out_h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT_101)


def as_rgb_array(image) -> np.ndarray:
    arr = np.asarray(image.convert("RGB")) if hasattr(image, "convert") else np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.dtype != np.uint8:
        raise ValueError("expected a uint8 image")
    return np.ascontiguousarray(arr[..., :3])


def prepare_still(image, size: tuple[int, int], zoom: float = DEFAULT_ZOOM) -> np.ndarray:
    """RGB uint8 array of the still. A still much larger than the clip is shrunk once with area
    averaging so the bilinear warp does not alias, keeping 1.25x headroom for the zoom moves."""
    img = as_rgb_array(image)
    s_fit = min(img.shape[1] / size[0], img.shape[0] / size[1])
    if s_fit > 2.0:
        f = 1.25 * max(1.0, zoom) / s_fit
        img = cv2.resize(img, (round(img.shape[1] * f), round(img.shape[0] * f)),
                         interpolation=cv2.INTER_AREA)
    return img


def ken_burns_frames(image, move: str, *, fps: float = DEFAULT_FPS, seconds: float = DEFAULT_SECONDS,
                     size: tuple[int, int] = DEFAULT_SIZE, zoom: float = DEFAULT_ZOOM,
                     travel: float = DEFAULT_TRAVEL, ease: bool = True) -> np.ndarray:
    """Still (PIL image or HxWx3 uint8 RGB array) + move -> (n, h, w, 3) uint8 RGB frames.

    n = round(fps * seconds). Deterministic: the same inputs give the same bytes.
    """
    img = prepare_still(image, size, zoom)
    n = num_frames_for(fps, seconds)
    windows = crop_windows(move, n, (img.shape[1], img.shape[0]), size, zoom=zoom, travel=travel,
                           ease=ease)
    return np.stack([render_window(img, w, size) for w in windows])


def ken_burns_clip(image, move: str, out_path, *, fps: float = DEFAULT_FPS,
                   seconds: float = DEFAULT_SECONDS, size: tuple[int, int] = DEFAULT_SIZE,
                   zoom: float = DEFAULT_ZOOM, travel: float = DEFAULT_TRAVEL, ease: bool = True):
    """Render a Ken Burns clip and write it as an mp4. Returns the path."""
    frames = ken_burns_frames(image, move, fps=fps, seconds=seconds, size=size, zoom=zoom,
                              travel=travel, ease=ease)
    return write_clip(frames, out_path, fps)


def seconds_for_frames(num_frames: int, fps: float) -> float:
    """Inverse of num_frames_for, so a tier can match a video model's exact frame count."""
    return num_frames / float(fps)
