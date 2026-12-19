"""
Clip files: write and read the mp4s every tier and model produces, and coerce model outputs into one
frame format.

A clip in memory is always a uint8 numpy array of shape (num_frames, height, width, 3) in RGB.
On disk it is an mp4 written by OpenCV with the mp4v codec, which needs no ffmpeg install on
the Mac or on Colab.
"""

from pathlib import Path

import cv2
import numpy as np


def to_uint8_frames(frames) -> np.ndarray:
    """Turn whatever a pipeline returns into (n, h, w, 3) uint8 RGB.

    Accepts a list of PIL images, a list of arrays, or an array in [0, 1] float or [0, 255] uint8,
    with an optional leading batch axis of size 1, channels last or channels first.
    """
    if isinstance(frames, (list, tuple)):
        frames = np.stack([np.asarray(f) for f in frames])
    if hasattr(frames, "detach"):  # a torch tensor, without importing torch
        frames = frames.detach().float().cpu().numpy()
    arr = np.asarray(frames)
    if arr.ndim == 5 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 4:
        raise ValueError(f"expected 4 dims (frames, h, w, c), got shape {arr.shape}")
    if arr.shape[-1] not in (1, 3) and arr.shape[1] in (1, 3):
        arr = np.moveaxis(arr, 1, -1)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.max(initial=0.0) <= 1.0 + 1e-6:
            arr = arr * 255.0
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def write_clip(frames, path: str | Path, fps: float) -> Path:
    """Write RGB frames to an mp4. Writes to a temp name first so a crash never leaves a half clip
    under the final name (bake-off resumability depends on that)."""
    frames = to_uint8_frames(frames)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.mp4")
    h, w = frames.shape[1:3]
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not open a video writer for {tmp}")
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    tmp.replace(path)
    return path


def read_clip(path: str | Path) -> tuple[np.ndarray, float]:
    """Read an mp4 into (n, h, w, 3) uint8 RGB frames and its fps."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open clip {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"clip {path} has no frames")
    return np.stack(frames), float(fps)
