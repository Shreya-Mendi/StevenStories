"""
Clip files: write and read the mp4s every tier and model produces, and coerce model outputs into one
frame format.

A clip in memory is always a uint8 numpy array of shape (num_frames, height, width, 3) in RGB.
On disk it is an mp4. codec="mp4v" is written by OpenCV and needs no ffmpeg. codec="h264" pipes the
frames to ffmpeg's libx264 (CRF 18, yuv420p, faststart), the small standard format the bake-off
clips are pushed to the private Hugging Face store in. Every tier and model goes through the same
encoder, so compression does not favor any row. If ffmpeg is missing, h264 falls back to mp4v
(clip_codec() says which one is used).
"""

import shutil
import subprocess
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


H264_CRF = 18


def ffmpeg_path() -> str | None:
    """The ffmpeg binary, or None. Colab has it on PATH; the Mac has it in /opt/homebrew/bin."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    brew = Path("/opt/homebrew/bin/ffmpeg")
    return str(brew) if brew.exists() else None


def clip_codec(requested: str = "h264") -> str:
    """The codec write_clip will really use for `requested`."""
    return "h264" if requested == "h264" and ffmpeg_path() else "mp4v"


def _write_h264(frames: np.ndarray, tmp: Path, fps: float, crf: int = H264_CRF) -> None:
    h, w = frames.shape[1:3]
    cmd = [ffmpeg_path(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", f"{float(fps)}", "-i", "-",
           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "medium",
           "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    out = subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), capture_output=True)
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {out.stderr.decode(errors='replace')[-500:]}")


def write_clip(frames, path: str | Path, fps: float, codec: str = "mp4v") -> Path:
    """Write RGB frames to an mp4. Writes to a temp name first so a crash never leaves a half clip
    under the final name (bake-off resumability depends on that)."""
    frames = to_uint8_frames(frames)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.mp4")
    if clip_codec(codec) == "h264":
        _write_h264(frames, tmp, fps)
        tmp.replace(path)
        return path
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
