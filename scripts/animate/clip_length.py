"""
How long each clip is, and how many frames that is for each video model.

A shot holds as long as its voice-over line needs (the shot plan's duration_s, at least long enough
to speak the line at ~2.5 words per second, inferred) and never less than MIN_CLIP_S. The frozen
eval set has no durations, so its clips are all MIN_CLIP_S long.

Each model has its own frame rate (Wan2.1 16 fps, LTX-2.5 and HunyuanVideo-1.5 24 fps) and frame
rule: a causal video VAE compresses time by 4 (Wan, HunyuanVideo) or 8 (LTX), keeping the first
frame on its own, so a clip has multiple * k + 1 frames. The frame count is rounded UP to the next
valid count, so a clip is never shorter than the line, and capped at the model's max_frames (the
length it was trained at). A capped clip is marked so the edit stage can hold the last frame.
"""

import math

MIN_CLIP_S = 3.0


def clip_seconds(duration_s: float | None, minimum: float = MIN_CLIP_S) -> float:
    """Seconds of video a shot needs: its planned duration, at least `minimum`."""
    return max(float(duration_s or 0.0), minimum)


def snap_frames(n: float, multiple: int) -> int:
    """Smallest count >= n of the form multiple * k + 1 (k >= 1)."""
    k = max(1, math.ceil((max(n, 2) - 1) / multiple))
    return multiple * k + 1


def frames_for(seconds: float, fps: float, multiple: int, max_frames: int | None = None) -> dict:
    """Frames for a clip of `seconds` at `fps` under the 'multiple * k + 1' rule.

    Returns {"num_frames", "seconds" (what the frames really cover), "capped"}.
    """
    want = snap_frames(seconds * fps, multiple)
    capped = max_frames is not None and want > max_frames
    n = want
    if capped:
        n = (max_frames - 1) // multiple * multiple + 1
    return {"num_frames": int(n), "seconds": round(n / fps, 3), "capped": bool(capped)}


def plan_for(spec, duration_s: float | None) -> dict:
    """Frame plan for one shot on one video model spec (models.VideoModel)."""
    return frames_for(clip_seconds(duration_s), spec.fps, spec.frame_multiple, spec.max_frames)
