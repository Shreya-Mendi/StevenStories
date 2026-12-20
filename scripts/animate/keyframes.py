"""
The animate stage's input contract: one keyframe still per shot per mode, plus the story JSON.

    <keyframes>/<mode>/<shot_id>.png      mode is "live_action" or "anime"; .jpg/.jpeg/.webp also
                                          accepted; any size, RGB. Each video model center-crops it
                                          to its own aspect and resizes it (models.fit_image).
    <story JSON>                          the shot plan: data/examples/eval_shots.json for the
                                          bake-off, stories/<slug>/story.json for a film. Per shot:
                                          id, camera_move, beat; optional characters,
                                          people_in_frame, scale, duration_s (clip_length.py).

The stills stage writes these keyframes (it is built in parallel and nothing here imports it). Any
folder in this layout works, so the stills stage's output can be copied, unzipped or pulled from the
Hugging Face store into it.

Keyframes must be our own generated stills. Trailer frames are unlicensed and the anime frames are
studio-owned, so neither may ever be a keyframe, and nothing here reads them.

For the CPU smoke run, placeholder_keyframes() draws synthetic stand-ins: a multi-scale noise
background (so optical flow is defined everywhere) with one simple figure per person in frame,
sized by the shot scale. The timing probe may also use a placeholder when the real keyframe is not
there yet, because diffusion cost does not depend on the picture; it records that it did.
"""

from pathlib import Path

import numpy as np

MODES = ("live_action", "anime")
SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")

# Figure height as a fraction of frame height for each shot scale (a full shot shows the whole body).
FIGURE_HEIGHT = {"ECS": 2.4, "CS": 1.6, "MS": 1.1, "FS": 0.75, "LS": 0.3}


def keyframe_path(keyframes_dir, mode: str, shot_id: str) -> Path | None:
    """The keyframe for one shot in one mode, or None if it is not there."""
    base = Path(keyframes_dir) / mode / shot_id
    for suffix in SUFFIXES:
        p = base.with_suffix(suffix)
        if p.exists():
            return p
    return None


def check_keyframes(keyframes_dir, shot_ids, modes=MODES) -> dict:
    """{mode: {"found": n, "missing": [ids]}} for the shots the run needs."""
    out = {}
    for mode in modes:
        missing = [s for s in shot_ids if keyframe_path(keyframes_dir, mode, s) is None]
        out[mode] = {"found": len(shot_ids) - len(missing), "missing": missing}
    return out


def _people(shot: dict) -> int:
    n = shot.get("people_in_frame")
    if n is None:
        n = len(shot.get("characters") or [])
    return int(n)


def placeholder_image(shot: dict, size=(832, 480), seed: int = 0) -> np.ndarray:
    """A synthetic keyframe: textured background plus one figure (head + body) per person."""
    import cv2

    from scripts.animate.camera_grader import textured_image

    w, h = size
    rng = np.random.default_rng(seed)
    img = textured_image(rng, h, w, "noise")
    img = (img.astype(np.float32) * 0.6 + 40).astype(np.uint8)
    n = _people(shot)
    fig_h = FIGURE_HEIGHT.get(str(shot.get("scale", "MS")).upper(), 1.1) * h
    for i in range(n):
        cx = int(w * (i + 1) / (n + 1))
        top = int(h * 0.55 - fig_h * 0.45)
        head_r = max(4, int(fig_h * 0.11))
        color = tuple(int(c) for c in rng.integers(60, 230, 3))
        cv2.circle(img, (cx, top + head_r), head_r, color, -1)
        body_w = int(head_r * 2.4)
        cv2.rectangle(img, (cx - body_w // 2, top + 2 * head_r), (cx + body_w // 2, int(top + fig_h)),
                      color, -1)
    return img


def placeholder_keyframes(shots: list[dict], out_dir, modes=MODES, size=(832, 480)) -> list[Path]:
    """Write a placeholder keyframe for every shot and mode that has none. Returns the new paths."""
    from PIL import Image

    made = []
    for m, mode in enumerate(modes):
        for i, shot in enumerate(shots):
            sid = str(shot.get("id", shot.get("shot_id")))
            if keyframe_path(out_dir, mode, sid) is not None:
                continue
            p = Path(out_dir) / mode / f"{sid}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(placeholder_image(shot, size, seed=1000 * m + i)).save(p)
            made.append(p)
    return made
