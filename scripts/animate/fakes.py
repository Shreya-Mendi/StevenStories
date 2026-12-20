"""
CPU stand-ins for the GPU parts of the animate stage, used by the smoke run and the tests. No
weights, no downloads.

FakeVideoGenerator behaves like models.DiffusersVideoGenerator from the outside: it honors the
spec's fps, frame rule and num_frames, can be told to run out of memory under a given memory plan
(to exercise the probe's fallback), and takes a fixed extra time per clip so the probe's pick is
deterministic. Its frames are a Ken Burns move of the keyframe plus a little noise, at a reduced
size so the smoke run is quick.
"""

import time

import numpy as np

from scripts.animate.ken_burns import ken_burns_frames
from scripts.animate.models import VIDEO_MODELS, output_size

# Extra seconds per clip, so the fake models finish in a known order: LTX, then Hunyuan, then Wan.
FAKE_SECONDS = {"ltx25-22b-distilled": 0.05, "hunyuan15-i2v-480p-distilled": 0.15,
                "wan21-vace-14b": 0.3}
# Wan's first plan (model offload) runs out of memory in the fake, like it might on 40 GB.
FAKE_OOM = {"wan21-vace-14b": ("model",)}
FAKE_SCALE = 0.25  # 832x480 -> 208x120


class FakeVideoGenerator:
    def __init__(self, model_key: str, memory_plan: str, *, oom_plans=(), extra_seconds: float = 0.0,
                 scale: float = FAKE_SCALE):
        self.spec = VIDEO_MODELS[model_key]
        self.name, self.fps, self.memory_plan = model_key, self.spec.fps, memory_plan
        self.oom_plans, self.extra_seconds, self.scale = tuple(oom_plans), extra_seconds, scale
        self.calls = 0

    def camera_control(self, move: str) -> dict:
        return {"mode": "prompt", "lora_repo": None, "lora_weight": None}

    def generate(self, image, prompt: str, move: str, seed: int, num_frames: int | None = None):
        self.calls += 1
        if self.memory_plan in self.oom_plans:
            raise RuntimeError("CUDA out of memory (fake, smoke run)")
        n = int(num_frames or self.spec.num_frames)
        w, h = output_size(self.spec)
        size = (int(w * self.scale) // 2 * 2, int(h * self.scale) // 2 * 2)
        frames = ken_burns_frames(image, move, fps=self.fps, seconds=n / self.fps, size=size)
        rng = np.random.default_rng(seed)
        noisy = frames.astype(np.float32) + rng.normal(0, 2.0, frames.shape)
        time.sleep(self.extra_seconds)
        return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)

    def unload(self) -> None:
        pass


def fake_loader(oom=None, seconds=None, scale: float = FAKE_SCALE):
    """load(model_key, memory_plan) -> FakeVideoGenerator, the probe's and the bake-off's loader."""
    oom = FAKE_OOM if oom is None else oom
    seconds = FAKE_SECONDS if seconds is None else seconds

    def load(model_key: str, memory_plan: str):
        return FakeVideoGenerator(model_key, memory_plan, oom_plans=oom.get(model_key, ()),
                                  extra_seconds=seconds.get(model_key, 0.0), scale=scale)

    return load


def fake_person_boxes(rgb: np.ndarray) -> np.ndarray:
    """One box over the middle half of the frame, standing in for YOLOX."""
    h, w = rgb.shape[:2]
    return np.array([[w * 0.25, h * 0.25, w * 0.75, h * 0.75]], dtype=np.float32)


def fake_embed(crops) -> np.ndarray:
    """Color histograms (8 bins per channel) standing in for CLIP image embeddings."""
    rows = []
    for c in crops:
        c = np.asarray(c)
        rows.append(np.concatenate([np.histogram(c[..., k], bins=8, range=(0, 256))[0]
                                    for k in range(3)]).astype(np.float64) + 1e-3)
    return np.stack(rows)
