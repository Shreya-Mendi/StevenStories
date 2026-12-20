"""
The framing check: did a generated still hit the planned shot size?

The shotcheck stage's ResNet-50 (transfer learning, ImageNet -> trailer frames, full fine-tune; the anime
one continues from it on our anime frames) reads each still's shot size. Same network the shotcheck
code builds (scripts/shotcheck/train_deep_learning.load_checkpoint): ResNet-50 with a new 5-class head,
224 x 384 input, no crop. One checkpoint per render mode:

  live_action  models/shotcheck_resnet50_full.pt                   (5 classes, live-action trailers)
  anime        models/shotcheck_anime_resnet50_full_la_lr9e-05.pt  (5 classes, selected on anime val)

The softmax goes to plain_words.framing_words, so the writer reads "matches the planned close-up" or
"looks wider than planned", never a probability. Grades are cached next to the story
(stories/<slug>/framing.json, probabilities kept there for traceability) and redone when a still changes.
Runs on CPU so it never competes with a GPU job; a ResNet-50 on a handful of stills takes seconds.

If the checkpoint or torch is missing, the check says it is not available and the shot list still works.
"""

from __future__ import annotations

import hashlib
import json
import threading
from functools import lru_cache
from pathlib import Path

from scripts.producer import plain_words

CHECKPOINTS = {
    "live_action": "models/shotcheck_resnet50_full.pt",
    "anime": "models/shotcheck_anime_resnet50_full_la_lr9e-05.pt",
}
# Where each checkpoint's held-out scores live (read for one trust sentence; skipped when absent).
TRACK_RECORDS = {
    "live_action": "shotcheck_resnet50_full_test.json",
    "anime": "shotcheck_anime_test_summary.json",
}


@lru_cache(maxsize=8)
def _sha256(path: str, stamp: tuple) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    st = path.stat()
    return _sha256(str(path), (st.st_size, st.st_mtime_ns))


def load_grader(path: str | Path):
    """(network, config, classes) from a shotcheck checkpoint, on CPU, in eval mode.

    The head is rebuilt by the shotcheck code itself, so its size comes from the checkpoint's classes;
    a checkpoint trained on other classes is refused there (read_checkpoint)."""
    import torch
    from scripts.shotcheck.train_deep_learning import load_checkpoint, read_checkpoint
    classes = list(read_checkpoint(path)["classes"])
    net, cfg = load_checkpoint(path, device=torch.device("cpu"))
    return net, cfg, classes


class FramingCheck:
    def __init__(self, home: Path, stories: Path):
        self.home, self.stories = Path(home), Path(stories)
        self._nets: dict[str, tuple] = {}
        self._lock = threading.Lock()

    def checkpoint(self, mode: str) -> Path | None:
        rel = CHECKPOINTS.get(mode)
        p = self.home / rel if rel else None
        return p if p is not None and p.is_file() else None

    def track_record(self, mode: str) -> str | None:
        """How often this exact checkpoint agreed with people on held-out frames, from its results JSON.
        None when the JSON is missing or describes a different checkpoint."""
        p = self.home / "data" / "outputs" / TRACK_RECORDS.get(mode, "")
        ckpt = self.checkpoint(mode)
        if not p.is_file() or ckpt is None:
            return None
        try:
            r = json.loads(p.read_text())
            if mode == "anime":
                selected = r["metrics"]["selected"]
                if f"shotcheck_{selected}.pt" != ckpt.name:
                    return None
                row = r["metrics"]["rows"][selected]
                return plain_words.grader_track_record(row["accuracy_5"], row.get("accuracy_3"), r["n"]["frames"],
                                                       "anime frames")
            if r.get("checkpoint_sha256") != file_sha256(ckpt):
                return None
            m = r["metrics"]
            return plain_words.grader_track_record(m["scale5"]["accuracy"], m.get("scale3", {}).get("accuracy"),
                                                   r["n"]["frames"], "trailer frames")
        except (KeyError, TypeError, json.JSONDecodeError):
            return None

    def _net(self, mode: str):
        if mode not in self._nets:
            path = self.checkpoint(mode)
            if path is None:
                raise FileNotFoundError(f"no framing checkpoint for {mode}")
            self._nets[mode] = load_grader(path)
        return self._nets[mode]

    def read(self, mode: str, images: list[Path]) -> list[dict[str, float]]:
        """Softmax over the 5 shot sizes for each image."""
        import torch
        from PIL import Image
        from scripts.shotcheck.train_deep_learning import build_transforms
        with self._lock:
            net, cfg, classes = self._net(mode)
            tf = build_transforms(cfg["image_size"], False)
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in images])
            with torch.no_grad():
                probs = torch.softmax(net(x), dim=1).numpy()
        return [{c: float(v) for c, v in zip(classes, row)} for row in probs]

    # --- per story cache --------------------------------------------------------------------------

    def _cache_path(self, slug: str) -> Path:
        return self.stories / slug / "framing.json"

    def cached(self, slug: str) -> dict:
        p = self._cache_path(slug)
        try:
            return json.loads(p.read_text()) if p.is_file() else {}
        except json.JSONDecodeError:
            return {}

    @staticmethod
    def _stamp(path: Path) -> str:
        st = path.stat()
        return f"{path.name}:{st.st_size}:{st.st_mtime_ns}"

    def grade_story(self, slug: str, mode: str, stills: dict[str, Path]) -> dict:
        """Grade every still that has no up-to-date grade; returns the whole cache."""
        cache = self.cached(slug)
        todo = {sid: p for sid, p in stills.items() if cache.get(sid, {}).get("still") != self._stamp(p)}
        if todo:
            probs = self.read(mode, list(todo.values()))
            name = Path(CHECKPOINTS[mode]).name
            for (sid, p), pr in zip(todo.items(), probs):
                cache[sid] = {"still": self._stamp(p), "checkpoint": name,
                              "probs": {k: round(v, 4) for k, v in pr.items()}}
            self._cache_path(slug).write_text(json.dumps(cache, indent=1))
        return cache

    def words(self, cache: dict, shot: dict, still: Path | None) -> dict | None:
        """The framing check for one shot from the story's cache, or None when it has not been graded."""
        if still is None:
            return None
        g = cache.get(shot["id"])
        if not g or g.get("still") != self._stamp(still):
            return None
        return plain_words.framing_words(shot["scale"], g["probs"])
