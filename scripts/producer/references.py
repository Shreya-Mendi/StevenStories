"""
The reference for each planned shot, shown as structure only.

scripts/reference/find_reference.py picks one real trailer frame per shot (same shot size, same people
count, closest CLIP match to the beat) and writes stories/<slug>/references.json. Trailer frames are
unlicensed, so the app never shows their pixels. It shows what the stills stage actually conditions on:
  depth  data/processed/reference/depth/<ref_id>.png  (Depth-Anything-V2, near is bright)
  pose   drawn here from data/processed/reference/poses.jsonl with the reference stage's own drawing
         code (OpenPose layout), on black
"""

from __future__ import annotations

import io
import json
import re
from functools import lru_cache
from pathlib import Path

REF_ID = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
POSE_SIZE = (768, 432)   # used only when the depth map is missing; the depth maps are 768 px wide


class ReferenceBoard:
    def __init__(self, home: Path, stories: Path):
        self.home, self.stories = Path(home), Path(stories)
        self.root = self.home / "data" / "processed" / "reference"
        self._offsets: tuple[tuple, dict] | None = None

    # --- per story ------------------------------------------------------------------------------

    def for_story(self, slug: str) -> dict[str, dict]:
        """shot_id -> {ref_id, fallback, candidates, top5}; empty when find_reference has not run."""
        path = self.stories / slug / "references.json"
        if not path.is_file():
            return {}
        try:
            refs = json.loads(path.read_text())
        except json.JSONDecodeError:
            return {}
        queries = self.home / "data" / "outputs" / f"reference_{slug}_queries.json"
        pools = {}
        if queries.is_file():
            try:
                pools = {r["shot_id"]: r.get("candidates") for r in json.loads(queries.read_text()).get("shots", [])}
            except (json.JSONDecodeError, KeyError, TypeError):
                pools = {}
        return {sid: {"ref_id": r["ref_id"], "fallback": r.get("fallback"), "top5": r.get("top5", []),
                      "candidates": pools.get(sid)} for sid, r in refs.items() if REF_ID.match(str(r.get("ref_id", "")))}

    # --- images ---------------------------------------------------------------------------------

    def depth_path(self, ref_id: str) -> Path | None:
        if not REF_ID.match(ref_id):
            return None
        p = self.root / "depth" / f"{ref_id}.png"
        return p if p.is_file() else None

    def has_pose(self, ref_id: str) -> bool:
        return REF_ID.match(ref_id) is not None and ref_id in self._pose_offsets()

    def pose_png(self, ref_id: str) -> bytes | None:
        """The pose image for one reference as PNG bytes, or None when there is no pose record."""
        if not self.has_pose(ref_id):
            return None
        people = self._people(ref_id)
        depth = self.depth_path(ref_id)
        if depth is not None:
            from PIL import Image
            with Image.open(depth) as im:
                w, h = im.size
        else:
            w, h = POSE_SIZE
        return _pose_png(json.dumps(people), w, h)

    def _pose_offsets(self) -> dict[str, int]:
        path = self.root / "poses.jsonl"
        if not path.is_file():
            return {}
        st = path.stat()
        key = (st.st_mtime_ns, st.st_size)
        if self._offsets is None or self._offsets[0] != key:
            offsets, pos = {}, 0
            with open(path, "rb") as f:
                for line in f:
                    m = re.match(rb'\{"ref_id": "([^"]+)"', line)
                    if m:
                        offsets[m.group(1).decode()] = pos
                    pos += len(line)
            self._offsets = (key, offsets)
        return self._offsets[1]

    def _people(self, ref_id: str) -> list[dict]:
        with open(self.root / "poses.jsonl", "rb") as f:
            f.seek(self._pose_offsets()[ref_id])
            return json.loads(f.readline())["people"]


@lru_cache(maxsize=256)
def _pose_png(people_json: str, w: int, h: int) -> bytes:
    from scripts.reference.contact_sheet import pose_image
    buf = io.BytesIO()
    pose_image(json.loads(people_json), w, h).save(buf, format="PNG")
    return buf.getvalue()
