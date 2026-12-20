"""
Finds what Colab already made for a story, so the app plays cached results instead of generating.

Where it looks (first match wins; the stills and animate stages write to one of these):
  still  stories/<slug>/stills/<shot_id>.{png,jpg,jpeg,webp}
         data/outputs/media/<slug>/stills/<shot_id>.{png,jpg,jpeg,webp}
  clip   stories/<slug>/clips/<shot_id>.{mp4,webm}
         data/outputs/media/<slug>/clips/<shot_id>.{mp4,webm}
  film   data/outputs/media/<slug>*.mp4 (a finished film first, then scenes, then the animatic)

Nothing here generates anything. A missing still means the shot list shows a text card; a missing clip
means the rough cut moves the still with a Ken Burns pan or zoom in the browser.
"""

from __future__ import annotations

import re
from pathlib import Path

STILL_EXT = (".png", ".jpg", ".jpeg", ".webp")
CLIP_EXT = (".mp4", ".webm")
SHOT_ID = re.compile(r"^S\d{2}_\d{2}$")
FILM_ORDER = (("film", "Finished film"), ("scene", "Scene"), ("animatic", "Animatic"))


class Screening:
    def __init__(self, home: Path, stories: Path):
        self.home, self.stories = Path(home), Path(stories)

    def _dirs(self, slug: str, kind: str) -> list[Path]:
        return [self.stories / slug / kind, self.home / "data" / "outputs" / "media" / slug / kind]

    def _find(self, slug: str, kind: str, shot_id: str, exts) -> Path | None:
        if not SHOT_ID.match(shot_id):
            return None
        for d in self._dirs(slug, kind):
            for ext in exts:
                p = d / f"{shot_id}{ext}"
                if p.is_file():
                    return p
        return None

    def still(self, slug: str, shot_id: str) -> Path | None:
        return self._find(slug, "stills", shot_id, STILL_EXT)

    def clip(self, slug: str, shot_id: str) -> Path | None:
        return self._find(slug, "clips", shot_id, CLIP_EXT)

    def films(self, slug: str) -> list[dict]:
        """Rendered videos for the story, best first: [{name, label, path}]."""
        media = self.home / "data" / "outputs" / "media"
        if not media.is_dir():
            return []
        found = [p for p in media.glob(f"{slug}*.mp4") if p.is_file() and _belongs(p.stem, slug)]

        def rank(p: Path):
            for i, (key, _) in enumerate(FILM_ORDER):
                if key in p.stem[len(slug):]:
                    return (i, -p.stat().st_mtime)
            return (len(FILM_ORDER), -p.stat().st_mtime)

        out = []
        for p in sorted(found, key=rank):
            label = next((lbl for key, lbl in FILM_ORDER if key in p.stem[len(slug):]), "Video")
            out.append({"name": p.name, "label": label, "path": p})
        return out

    def film(self, slug: str, name: str) -> Path | None:
        return next((f["path"] for f in self.films(slug) if f["name"] == name), None)


def _belongs(stem: str, slug: str) -> bool:
    """round-one_animatic belongs to round-one; round-one-b_film does not."""
    rest = stem[len(slug):]
    return rest == "" or rest[0] in "_."
