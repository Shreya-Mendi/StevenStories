"""
The film as the research page shows it: made again from its cut list, then a smaller copy for the web, a poster, and one result file
with the facts the page states about it.

    python -m scripts.film.release

Writes data/processed/film/<slug>/<film>.mp4 (full size, not in git), site/film/<film>.mp4 and its poster, and
data/outputs/film_<slug>_release.json. The web copy is the same picture and sound at about 1 Mbit/s, so it plays without waiting.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

from scripts.film import edit, final_cut
from src.almighty import runlog

ROOT = final_cut.ROOT
CODE = ["scripts/film/release.py", "scripts/film/final_cut.py", "scripts/film/edit.py", "scripts/film/room_sound.py", "scripts/film/title.py"]
WEB_CRF = 25            # SSIM against the full-size film 0.99, and 22 is 1.4 times the size for no visible gain
POSTER_AT_S = 7.9       # the title over the window


def file_name(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def _ffmpeg(*args) -> str:
    return subprocess.run([edit.FFMPEG, "-hide_banner", "-nostats", *map(str, args)], check=True, capture_output=True, text=True).stderr


def web_copy(film: Path, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    _ffmpeg("-y", "-i", film, "-map_metadata", "-1", "-c:v", "libx264", "-preset", "slow", "-crf", WEB_CRF, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", out)
    return out


def poster(film: Path, out: Path, at_s: float = POSTER_AT_S) -> Path:
    _ffmpeg("-y", "-ss", at_s, "-i", film, "-frames:v", "1", "-q:v", "4", out)
    return out


def loudness(film: Path) -> dict:
    said = _ffmpeg("-i", film, "-af", "ebur128=peak=true", "-f", "null", "-").rsplit("Summary:", 1)[1]
    return {"lufs": float(re.search(r"I:\s+(-?[\d.]+) LUFS", said)[1]), "peak_dbfs": float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", said)[1])}


def picture_facts(cut: dict, stories: Path = ROOT / "stories") -> dict:
    """What the film's pictures went through after the image model, from the notes kept with each chosen picture."""
    chosen = {part: json.loads((stories / cut[part] / "chosen" / "chosen.json").read_text())["shots"] for part in ("story", "pickups")}
    rows = {r["id"]: chosen[r.get("from", "story")][r["id"]] for r in cut["shots"]}
    return {"changed_by_hand_or_code": {k: r["edits"] for k, r in rows.items() if r.get("edits")},
            "clip_changed_by_code": {k: r["clip"] for k, r in rows.items() if r.get("clip")},
            "clip_made_by_code": sorted(k for k, r in rows.items() if r.get("clip_by"))}


def main() -> Path:
    t0, cut = time.time(), json.loads(final_cut.CUT_LIST.read_text())
    slug = cut["story"]
    name = file_name(json.loads((ROOT / "stories" / slug / "story.json").read_text())["title"])
    film = ROOT / "data" / "processed" / "film" / slug / f"{name}.mp4"
    film.parent.mkdir(parents=True, exist_ok=True)
    report = final_cut.make(cut, film, film.with_name(f"{name}_work"))
    web = web_copy(film, ROOT / "site" / "film" / f"{name}.mp4")
    picture = poster(film, web.with_suffix(".jpg"))
    sources = [s["source"] for s in report["shots"]]
    return runlog.save_results(
        f"film_{slug}_release", stage="film", model="HunyuanVideo-1.5 I2V 480p step-distilled", split=slug,
        n={"shots": len(report["shots"]), "clips": sources.count("clip"), "spoken_lines": len(report["lines"]),
           "sound_model_effects_made": len(list((ROOT / "stories" / slug / "effects").glob("*.wav"))),
           "sound_model_effects_used": sum(e["used"] for e in report["levels"]["effects"])},
        metrics={"seconds": round(report["total_s"], 2), **loudness(web), "web_mb": round(web.stat().st_size / 1e6, 1)},
        config={"voices": cut.get("voices", True), "web_crf": WEB_CRF, "cut_list": f"stories/{slug}/final_cut.json", "music": cut["music"],
                "sounds_made_in_code": ["rain", "room air", "scissors", "ringing phone"]},
        code_files=CODE, seconds=time.time() - t0,
        extra={"files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (web, picture)},
               "pictures": picture_facts(cut)})


if __name__ == "__main__":
    print(main())
