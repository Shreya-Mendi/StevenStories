"""
The animatic: a story cut together before any stills exist, so its timing, voices and music can be
watched and fixed first.

Each shot's placeholder picture is the structure of the reference frame the retrieval index picked for
it (stories/<slug>/references.json, written by scripts/reference/find_reference.py): that frame's depth
map, data/processed/reference/depth/<ref_id>.png. A depth map is derived structure (near is bright),
never the trailer's own pixels, which are unlicensed. A shot with no reference, or no depth map on disk,
gets a paper card with its size and composition instead. Each placeholder moves with the shot's
camera_move (Ken Burns), and the slate burns in the shot id and the beat.

    python -m scripts.film.animatic --story stories/round-one --dissolve S01_05,S01_06
        [--out data/outputs/media/<slug>_animatic.mp4] [--depth-dir ...] [--offline]

Writes the MP4 and data/outputs/film_<slug>_animatic.json (layout, spoken seconds per line, overruns,
levels).
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from scripts.film import edit
from src.almighty.runlog import ROOT, save_results

DEPTH_DIR = ROOT / "data" / "processed" / "reference" / "depth"
MEDIA = ROOT / "data" / "outputs" / "media"


def ref_ids_from(data) -> dict[str, str]:
    """references.json -> {shot_id: ref_id}. Reads find_reference.py's shape
    ({shot_id: {"ref_id", "top5", "fallback"}}) and the simpler shapes a hand-made file might use."""
    out = {}
    if isinstance(data, dict) and "shots" in data and isinstance(data["shots"], list):
        data = data["shots"]
    if isinstance(data, list):
        for r in data:
            sid = r.get("shot_id") or r.get("id")
            ref = r.get("ref_id") or (r.get("refs") or [{}])[0].get("ref_id")
            if sid and ref:
                out[sid] = ref
        return out
    for sid, v in (data or {}).items():
        if isinstance(v, str):
            out[sid] = v
        elif isinstance(v, dict) and v.get("ref_id"):
            out[sid] = v["ref_id"]
        elif isinstance(v, list) and v:
            first = v[0]
            ref = first if isinstance(first, str) else first.get("ref_id")
            if ref:
                out[sid] = ref
    return out


def placeholders(story: dict, refs: dict[str, str], depth_dir: Path, size: tuple[int, int]) -> tuple[dict, dict]:
    """{shot_id: picture} and {shot_id: what it is}."""
    pictures, kinds = {}, {}
    for s in story["shots"]:
        ref = refs.get(s["id"])
        path = depth_dir / f"{ref}.png" if ref else None
        if path is not None and path.exists():
            pictures[s["id"]], kinds[s["id"]] = path, {"placeholder": "depth", "ref_id": ref}
        else:
            pictures[s["id"]] = edit.shot_card(s, size)
            kinds[s["id"]] = {"placeholder": "card", "ref_id": ref, "reason": "no reference" if not ref else
                              "no depth map on disk"}
    return pictures, kinds


def summary_metrics(report: dict) -> dict:
    lines = report["lines"]
    words = sum(len(l["text"].split()) for l in lines)
    spoken = sum(l["spoken_s"] for l in lines)
    engines = {}
    for l in lines:
        engines[l["engine"]] = engines.get(l["engine"], 0) + 1
    return {
        "film_s": report["total_s"], "scene_s": report["scene_s"],
        "lines": len(lines), "spoken_s_total": round(spoken, 3),
        "words_per_spoken_s": round(words / spoken, 3) if spoken else None,
        "lines_over_shot": len(report["overruns"]),
        "max_overrun_s": max((o["overrun_s"] for o in report["overruns"]), default=0.0),
        "engines": engines,
        "duck_achieved_db": report["levels"].get("duck_achieved_db"),
        "mix_peak_dbfs_before_trim": report["levels"]["mix_peak_dbfs_before_trim"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cut a story's animatic from reference structure placeholders.")
    ap.add_argument("--story", type=Path, required=True, help="story folder with story.json (and references.json)")
    ap.add_argument("--references", type=Path, help="default: <story>/references.json")
    ap.add_argument("--depth-dir", type=Path, default=DEPTH_DIR)
    ap.add_argument("--out", type=Path, help="default: data/outputs/media/<slug>_animatic.mp4")
    ap.add_argument("--work-dir", type=Path, help="voice, reel and mix cache; default data/outputs/media/<slug>_work")
    ap.add_argument("--dissolve", default="", help="comma-separated shot ids that dissolve in (time passes)")
    ap.add_argument("--mood", default="upbeat")
    ap.add_argument("--offline", action="store_true", help="macOS say instead of edge-tts")
    a = ap.parse_args(argv)

    t0 = time.time()
    slug = a.story.name
    story = json.loads((a.story / "story.json").read_text())
    ref_path = a.references or a.story / "references.json"
    refs = ref_ids_from(json.loads(ref_path.read_text())) if ref_path.exists() else {}
    cfg = edit.FilmConfig(slate=True, offline=a.offline, mood=a.mood, open_sub="Animatic",
                          close_credit="Animatic. Placeholder pictures are depth maps of reference frames. "
                                       "Voices by Microsoft Edge TTS, music made in code.")
    pictures, kinds = placeholders(story, refs, a.depth_dir, cfg.size)
    transitions = {sid.strip(): "dissolve" for sid in a.dissolve.split(",") if sid.strip()}
    out = a.out or MEDIA / f"{slug}_animatic.mp4"
    work = a.work_dir or MEDIA / f"{slug}_work"
    report = edit.make_film(story, pictures, out, work, cfg, transitions=transitions)
    for row in report["shots"]:
        row.update(kinds[row["shot_id"]])

    film_dir = Path(edit.__file__).parent
    code = sorted(film_dir.glob("*.py")) + [film_dir / "reel.html", ROOT / "scripts/animate/ken_burns.py"]
    path = save_results(
        f"film_{slug}_animatic", stage="film", model="animatic: depth placeholders + Ken Burns, edge-tts, numpy score",
        split=slug, n={"shots": len(story["shots"]), "lines": len(report["lines"]),
                       "depth_placeholders": sum(k["placeholder"] == "depth" for k in kinds.values()),
                       "card_placeholders": sum(k["placeholder"] == "card" for k in kinds.values())},
        metrics=summary_metrics(report), code_files=code, seconds=time.time() - t0,
        config={**report["config"], "story": str(a.story / "story.json"),
                "references": str(ref_path) if ref_path.exists() else None,
                "references_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest() if ref_path.exists() else None,
                "depth_dir": str(a.depth_dir), "transitions": transitions},
        extra={k: v for k, v in report.items() if k not in ("config", "seconds")})
    print(out)
    print(path)
    print(json.dumps(summary_metrics(report), indent=1))
    for o in report["overruns"]:
        print(f"overrun {o['shot_id']} {o['speaker']}: {o['overrun_s']} s past the shot ({o['text']})")


if __name__ == "__main__":
    main()
