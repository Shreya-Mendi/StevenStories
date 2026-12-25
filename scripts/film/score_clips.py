"""
Our two graders on the film's finished clips: does each clip make the camera move its shot asked for, and does it hold the
planned shot size?

    python -m scripts.film.score_clips            # writes data/outputs/film_<slug>_clips.json

Camera: the optical-flow camera grader (scripts/animate/camera_grader.py), the thresholds from its own check on synthetic clips.
Shot size: the anime shotcheck ResNet-50, at three classes (close, medium, wide), on the first, middle and last frame. The middle
frame is the score; the other two show whether the shot drifts. Nothing here was used to choose a clip: every shot was
made once. The planned sizes and moves are the story's.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.film import final_cut
from src.almighty import runlog

CODE = ["scripts/film/score_clips.py", "scripts/animate/camera_grader.py", "scripts/stills/graders.py"]


def clips_in(cut: dict, stories: Path = final_cut.ROOT / "stories") -> list[dict]:
    """The cut list's shots that have a clip, with the shot's plan."""
    rows = []
    for r in cut["shots"]:
        slug = cut[r.get("from", "story")]
        path = stories / slug / "clips" / f"{r.get('take', r['id'])}.mp4"
        if path.exists():
            shot = next(s for s in json.loads((stories / slug / "story.json").read_text())["shots"] if s["id"] == r["id"])
            rows.append({"shot_id": r["id"], "path": str(path), "scale": shot["scale"], "move": shot["camera_move"]})
    return rows


def camera(row: dict, still_dir: str) -> dict:
    """The move the clip shows, and three of its frames written out for the shot-size grader."""
    from PIL import Image

    from scripts.animate.camera_grader import grade_clip, load_thresholds, temporal_consistency
    from scripts.animate.camera_moves import GRADED_CLASS
    from scripts.animate.evaluate_bakeoff import read_clip

    frames, _ = read_clip(Path(row["path"]))
    g = grade_clip(frames, load_thresholds()[0])
    stills = []
    for name, i in (("first", 0), ("middle", len(frames) // 2), ("last", len(frames) - 1)):
        stills.append(str(Path(still_dir) / f"{row['shot_id']}_{name}.png"))
        Image.fromarray(frames[i]).save(stills[-1])
    return {"shot_id": row["shot_id"], "scale": row["scale"], "move": row["move"], "frames": len(frames),
            "move_asked": GRADED_CLASS[row["move"]], "move_seen": g["predicted"],
            "move_ok": g["predicted"] == GRADED_CLASS[row["move"]],
            **{k: round(float(g[k]), 4) for k in ("tx", "ty", "zoom")},
            "ssim": round(temporal_consistency(frames), 4), "stills": stills}


def add_sizes(rows: list[dict], grade) -> list[dict]:
    from scripts.stills.graders import planned_label

    for r in rows:
        first, middle, last = grade(r.pop("stills"))
        want = planned_label(r["scale"], "anime")
        r.update(size_planned=want, size_seen=middle["pred"], size_confidence=middle["confidence"],
                 size_ok=middle["pred"] == want, size_first=first["pred"], size_last=last["pred"])
    return rows


def summary(rows: list[dict]) -> dict:
    n = len(rows)
    moving = [r for r in rows if r["move_asked"] != "static"]
    still = [r for r in rows if r["move_asked"] == "static"]
    return {"clips": n, "camera_ok": sum(r["move_ok"] for r in rows), "size_ok": sum(r["size_ok"] for r in rows),
            "both_ok": sum(r["move_ok"] and r["size_ok"] for r in rows),
            "moves_asked": len(moving), "moves_ok": sum(r["move_ok"] for r in moving),
            "static_asked": len(still), "static_ok": sum(r["move_ok"] for r in still),
            "size_steady": sum(r["size_first"] == r["size_seen"] == r["size_last"] for r in rows)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Score the film's clips with our own graders")
    ap.add_argument("--cut", type=Path, default=final_cut.CUT_LIST)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    from scripts.stills.graders import ShotSizeGrader

    t0, cut = time.time(), json.loads(a.cut.read_text())
    todo = clips_in(cut)
    with tempfile.TemporaryDirectory() as tmp:
        with ProcessPoolExecutor(a.workers) as pool:
            rows = list(pool.map(camera, todo, [tmp] * len(todo)))
        grader = ShotSizeGrader("anime")
        rows = add_sizes(rows, grader)
    out = runlog.save_results(
        f"film_{cut['story']}_clips", stage="film", model="HunyuanVideo-1.5 I2V 480p step-distilled", split=cut["story"],
        n={"shots_in_film": len(cut["shots"]), "clips": len(rows)}, metrics=summary(rows), code_files=CODE,
        config={"shot_size_checkpoint": grader.checkpoint, "shot_size_sha256": grader.sha256, "shot_size_frame": "middle",
                "camera": "Farneback flow, thresholds from animate_grader_check.json"},
        seconds=time.time() - t0, extra={"clips": rows})
    print(out, json.dumps(summary(rows)))
    for r in rows:
        print(f"{r['shot_id']:8} move {r['move_asked']:6} -> {r['move_seen']:6} {'ok ' if r['move_ok'] else 'NO '} zoom {r['zoom']:+.3f} "
              f"tx {r['tx']:+.3f} ty {r['ty']:+.3f}  size {r['size_planned']:6} -> {r['size_first']}/{r['size_seen']}/{r['size_last']} "
              f"({r['size_confidence']:.2f}) {'ok' if r['size_ok'] else 'NO'}")


if __name__ == "__main__":
    main()
