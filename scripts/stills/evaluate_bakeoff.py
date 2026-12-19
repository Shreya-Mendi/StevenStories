"""
Score the image bake-off per model x style x prompt tier, on the frozen 50-shot eval set.

Two steps, because only the first needs a GPU:
  1. grade (Colab): for one model's image folder, CLIP image embeddings, CLIPScores and shot-scale
     predictions, saved next to the images as grades.json and clip_image_embeddings.npz.
     Resumable: images already in grades.json are not graded again.
  2. summarize (anywhere): read every model folder under the bake-off root and compute, per
     model x style x tier: shot-scale accuracy (5-class and coarse), CLIPScore, character
     consistency, and median seconds per image (the first render after loading is warm-up and is
     left out). The table goes to data/outputs/ through save_results.

A row with fewer images than the eval set is marked incomplete: every model must be scored on the
same 50 shots before any comparison is read off the table.

CLI:
    python -m scripts.stills.evaluate_bakeoff --root <bake-off dir> --grade z_image_turbo
    python -m scripts.stills.evaluate_bakeoff --root <bake-off dir>          # summarize only
"""

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.stills.bakeoff import BASE_SEED, DEFAULT_OUT, TIMINGS
from scripts.stills.graders import (
    CLIP_MODEL_ID, CONSISTENCY_SCALES, character_consistency, clip_scores, grade_scale, scale_accuracy,
    unrelated_pair_similarity,
)
from scripts.stills.models import MODELS, get_model
from scripts.stills.prompts import build_prompt
from scripts.stills.shot_list import load_story, recurring_cast, shots_by_id
from src.almighty.runlog import save_results

GRADES = "grades.json"
EMBEDDINGS = "clip_image_embeddings.npz"
CODE_FILES = [
    "scripts/stills/shot_list.py", "scripts/stills/prompts.py", "scripts/stills/models.py",
    "scripts/stills/bakeoff.py", "scripts/stills/graders.py", "scripts/stills/evaluate_bakeoff.py",
    "data/examples/eval_shots.json",
]


def _read(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def parse_relpath(relpath: str) -> tuple[str, str, str]:
    """'anime/naive/S01_01.png' -> ('anime', 'naive', 'S01_01')."""
    style, tier, name = relpath.split("/")
    return style, tier, name.removesuffix(".png")


def load_embeddings(model_dir: Path) -> dict[str, np.ndarray]:
    path = Path(model_dir) / EMBEDDINGS
    if not path.exists():
        return {}
    data = np.load(path)
    return {str(k): data["emb"][i] for i, k in enumerate(data["keys"])}


def grade_model_dir(model_dir, story: dict | None = None, *, grader: str | None = "vlm_reference",
                    embedder=None, scale_fn=grade_scale, log=print) -> dict:
    """Grade the images in one model folder that are not graded yet. Returns grades.json content.

    CLIP and shot scale are tracked separately, so CLIP can run before the scale grader exists
    (grader=None) and scale can be added later without re-embedding anything.
    """
    model_dir = Path(model_dir)
    story = story or load_story()
    shots = shots_by_id(story)
    model = get_model(model_dir.name)
    timings = _read(model_dir / TIMINGS).get("images", {})
    grades = _read(model_dir / GRADES) or {"model": model.key, "images": {}}
    done = grades["images"]
    relpaths = sorted(p.relative_to(model_dir).as_posix() for p in model_dir.glob("*/*/*.png"))
    need_clip = [rp for rp in relpaths if "clip_beat" not in done.get(rp, {})]
    need_scale = [] if grader is None else [rp for rp in relpaths
                                            if done.get(rp, {}).get("scale_grader") != grader]
    log(f"[{model.key}] {len(relpaths)} images, {len(need_clip)} need CLIP, {len(need_scale)} need "
        f"shot scale ({grader})")

    if need_clip:
        if embedder is None:
            from scripts.stills.graders import ClipEmbedder
            embedder = ClipEmbedder()
        beats, prompts = [], []
        for rp in need_clip:
            style, tier, sid = parse_relpath(rp)
            beats.append(shots[sid]["beat"])
            prompts.append(timings.get(rp, {}).get("prompt") or build_prompt(
                shots[sid], style, tier, model.prompt_format, model.uses_negative_prompt, story)["prompt"])
        img = embedder.images([str(model_dir / rp) for rp in need_clip])
        clip_beat = clip_scores(img, embedder.texts(beats))
        clip_prompt = clip_scores(img, embedder.texts(prompts))
        for k, rp in enumerate(need_clip):
            done.setdefault(rp, {}).update({"clip_beat": round(float(clip_beat[k]), 3),
                                            "clip_prompt": round(float(clip_prompt[k]), 3)})
        grades["clip_model"] = getattr(embedder, "model_id", CLIP_MODEL_ID)
        emb = load_embeddings(model_dir)
        emb.update({rp: img[k] for k, rp in enumerate(need_clip)})
        keys = sorted(emb)
        np.savez(model_dir / EMBEDDINGS, keys=np.array(keys), emb=np.stack([emb[k] for k in keys]))

    if need_scale:
        preds = scale_fn([str(model_dir / rp) for rp in need_scale], grader=grader)
        for rp, pred in zip(need_scale, preds):
            done.setdefault(rp, {}).update({"scale_pred": pred, "scale_grader": grader})

    if need_clip or need_scale:
        (model_dir / GRADES).write_text(json.dumps(grades, indent=2))
    return grades


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def summarize(root, story: dict | None = None, model_keys=None) -> list[dict]:
    """One row per model x style x tier found under root."""
    root = Path(root)
    story = story or load_story()
    shots = shots_by_id(story)
    cast = recurring_cast(story)
    n_eval = len(story["shots"])
    rows = []
    for model_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name in MODELS):
        if model_keys and model_dir.name not in model_keys:
            continue
        grades = _read(model_dir / GRADES).get("images", {})
        timings = _read(model_dir / TIMINGS).get("images", {})
        emb = load_embeddings(model_dir)
        groups = defaultdict(list)
        for rp in sorted(set(grades) | set(timings)):
            style, tier, sid = parse_relpath(rp)
            groups[(style, tier)].append((rp, sid))
        for (style, tier), items in sorted(groups.items()):
            scaled = [(rp, sid) for rp, sid in items if grades.get(rp, {}).get("scale_grader")]
            clipped = [(rp, sid) for rp, sid in items if "clip_beat" in grades.get(rp, {})]
            acc = scale_accuracy([grades[rp]["scale_pred"] for rp, _ in scaled],
                                 [shots[sid]["scale"] for _, sid in scaled])
            by_shot = {sid: emb[rp] for rp, sid in items if rp in emb}
            cons = character_consistency(by_shot, story["shots"], cast)
            secs = [timings[rp]["seconds"] for rp, _ in items
                    if rp in timings and not timings[rp].get("warmup")]
            rows.append({
                "model": model_dir.name, "style": style, "tier": tier, "n_images": len(items),
                "n_scale_graded": len(scaled), "n_clip_graded": len(clipped),
                "complete": len(scaled) == len(clipped) == n_eval,
                "scale_grader": ",".join(sorted({grades[rp]["scale_grader"] for rp, _ in scaled})) or None,
                "scale_acc_5class": acc["acc_5class"], "scale_acc_coarse": acc["acc_coarse"],
                "scale_unparsed": acc["unparsed"],
                "clip_score_beat": _mean(grades[rp]["clip_beat"] for rp, _ in clipped),
                "clip_score_prompt": _mean(grades[rp]["clip_prompt"] for rp, _ in clipped),
                "consistency": _mean(c["score"] for c in cons.values()),
                "consistency_by_character": {k: v["score"] for k, v in cons.items()},
                "consistency_floor_unrelated": unrelated_pair_similarity(by_shot, story["shots"]),
                "sec_per_image_median": statistics.median(secs) if secs else None,
                "n_timed": len(secs),
            })
    return rows


def main():
    ap = argparse.ArgumentParser(description="Score the image bake-off")
    ap.add_argument("--root", default=str(DEFAULT_OUT), help="bake-off output dir (one folder per model)")
    ap.add_argument("--grade", nargs="*", default=[], choices=sorted(MODELS),
                    help="grade these model folders first (GPU)")
    ap.add_argument("--grader", default="vlm_reference", help="'none' grades CLIP only")
    ap.add_argument("--name", default="stills_bakeoff", help="data/outputs/<name>.json")
    a = ap.parse_args()

    t0 = time.perf_counter()
    story = load_story()
    grader = None if a.grader.lower() == "none" else a.grader
    for key in a.grade:
        grade_model_dir(Path(a.root) / key, story, grader=grader)
    rows = summarize(a.root, story)
    for r in rows:
        print(f"{r['model']:16s} {r['style']:11s} {r['tier']:9s} n={r['n_scale_graded']:3d} "
              f"acc5={r['scale_acc_5class']} coarse={r['scale_acc_coarse']} clip={r['clip_score_beat']} "
              f"cons={r['consistency']} s/img={r['sec_per_image_median']}")
    path = save_results(
        a.name, stage="stills", model="image_bakeoff", split=f"eval_shots v{story['version']} "
        f"(frozen {story['frozen_date']})",
        n={"shots": len(story["shots"]), "rows": len(rows), "images": sum(r["n_images"] for r in rows)},
        metrics={f"{r['model']}/{r['style']}/{r['tier']}": r for r in rows},
        code_files=CODE_FILES,
        config={"scale_grader": grader, "clip_model": CLIP_MODEL_ID,
                "consistency_scales": list(CONSISTENCY_SCALES), "root": str(a.root)},
        seed=BASE_SEED, seconds=time.perf_counter() - t0,
    )
    print("saved", path)


if __name__ == "__main__":
    main()
