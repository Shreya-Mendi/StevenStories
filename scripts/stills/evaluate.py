"""
Grade generated stills, score each candidate x arm, and pick: the bake-off winner per mode, the
experiment's control type, the tier the app uses.

Two steps, because only the first needs a GPU:
  1. grade_candidate (Colab): for each new image of one candidate and mode: shot size by the mode's
     shotcheck ResNet, people and pose by DWPose, CLIP image embedding (whole frame, plus the person
     crop on single-character shots) and CLIPScore against the beat. Saved next to the images as
     grades.json and clip_embeddings.npz; resumable, nothing is graded twice.
  2. summarize (anywhere): one row per candidate x arm (see graders.py for every metric's definition).

Pick rule (plan v2): among rows above a prompt-match floor, the highest shot-size match; a tie is a
gap of at most one shot (1/n); ties go to the faster model (bake-off) or the better character
identity (tiers). The floor is relative, 90% of the best mean CLIPScore in the comparison, because
CLIPScore's absolute level moves with prompt length and style (inferred; there is no published
absolute bar for CLIP ViT-L/14). Only complete rows (every shot rendered and graded) can be picked,
so every number in a comparison is on the same n.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.stills import structure
from scripts.stills.bakeoff import BASE_SEED, DEFAULT_OUT, RENDERS, candidate_dir
from scripts.stills.graders import (
    character_consistency, clip_scores, framing_check, mean_pairwise_similarity, people_records, person_crop,
    pose_agreement, shot_size_match, unrelated_pair_similarity,
)
from scripts.stills.models import CANDIDATES
from scripts.stills.shot_list import COARSE, load_story, recurring_cast, shots_by_id
from src.almighty.runlog import save_results

GRADES = "grades.json"
EMBEDDINGS = "clip_embeddings.npz"
PROMPT_FLOOR = 0.9
CODE_FILES = [
    "scripts/stills/shot_list.py", "scripts/stills/prompts.py", "scripts/stills/models.py",
    "scripts/stills/structure.py", "scripts/stills/renderers.py", "scripts/stills/bakeoff.py",
    "scripts/stills/graders.py", "scripts/stills/evaluate.py", "data/examples/eval_shots.json",
]


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def _write(path: Path, data: dict) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def _project_path(p: Path) -> str:
    from scripts.stills.shot_list import ROOT
    p = Path(p).resolve()
    return p.relative_to(ROOT.resolve()).as_posix() if p.is_relative_to(ROOT.resolve()) else str(p)


def load_embeddings(cdir: Path) -> dict[str, np.ndarray]:
    path = Path(cdir) / EMBEDDINGS
    if not path.exists():
        return {}
    data = np.load(path)
    return {str(k): data["emb"][i] for i, k in enumerate(data["keys"])}


def save_embeddings(cdir: Path, emb: dict[str, np.ndarray]) -> None:
    keys = sorted(emb)
    tmp = Path(cdir) / (EMBEDDINGS + ".tmp.npz")
    np.savez(tmp, keys=np.array(keys), emb=np.stack([emb[k] for k in keys]) if keys else np.zeros((0, 1)))
    tmp.replace(Path(cdir) / EMBEDDINGS)


# --- 1. grading --------------------------------------------------------------------------------

def grade_candidate(cdir, story: dict, mode: str, graders, records: dict | None = None, log=print) -> dict:
    """Grade every rendered, ungraded image of this mode in one candidate folder."""
    from scripts.reference.people import main_people

    cdir = Path(cdir)
    shots = shots_by_id(story)
    renders = _read(cdir / RENDERS).get("images", {})
    grades = _read(cdir / GRADES) or {"candidate": cdir.name, "images": {}}
    emb = load_embeddings(cdir)
    todo = [rel for rel, r in renders.items()
            if r.get("mode") == mode and rel not in grades["images"] and (cdir / rel).exists()]
    log(f"[grade {cdir.name} {mode}] {len(todo)} new images")
    if not todo:
        return grades
    paths = [cdir / rel for rel in todo]
    sizes = graders.shot_size(mode)(paths)
    image_emb = graders.embedder.images(paths)
    clip = clip_scores(image_emb, graders.embedder.texts([shots[renders[r]["shot_id"]]["beat"] for r in todo]))
    for rel, size, e, c in zip(todo, sizes, image_emb, clip):
        sid = renders[rel]["shot_id"]
        shot = shots[sid]
        rgb = np.asarray(Image.open(cdir / rel).convert("RGB"))
        h, w = rgb.shape[:2]
        found = graders.people(rgb)
        main = [p for p, keep in zip(found, main_people(found) if found else []) if keep]
        still = people_records(main, w, h)
        reference = (records or {}).get(sid, {}).get("people", [])
        crop = person_crop(rgb, still) if len(shot["characters"]) == 1 else None
        emb[rel] = e
        if crop is not None:
            emb[rel + "#crop"] = graders.embedder.pictures([Image.fromarray(np.ascontiguousarray(crop))])[0]
        grades["images"][rel] = {
            "shot_id": sid, "arm": renders[rel]["arm"], "mode": mode, "planned": shot["scale"],
            "shot_size": size, "match": shot_size_match(shot["scale"], size, mode),
            "framing": framing_check(shot["scale"], size, mode), "clip_score": round(float(c), 3),
            "pose": pose_agreement(reference, still, w, h), "people_found": len(found), "main_people": len(main),
            "crop": crop is not None}
    grades["graders"] = graders.describe()
    _write(cdir / GRADES, grades)
    save_embeddings(cdir, emb)
    return grades


# --- 2. scoring --------------------------------------------------------------------------------

def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


def score_arm(cand_key: str, mode: str, arm: str, story: dict, renders: dict, grades: dict,
              emb: dict[str, np.ndarray]) -> dict:
    shots = shots_by_id(story)
    g = {r["shot_id"]: r for r in grades.values() if r["mode"] == mode and r["arm"] == arm}
    rel = {r["shot_id"]: k for k, r in grades.items() if r["mode"] == mode and r["arm"] == arm}
    rend = [r for r in renders.values() if r.get("mode") == mode and r.get("arm") == arm]
    timed = [r["seconds"] for r in rend if not r.get("warmup")] or [r["seconds"] for r in rend]
    row = {"candidate": cand_key, "mode": mode, "arm": arm, "n": len(g), "n_planned": len(story["shots"]),
           "complete": len(g) == len(story["shots"]),
           "recipe": rend[0]["recipe"] if rend else None,
           "shot_size_match": _mean([float(r["match"]) for r in g.values()]),
           "shot_size_match5": _mean([float(r["shot_size"]["pred5"] == r["planned"]) for r in g.values()]),
           "shot_size_match3": _mean([float(COARSE[r["shot_size"]["pred5"]] == COARSE[r["planned"]]) for r in g.values()]),
           "pose_pck": _mean([r["pose"]["pck"] for r in g.values()]),
           "n_pose": sum(r["pose"]["pck"] is not None for r in g.values()),
           "extra_people": _mean([r["pose"]["extra_people"] for r in g.values()]),
           "clip_score": _mean([r["clip_score"] for r in g.values()]),
           "framing": dict(Counter(r["framing"]["verdict"] for r in g.values())),
           "median_seconds": round(statistics.median(timed), 3) if timed else None,
           "n_timed": len(timed),
           "peak_vram_gb": max((r["peak_vram_gb"] for r in rend if r.get("peak_vram_gb") is not None), default=None),
           "prompt_cut": sum(1 for r in rend if r.get("prompt_cut"))}     # set by a renderer that truncates
    cast = recurring_cast(story)
    identity = {}
    for c in cast:
        keys = [rel[s] + "#crop" for s in g if shots[s]["characters"] == [c] and rel[s] + "#crop" in emb]
        identity[c] = {"score": mean_pairwise_similarity(np.stack([emb[k] for k in keys])) if len(keys) >= 2 else None,
                       "n_crops": len(keys)}
    row["identity_by_character"] = identity
    row["identity"] = _mean([v["score"] for v in identity.values()])
    frame = {s: emb[rel[s]] for s in g if rel[s] in emb}
    cons = character_consistency(frame, story["shots"], cast)
    row["frame_consistency"] = _mean([v["score"] for v in cons.values()])
    row["frame_consistency_floor"] = unrelated_pair_similarity(frame, story["shots"])
    return row


def summarize(out_root, slug: str, story: dict, mode: str, cand_keys=None, arms=None) -> list[dict]:
    rows = []
    for key in cand_keys or [k for k, c in CANDIDATES.items() if mode in c.modes]:
        cdir = candidate_dir(out_root, slug, key)
        renders = _read(cdir / RENDERS).get("images", {})
        grades = _read(cdir / GRADES).get("images", {})
        emb = load_embeddings(cdir)
        for arm in sorted({r["arm"] for r in grades.values() if r["mode"] == mode}):
            if arms is None or arm in arms:
                rows.append(score_arm(key, mode, arm, story, renders, grades, emb))
    return rows


def pick(rows: list[dict], by: str = "candidate", tie_break: str = "speed", floor: float = PROMPT_FLOOR) -> dict:
    """Apply the pick rule. Returns the winner, the floor, who passed it, the tie and the reason."""
    ready = [r for r in rows if r["complete"] and r["shot_size_match"] is not None and r["clip_score"] is not None]
    if not ready:
        raise ValueError("no complete, graded rows to pick from")
    best_clip = max(r["clip_score"] for r in ready)
    bar = round(floor * best_clip, 4)
    passed = [r for r in ready if r["clip_score"] >= bar]
    best = max(r["shot_size_match"] for r in passed)
    one_shot = 1.0 / max(r["n"] for r in passed)
    tied = [r for r in passed if r["shot_size_match"] >= best - one_shot - 1e-9]
    if tie_break == "speed":
        winner = min(tied, key=lambda r: (r["median_seconds"] if r["median_seconds"] is not None else float("inf"),
                                          -r["shot_size_match"]))
    else:
        winner = max(tied, key=lambda r: (r["identity"] if r["identity"] is not None else -1.0, r["shot_size_match"]))
    reason = (f"{winner[by]}: shot-size match {winner['shot_size_match']:.3f} (best {best:.3f}, ties within one shot "
              f"= {one_shot:.3f}); prompt match {winner['clip_score']:.2f} vs floor {bar:.2f} "
              f"({floor:.0%} of the best, {best_clip:.2f})")
    if len(tied) > 1:
        reason += f"; tie of {len(tied)} broken by {tie_break}"
    return {"winner": winner[by], "floor": bar, "best_clip": best_clip, "passed": [r[by] for r in passed],
            "tied": [r[by] for r in tied], "tie_break": tie_break, "reason": reason,
            "left_out_incomplete": [r[by] for r in rows if not r["complete"]]}


def save(name: str, rows: list[dict], decision: dict | None, story: dict, mode: str, seconds: float | None = None,
         extra: dict | None = None) -> Path:
    n = {"shots": len(story["shots"]), "rows": len(rows)}
    return save_results(name, stage="stills", model=(decision or {}).get("winner") or "none",
                        split=f"{story.get('title', 'eval shots')} v{story.get('version')} ({len(story['shots'])} shots)",
                        n=n, metrics={"rows": rows, "pick": decision}, code_files=CODE_FILES,
                        config={"mode": mode, "prompt_floor": PROMPT_FLOOR}, seed=BASE_SEED, seconds=seconds,
                        extra=extra or {})


# --- 5 mispredictions, for a human to explain ------------------------------------------------

def mispredictions(out_root, slug: str, story: dict, cand_key: str, mode: str, arm: str, k: int = 5) -> dict:
    """The arm's k worst stills, each with blanks for cause and mitigation (filled in after looking).

    Order: confident shot-size misses first (the product promise is the planned framing), then the
    lowest pose agreement, then the lowest prompt match; one entry per shot."""
    cdir = candidate_dir(out_root, slug, cand_key)
    grades = {k_: g for k_, g in _read(cdir / GRADES).get("images", {}).items() if g["mode"] == mode and g["arm"] == arm}
    misses = sorted((g for g in grades.items() if not g[1]["match"]), key=lambda g: -g[1]["shot_size"]["confidence"])
    poses = sorted((g for g in grades.items() if g[1]["pose"]["pck"] is not None), key=lambda g: g[1]["pose"]["pck"])
    prompts = sorted(grades.items(), key=lambda g: g[1]["clip_score"])
    picked, seen = [], set()
    for why, pool in (("shot size missed", misses), ("pose did not hold", poses), ("beat not drawn", prompts)):
        for rel, g in pool:
            if len(picked) == k:
                break
            if g["shot_id"] not in seen:
                seen.add(g["shot_id"])
                picked.append({"shot_id": g["shot_id"], "image": _project_path(cdir / rel), "why_listed": why,
                               "planned": g["planned"], "framing": g["framing"]["text"],
                               "confidence": g["shot_size"]["confidence"], "pose_pck": g["pose"]["pck"],
                               "extra_people": g["pose"]["extra_people"], "clip_score": g["clip_score"],
                               "beat": shots_by_id(story)[g["shot_id"]]["beat"], "cause": "", "mitigation": ""})
    return {"candidate": cand_key, "mode": mode, "arm": arm, "slug": slug, "n_graded": len(grades),
            "how_to_fill": "Open each image next to its control images; write what went wrong (cause) and one "
                           "concrete change that would fix it (mitigation).", "items": picked}


def main():
    ap = argparse.ArgumentParser(description="Score graded stills and apply the pick rule (no GPU needed)")
    ap.add_argument("--mode", required=True, choices=["live_action", "anime"])
    ap.add_argument("--slug", default="eval")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--arm", default="bakeoff")
    a = ap.parse_args()
    story = load_story(structure.story_path(a.slug))
    rows = summarize(a.out, a.slug, story, a.mode, arms=[a.arm])
    print(json.dumps({"rows": rows, "pick": pick(rows) if rows else None}, indent=1))


if __name__ == "__main__":
    main()
