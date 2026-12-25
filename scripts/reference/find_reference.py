"""Find a real trailer frame for each planned shot: same size, same people count, closest content.

1. Filter the index by the planned shot size (gold labels).
2. Filter by people: buckets 0, 1, 2, 3+ (main people, see people.main_people). For ECS, 0 and 1 are
   one bucket, because an extreme close-up of hands or a face part often has no detectable person
   (2026-12-19 probe: 3 of 20 ECS frames had no box). If the bucket is empty: +-1, then any count.
   A close-up (CS) of a person also needs a visible face: the first film's last shot, his smile on the phone, got a
   hand over a basket that the dataset labels CS, and the still had no face (2026-12-24).
3. Rank by CLIP cosine between the beat text and the frame. CLIP has never seen our character names,
   so each name is replaced by the character's tag noun ("Tetsuo" -> "the old man in the gray
   cardigan and thick black glasses") before encoding.

Top 1 drives the still; the top 5 are kept for error analysis.

    python -m scripts.reference.find_reference --story stories/round-one/story.json --slug round-one
    python -m scripts.reference.find_reference --story data/examples/eval_shots.json --slug eval
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.reference.build_index import CLASSES, OUT, paths
from scripts.stills import shot_list
from scripts.stills.prompts import is_human
from src.almighty.runlog import save_results

TOP_K = 5
# Frames darker than this mean gray (0 to 255) stay out of the pool unless nothing else matches.
# CLIP pairs night and rain beats with dark frames (eval top picks: 7 of 50 below mean gray 20,
# against 177 of 2,813 in the index), but the reference is there for its structure, and below 15
# the person detector finds a person in 83.8% of CS and MS frames, against 97 to 99% in every
# brighter bin (2026-12-19, n=1,241). Night lighting comes from the prompt instead.
MIN_GRAY = 15
# A visible face: DWPose is at least this sure of the nose and both eyes of a main person. 297 of the index's 324
# one-person close-ups pass; the median is 0.93.
MIN_FACE = 0.5
FACE_POINTS = (0, 14, 15)          # nose, right eye, left eye in OpenPose order
ROOT = Path(__file__).resolve().parents[2]


def aliases(key: str, character: dict) -> list[str]:
    """Ways a beat names a character: full name, title + surname, first name, surname, key."""
    parts = (character.get("name") or "").split()
    out = {key, key.title(), " ".join(parts)}
    if parts:
        out.add(parts[0])
        if len(parts) > 1:
            out.add(parts[-1])
            if character.get("title"):
                out.add(f"{character['title']} {parts[-1]}")
        if character.get("title"):
            out.add(f"{character['title']} {' '.join(parts)}")
    return [a for a in out if len(a) > 1]


def query_text(beat: str, characters: dict) -> str:
    """The beat with every character name replaced by the character's tag noun, in one pass."""
    lookup = {a: c["tag_noun"] for k, c in characters.items() if c.get("tag_noun") for a in aliases(k, c)}
    if not lookup:
        return beat
    pattern = re.compile(r"\b(" + "|".join(re.escape(a) for a in sorted(lookup, key=len, reverse=True)) + r")\b")
    return pattern.sub(lambda m: lookup[m.group(1)], beat)


def planned_people(shot: dict) -> int:
    """The planner's people_in_frame; older stories fall back to the characters in frame."""
    return int(shot["people_in_frame"]) if "people_in_frame" in shot else len(shot["characters"])


def bucket(n: int, scale: str) -> int:
    b = min(int(n), 3)
    return 0 if scale == "ECS" and b == 1 else b


def face_score(people: list[dict]) -> float:
    """How sure the pose model is of the clearest face among the shot's main people, 0 with nobody in frame."""
    return max((min(p["keypoints"][j][2] for j in FACE_POINTS) for p in people if p["main"]), default=0.0)


def needs_face(shot: dict, characters: dict) -> bool:
    """A close-up of a human character. ECS is left out: it may be a hand, and MS may be over a shoulder."""
    return shot["scale"] == "CS" and any(is_human(characters[c]) for c in shot["characters"] if c in characters)


def candidates(index: pd.DataFrame, scale: str, people: int, face: bool = False) -> tuple[pd.DataFrame, str]:
    same = index[index.label5 == scale]
    if face and (same.face >= MIN_FACE).any():
        same = same[same.face >= MIN_FACE]
    if "mean_gray" in same and (same.mean_gray >= MIN_GRAY).any():
        same = same[same.mean_gray >= MIN_GRAY]
    want = bucket(people, scale)
    got = same.people.map(lambda k: bucket(k, scale))
    for level, mask in (("exact", got == want), ("near", (got - want).abs() <= 1)):
        if mask.any():
            return same[mask], level
    return same, "any"


def rank(index: pd.DataFrame, image_emb: np.ndarray, shot: dict, text_emb: np.ndarray, query: str,
         k: int = TOP_K, used: set[str] = frozenset(), face: bool = False) -> dict:
    """Top k of the pool by cosine, skipping frames an earlier shot of the story already took."""
    people = planned_people(shot)
    pool, level = candidates(index, shot["scale"], people, face)
    sims = image_emb[pool.index.to_numpy()] @ text_emb
    order = np.argsort(-sims, kind="stable")
    fresh = [j for j in order if pool.ref_id.iloc[j] not in used]
    skipped = int(np.flatnonzero(np.isin(order, fresh))[0]) if fresh else 0
    order = (fresh or list(order))[:k]
    return {"shot_id": shot["id"], "scale": shot["scale"], "people": people, "beat": shot["beat"],
            "query": query, "size_pool": int((index.label5 == shot["scale"]).sum()), "candidates": len(pool),
            "fallback": level, "skipped_used": skipped, "face_required": face,
            "refs": [{"ref_id": pool.ref_id.iloc[j], "film": pool.film.iloc[j], "clip": round(float(sims[j]), 4),
                      "people": int(pool.people.iloc[j])} for j in order]}


def load_index(out: Path = OUT) -> tuple[pd.DataFrame, np.ndarray]:
    p = paths(out)
    index = pd.read_parquet(p["index"]).merge(pd.read_parquet(p["people"]), on="ref_id", how="left")
    emb = np.load(p["clip"])
    with open(p["poses"]) as f:
        faces = {r["ref_id"]: face_score(r["people"]) for r in map(json.loads, f)}
    index["face"] = index.ref_id.map(faces)
    if len(index) != len(emb) or index.people.isna().any() or index.face.isna().any():
        raise RuntimeError("reference index is incomplete; run scripts.reference.build_index")
    return index.reset_index(drop=True), emb


def find_all(story: dict, index: pd.DataFrame, image_emb: np.ndarray, embed_texts) -> list[dict]:
    """One reference per shot, in story order. A frame goes to one shot only: the 2026-12-19 first
    run gave round-one's three medium shots the same frame, which would give three stills one layout."""
    queries = [query_text(s["beat"], story["characters"]) for s in story["shots"]]
    texts = embed_texts(queries)
    used, out = set(), []
    for s, t, q in zip(story["shots"], texts, queries):
        r = rank(index, image_emb, s, t, q, used=used, face=needs_face(s, story["characters"]))
        used.add(r["refs"][0]["ref_id"])
        out.append(r)
    return out


def summarize(results: list[dict]) -> dict:
    top1 = [r["refs"][0]["ref_id"] for r in results]
    return {"shots": len(results),
            "fallback": {lvl: sum(r["fallback"] == lvl for r in results) for lvl in ("exact", "near", "any")},
            "median_top1_clip": round(float(np.median([r["refs"][0]["clip"] for r in results])), 4),
            "median_candidates": float(np.median([r["candidates"] for r in results])),
            "top1_frames_reused": len(top1) - len(set(top1)),
            "shots_that_skipped_a_used_frame": sum(r.get("skipped_used", 0) > 0 for r in results),
            "top1_films": len({r["refs"][0]["film"] for r in results}),
            "by_scale": {c: sum(r["scale"] == c for r in results) for c in CLASSES}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--story", type=Path, required=True)
    ap.add_argument("--slug", required=True)
    a = ap.parse_args(argv)
    from scripts.reference.build_index import device
    from scripts.stills.graders import CLIP_MODEL_ID, ClipEmbedder

    story = shot_list.load_story(a.story)
    index, emb = load_index()
    clip = ClipEmbedder(device=device())
    results = find_all(story, index, emb, clip.texts)
    metrics = summarize(results)
    story_dir = a.story.resolve().parent
    if story_dir.parent == ROOT / "stories":
        (story_dir / "references.json").write_text(json.dumps(
            {r["shot_id"]: {"ref_id": r["refs"][0]["ref_id"], "top5": [x["ref_id"] for x in r["refs"]],
                            "fallback": r["fallback"]} for r in results}, indent=1))
    save_results(f"reference_{a.slug}_queries", stage="reference", model=f"{CLIP_MODEL_ID} text-image cosine",
                 split="index: train+val middle frames", n={"shots": len(results), "index": len(index)},
                 metrics=metrics, code_files=["scripts/reference/find_reference.py"], config={"top_k": TOP_K, "min_gray": MIN_GRAY, "min_face": MIN_FACE, "story": str(a.story)},
                 extra={"shots": results})
    for r in results:
        t = r["refs"][0]
        print(f"{r['shot_id']} {r['scale']:3s} p{r['people']} {r['fallback']:5s} {r['candidates']:4d} cand  "
              f"top1 {t['ref_id']} clip {t['clip']:.3f}  | {r['query'][:70]}")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
