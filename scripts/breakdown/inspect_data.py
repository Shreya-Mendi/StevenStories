"""
Breakdown stage: look at MovieSum before building any dataset or model.

Answers: how scenes are marked, how often a scene heading (slugline) is present and where,
INT/EXT and time-of-day label balance, how many camera directions exist as weak shot labels,
text artifacts, and split leakage. Writes data/outputs/breakdown_data_report.json and prints
5 samples.
"""

import json
import random
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

RAW_DIR = Path("data/raw/moviesum")
OUT = Path("data/outputs/breakdown_data_report.json")
SPLITS = ["train", "val", "test"]

SLUG = re.compile(r"^\s*(INT\.?\s*/\s*EXT|EXT\.?\s*/\s*INT|I\s*/\s*E|INTERIOR|EXTERIOR|INT|EXT)\b[.\s-]", re.I)
DAY_WORDS = ["DAY", "MORNING", "AFTERNOON", "DAWN", "SUNRISE", "NOON", "A.M."]
NIGHT_WORDS = ["NIGHT", "EVENING", "DUSK", "SUNSET", "TWILIGHT", "MIDNIGHT", "P.M."]
CARRY_WORDS = ["CONTINUOUS", "LATER", "SAME", "MOMENTS", "CONTINUED"]
CAMERA = {
    "extreme_close": r"\bEXTREME CLOSE",
    "close": r"\bCLOSE[ -]?(ON|UP|SHOT)\b",
    "medium": r"\bMEDIUM (SHOT|CLOSE)\b",
    "wide": r"\bWIDE (SHOT|ANGLE|ON)\b|\bWIDE\s*$",
    "two_shot": r"\bTWO[ -]SHOT\b",
    "angle_on": r"\bANGLE ON\b|\bNEW ANGLE\b|\bREVERSE ANGLE\b",
    "pov": r"\bP\.?O\.?V\.?\b",
    "insert": r"\bINSERT\b",
    "tracking": r"\bTRACKING\b|\bTRACK WITH\b",
    "push_dolly": r"\bPUSH(ING)? IN\b|\bDOLLY\b",
    "pan": r"\bPAN(S|NING)?\b",
    "crane_aerial": r"\bCRANE\b|\bAERIAL\b",
    "over_shoulder": r"\bOVER[ -]THE[ -]SHOULDER\b|\bO\.?T\.?S\.?\b",
}
# Screenplays write camera directions in capitals, so match case-sensitively to avoid
# "a frying pan" or "close up the shop".
CAMERA_RE = {k: re.compile(v) for k, v in CAMERA.items()}
PTB_ARTIFACT = re.compile(r"-LRB-|-RRB-| \.(\s|$)| ,| 's\b")


def int_ext(slug: str) -> str:
    head = slug.upper()
    if re.match(r"^\s*(INT\.?\s*/\s*EXT|EXT\.?\s*/\s*INT|I\s*/\s*E)", head):
        return "INT/EXT"
    return "INT" if head.lstrip().startswith("INT") else "EXT"


def time_of_day(slug: str) -> str:
    s = slug.upper()
    tail = re.split(r"\s-+\s|--", s)[-1] if re.search(r"\s-+\s|--", s) else s
    for bucket, words in (("CARRY", CARRY_WORDS), ("NIGHT", NIGHT_WORDS), ("DAY", DAY_WORDS)):
        if any(w in tail for w in words):
            return bucket
    for bucket, words in (("NIGHT", NIGHT_WORDS), ("DAY", DAY_WORDS)):
        if any(w in s for w in words):
            return bucket
    return "NONE"


def parse(script: str):
    try:
        return ET.fromstring(script), None
    except ET.ParseError as e:
        return None, str(e)


def main():
    random.seed(42)
    report = {"source": "rohitsaxena/MovieSum", "splits": {}}
    tag_counts = Counter()
    ids = {}
    samples = []
    agg = Counter()
    scenes_per_film, words_per_scene, elems_per_scene = [], [], []
    ie_counts, tod_counts = Counter(), Counter()
    cam_lines, cam_films = Counter(), Counter()
    first_tag_counts = Counter()
    parse_fail = []
    few_scene_films, decades = [], Counter()
    long_scenes = 0

    for split in SPLITS:
        rows = [json.loads(l) for l in open(RAW_DIR / f"{split}.jsonl", encoding="utf-8")]
        ids[split] = {r["imdb_id"] for r in rows}
        report["splits"][split] = {"films": len(rows)}
        for r in rows:
            root, err = parse(r["script"])
            if root is None:
                parse_fail.append({"split": split, "film": r["movie_name"], "error": err})
                continue
            scenes = root.findall("scene")
            scenes_per_film.append(len(scenes))
            if len(scenes) < 20:
                few_scene_films.append({"split": split, "film": r["movie_name"], "scenes": len(scenes)})
            m = re.search(r"_(\d{4})$", r["movie_name"])
            decades[f"{m.group(1)[:3]}0s" if m else "unknown"] += 1
            film_cams = set()
            for sc in scenes:
                elems = list(sc)
                agg["scenes"] += 1
                elems_per_scene.append(len(elems))
                n_words = sum(len((e.text or "").split()) for e in elems)
                words_per_scene.append(n_words)
                if n_words > 2000:
                    long_scenes += 1
                if elems:
                    first_tag_counts[elems[0].tag] += 1
                first = elems[0] if elems else None
                first_is_slug = (first is not None and first.tag == "stage_direction"
                                 and SLUG.match(first.text or ""))
                if first_is_slug:
                    agg["scenes_with_slug_first"] += 1
                    ie_counts[int_ext(first.text)] += 1
                    tod_counts[time_of_day(first.text)] += 1
                for i, e in enumerate(elems):
                    tag_counts[e.tag] += 1
                    text = e.text or ""
                    if e.tag == "stage_direction" and SLUG.match(text) and i > 0:
                        agg["slugs_not_first_in_scene"] += 1
                    if e.tag in ("stage_direction", "scene_description"):
                        agg["action_elements"] += 1
                        if PTB_ARTIFACT.search(text):
                            agg["action_elements_with_ptb_artifacts"] += 1
                        for k, rx in CAMERA_RE.items():
                            if rx.search(text):
                                cam_lines[k] += 1
                                film_cams.add(k)
                    if e.tag == "dialogue":
                        agg["dialogue_elements"] += 1
                        if PTB_ARTIFACT.search(text):
                            agg["dialogue_elements_with_ptb_artifacts"] += 1
            for k in film_cams:
                cam_films[k] += 1
            if len(samples) < 5 and random.random() < 0.01 and scenes:
                sc = scenes[min(3, len(scenes) - 1)]
                samples.append({"split": split, "film": r["movie_name"],
                                "elements": [(e.tag, (e.text or "")[:220]) for e in list(sc)[:5]]})

    def summary(xs):
        return {"mean": round(statistics.mean(xs), 1), "median": statistics.median(xs),
                "min": min(xs), "max": max(xs)}

    n_scenes = agg["scenes"]
    report.update({
        "parse_failures": {"count": len(parse_fail), "examples": parse_fail[:5]},
        "split_overlap_imdb_ids": {
            "train_val": len(ids["train"] & ids["val"]),
            "train_test": len(ids["train"] & ids["test"]),
            "val_test": len(ids["val"] & ids["test"]),
        },
        "element_tag_counts": dict(tag_counts.most_common()),
        "first_element_tag_in_scene": dict(first_tag_counts.most_common()),
        "scenes_total": n_scenes,
        "scenes_per_film": summary(scenes_per_film),
        "elements_per_scene": summary(elems_per_scene),
        "words_per_scene": summary(words_per_scene),
        "scenes_over_2000_words": long_scenes,
        "films_under_20_scenes": {"count": len(few_scene_films), "examples": few_scene_films[:8]},
        "films_by_decade": dict(sorted(decades.items())),
        "slugline": {
            "scenes_with_slug_as_first_element": agg["scenes_with_slug_first"],
            "share_of_scenes": round(agg["scenes_with_slug_first"] / n_scenes, 4),
            "slug_lines_found_mid_scene": agg["slugs_not_first_in_scene"],
        },
        "int_ext_counts": dict(ie_counts.most_common()),
        "time_of_day_counts": dict(tod_counts.most_common()),
        "camera_direction_lines": dict(cam_lines.most_common()),
        "camera_direction_films_with_any": dict(cam_films.most_common()),
        "camera_direction_lines_total": sum(cam_lines.values()),
        "text_artifacts": {
            "action_elements": agg["action_elements"],
            "action_with_ptb_artifacts": agg["action_elements_with_ptb_artifacts"],
            "dialogue_elements": agg["dialogue_elements"],
            "dialogue_with_ptb_artifacts": agg["dialogue_elements_with_ptb_artifacts"],
        },
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items()}, indent=1))
    print("\n=== 5 samples (4th scene of a random film, first 5 elements) ===")
    for s in samples:
        print(f"\n--- {s['split']} | {s['film']}")
        for tag, text in s["elements"]:
            print(f"  <{tag}> {text}")


if __name__ == "__main__":
    main()
