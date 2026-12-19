"""
Breakdown stage: download MovieSum (Saxena and Keller, ACL Findings 2024) and build the labeled
breakdown dataset.

2,200 screenplays as XML inside JSONL, official split 1800 / 200 / 200, CC BY-NC 4.0.
Source: https://huggingface.co/datasets/rohitsaxena/MovieSum

Filters (decided from the data look, data/outputs/breakdown_data_report.json):
  - train films whose IMDb id also appears in test are removed from train
  - films with fewer than MIN_SCENES parsed scenes are dropped from every split
Parsing and labeling rules: scripts/breakdown/screenplay.py.
Writes data/processed/breakdown/{split}.jsonl and data/outputs/breakdown_dataset_stats.json.
"""

import json
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

from scripts.breakdown.screenplay import parse_screenplay

REPO_ID = "rohitsaxena/MovieSum"
SPLITS = ["train", "val", "test"]
RAW_DIR = Path("data/raw/moviesum")
OUT_DIR = Path("data/processed/breakdown")
STATS = Path("data/outputs/breakdown_dataset_stats.json")
MIN_SCENES = 20


def download_moviesum() -> dict[str, Path]:
    """Download the three official split files into data/raw/moviesum/. Skips files already there."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split in SPLITS:
        paths[split] = Path(hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=f"{split}.jsonl",
            local_dir=RAW_DIR,
        ))
        print(f"{split:5s} -> {paths[split]} ({paths[split].stat().st_size / 1e6:.1f} MB)")
    return paths


def build_dataset() -> dict:
    """Parse every screenplay into units and labels, apply the filters, write one JSONL per split."""
    rows = {s: [json.loads(l) for l in open(RAW_DIR / f"{s}.jsonl", encoding="utf-8")] for s in SPLITS}
    test_ids = {r["imdb_id"] for r in rows["test"]}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = {"min_scenes": MIN_SCENES, "splits": {}}

    for split in SPLITS:
        s = Counter()
        removed_overlap, removed_few = [], []
        ie, tod, shot, kind = Counter(), Counter(), Counter(), Counter()
        with open(OUT_DIR / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows[split]:
                s["films_in"] += 1
                if split == "train" and r["imdb_id"] in test_ids:
                    removed_overlap.append(r["movie_name"])
                    continue
                parsed = parse_screenplay(r["script"])
                if len(parsed["scenes"]) < MIN_SCENES:
                    removed_few.append({"film": r["movie_name"], "scenes": len(parsed["scenes"])})
                    continue
                for k, v in parsed["counts"].items():
                    s[k] += v
                s["films_out"] += 1
                s["units"] += len(parsed["units"])
                s["scenes"] += len(parsed["scenes"])
                for u in parsed["units"]:
                    kind[u["kind"]] += 1
                    shot[u["shot"] or "none"] += 1
                for sc in parsed["scenes"]:
                    ie[sc["int_ext"] or "none"] += 1
                    tod[sc["tod"] or "none"] += 1
                f.write(json.dumps({"film": r["movie_name"], "imdb_id": r["imdb_id"],
                                    "units": parsed["units"], "scenes": parsed["scenes"]}) + "\n")
        stats["splits"][split] = {
            **dict(s),
            "removed_overlap_with_test": removed_overlap,
            "removed_under_min_scenes": {"count": len(removed_few), "films": removed_few},
            "boundary_rate": round(s["scenes"] / s["units"], 4),
            "unit_kind": dict(kind), "int_ext": dict(ie), "time_of_day": dict(tod),
            "shot_weak_labels": dict(shot),
        }
        print(f"{split:5s}: {s['films_out']}/{s['films_in']} films, {s['scenes']} scenes, {s['units']} units")
    STATS.write_text(json.dumps(stats, indent=2))
    return stats


def main():
    download_moviesum()
    build_dataset()


if __name__ == "__main__":
    main()
