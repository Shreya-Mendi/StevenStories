"""
Shotcheck, anime extension, step 1: pick which Sakugabooru clips become labeled anime frames.

Source: Sakugabooru2025 (huggingface.co/datasets/trojblue/sakugabooru2025). The compilation is MIT;
the anime in it belongs to its studios, so frames stay private and research-only (never uploaded to a
public place). Metadata for every post is one 216 MB file, `sakuga-meta-all.jsonl`; media sit in
WebDataset tars, one tar per block of 1,000 post ids (tar = post_id // 1000, checked against
`train/shardindex.json` on 2026-12-17: every tar's sample count matches).

Rules, from the data look on 2026-12-17 (240,242 posts):
  - video posts only (mp4 / webm); images on this site are mostly production sketches.
  - rating Safe only (233,399 Safe, 4,461 Questionable, 2,382 Explicit).
  - at least one copyright (series) tag, so every frame has a franchise for the split.
  - general tags that make a clip not "finished Japanese anime" are excluded: production materials,
    genga, layout, storyboard, settei (sketches and design sheets), western, eastern (US / European and
    Chinese animation), cgi (3D-rendered characters; "3d background" is kept).
  - at least one CHARACTER_TAGS tag. The first 71 frames (tar 5, before this rule) were about one
    third pure effects (explosions, beams, smoke, sky) with no character, which have no shot size
    in our person-based definitions, and every still we generate has a character in it.
  - live action, rotoscope, title animation, stop motion, flipbook and sprite clips are excluded too.
  - franchises: series tags that ever appear on the same post are one franchise (union-find), so
    Naruto and Naruto Shippuuden, or a show and its second season, can never sit in different splits.
  - the site favors effects and fighting clips (125,192 "effects", 55,092 "fighting" tags), so the
    label distribution is checked after labeling, not assumed.
  - tars are contiguous id ranges, so a tar holds the posts of one period. Tars are chosen spread
    evenly over the id range until the capped clip count reaches TARGET_CLIPS. Nothing is stored:
    anime_frames.py streams each tar over HTTP range reads, reads only the 512-byte headers plus the
    chosen clips, keeps one frame per clip and drops the clip (the Mac had ~15 GB free, 97% full, on
    2026-12-17). Options compared that day: a 3 GB tar limit cost ~16 GB of network but kept only
    posts from 2014-2019; no limit costs ~24.5 GB and spans 2014-2024. Picked no limit, cap 12.
  - at most CAP_PER_FRANCHISE clips per franchise, in a seeded order, so no single show dominates.

Writes data/processed/anime/catalog.csv (one row per chosen clip) and
data/outputs/anime_catalog_report.json.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.almighty.runlog import ROOT, save_results

RAW = ROOT / "data" / "raw" / "sakuga"
META = RAW / "sakuga-meta-all.jsonl"
SHARD_INDEX = RAW / "train" / "shardindex.json"
OUT = ROOT / "data" / "processed" / "anime"

VIDEO_EXT = {"mp4", "webm"}
EXCLUDE_TAGS = {"production materials", "genga", "layout", "storyboard", "settei",
                "western", "eastern", "cgi", "live action", "rotoscope", "title animation", "stop motion",
                "flipbook", "sprite"}
# Tags that say a character is on screen. "fighting" is left out (it also covers mecha fights).
CHARACTER_TAGS = {"character acting", "hair", "fabric", "running", "sports", "performance", "walk cycle",
                  "dancing", "crying", "crowd", "instruments"}
CAP_PER_FRANCHISE = 12
SEED = 0
MAX_TAR_GB = 1e9          # no limit: tars are streamed, never stored
TARGET_CLIPS = 3200       # ~3,000 frames expected to survive the frame checks (inferred)


def _ext(url: str | None) -> str:
    name = (url or "").rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[-1].lower() if "." in name else "none"


def load_posts(path: Path = META) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            _, r = next(iter(json.loads(line).items()))
            tags = r.get("tags") or {}
            rows.append({
                "post_id": int(r["post_id"]),
                "ext": _ext(r.get("image_url")),
                "rating": r.get("rating"),
                "series": list(tags.get("tag-type-copyright") or []),
                "artists": list(tags.get("tag-type-artist") or []),
                "general": list(tags.get("tag-type-general") or []),
                "year": (r.get("timestamp") or "")[:4],
                "width": r.get("width"), "height": r.get("height"),
            })
    df = pd.DataFrame(rows)
    df["tar"] = df["post_id"] // 1000
    return df


def eligible(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the rules in order; return the kept posts and how many each rule removed."""
    steps = {"posts": len(df)}
    df = df[df["ext"].isin(VIDEO_EXT)]
    steps["video"] = len(df)
    df = df[df["rating"] == "Safe"]
    steps["safe"] = len(df)
    df = df[df["series"].map(len) > 0]
    steps["has_series"] = len(df)
    df = df[~df["general"].map(lambda g: bool(EXCLUDE_TAGS & set(g)))]
    steps["finished_japanese_2d"] = len(df)
    df = df[df["general"].map(lambda g: bool(CHARACTER_TAGS & set(g)))]
    steps["has_character_tag"] = len(df)
    return df.copy(), steps


def franchises(series_lists) -> dict[str, str]:
    """Series tag -> franchise name. Tags on one post are joined; the name is the most used tag."""
    parent: dict[str, str] = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    use = Counter()
    for tags in series_lists:
        for t in tags:
            parent.setdefault(t, t)
            use[t] += 1
        for a, b in zip(tags, tags[1:]):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    groups: dict[str, list[str]] = {}
    for t in parent:
        groups.setdefault(find(t), []).append(t)
    out = {}
    for members in groups.values():
        name = max(members, key=lambda t: (use[t], t))
        for t in members:
            out[t] = name
    return out


def choose_tars(df: pd.DataFrame, shard_index: dict, max_gb: float = MAX_TAR_GB,
                target: int = TARGET_CLIPS, cap: int = CAP_PER_FRANCHISE, seed: int = SEED) -> list[int]:
    """Tars spread evenly over the id range, each under max_gb, added until the capped clip count
    reaches target."""
    size = {int(s["url"].split(".")[0]): s["filesize"] / 1e9 for s in shard_index["shardlist"]}
    per_tar = df.groupby("tar").size()
    ok = sorted(t for t in per_tar.index if t in size and size[t] <= max_gb and per_tar[t] >= 50)
    for k in range(1, len(ok) + 1):
        picks = sorted({ok[i] for i in np.linspace(0, len(ok) - 1, k).round().astype(int)})
        if len(cap_clips(df[df["tar"].isin(picks)], cap, seed)) >= target:
            return picks
    return ok


def cap_clips(df: pd.DataFrame, cap: int = CAP_PER_FRANCHISE, seed: int = SEED) -> pd.DataFrame:
    order = np.random.default_rng(seed).permutation(len(df))
    shuffled = df.iloc[order]
    return shuffled.groupby("franchise", sort=False).head(cap).sort_values("post_id")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=TARGET_CLIPS)
    ap.add_argument("--max-tar-gb", type=float, default=MAX_TAR_GB)
    args = ap.parse_args(argv)
    t0 = time.time()
    posts = load_posts()
    kept, steps = eligible(posts)
    fr = franchises(kept["series"])
    kept["franchise"] = kept["series"].map(lambda s: fr[s[0]])
    shard_index = json.loads(SHARD_INDEX.read_text())
    tars = choose_tars(kept, shard_index, args.max_tar_gb, args.target)
    chosen = cap_clips(kept[kept["tar"].isin(tars)])
    size = {int(s["url"].split(".")[0]): s["filesize"] / 1e9 for s in shard_index["shardlist"]}
    per_sample = {int(s["url"].split(".")[0]): s["filesize"] / max(s["nsamples"], 1) / 1e9
                  for s in shard_index["shardlist"]}
    OUT.mkdir(parents=True, exist_ok=True)
    out = chosen.assign(series=chosen["series"].map("|".join), artists=chosen["artists"].map("|".join),
                        general=chosen["general"].map("|".join))
    out[["post_id", "tar", "ext", "franchise", "series", "artists", "general", "year", "width", "height"]] \
        .to_csv(OUT / "catalog.csv", index=False)
    fr_sizes = Counter(fr.values())
    gen = Counter(g for gs in chosen["general"] for g in gs)
    report = {
        "filter_steps": steps,
        "franchises_all_eligible": int(kept["franchise"].nunique()),
        "largest_franchises_by_series_tags": fr_sizes.most_common(5),
        "tars": tars,
        "tars_gb": round(sum(size[t] for t in tars), 2),
        "network_gb_estimate": round(sum(per_sample[t] for t in chosen["tar"]), 1),
        "clips_in_tars_before_cap": int(kept["tar"].isin(tars).sum()),
        "clips_chosen": int(len(chosen)),
        "franchises_chosen": int(chosen["franchise"].nunique()),
        "years_chosen": dict(sorted(Counter(chosen["year"]).items())),
        "top_general_tags_chosen": gen.most_common(15),
        "top_franchises_chosen": Counter(chosen["franchise"]).most_common(10),
    }
    save_results("anime_catalog_report", stage="shotcheck", model="anime_catalog", split="all",
                 n={"clips": int(len(chosen)), "tars": len(tars)}, metrics={}, seed=SEED,
                 code_files=[__file__], config={"cap_per_franchise": CAP_PER_FRANCHISE,
                                                "max_tar_gb": args.max_tar_gb, "target": args.target,
                                                "exclude_tags": sorted(EXCLUDE_TAGS)},
                 seconds=time.time() - t0, extra=report)
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
