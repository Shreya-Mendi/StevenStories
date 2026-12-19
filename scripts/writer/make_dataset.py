"""
Writer stage: build the scene-writing dataset from MovieSum (Saxena and Keller, ACL Findings 2024).

One training example = (story summary, scene card, tail of the previous scene) -> the scene in Fountain.
The summary is stored once per film in films.jsonl; scene rows point to it by imdb_id.

Splits: MovieSum's official split, by film. Filters (from the writer data look of 2026-12-09):
  - train films whose IMDb id is also in val or test are removed from train (3 in test)
  - duplicate IMDb ids inside a split keep the first copy (8 in train)
  - a film with fewer than MIN_SCENES INT/EXT headings is re-read with any heading opening a scene
    (JFK, Shrek, The Battle of Algiers write no INT/EXT); if it still has fewer, it is dropped: the XML
    lost its scene tags (about 20 acclaimed films are one or a few <scene> tags in MovieSum itself)
  - films whose text is cut at the page margin or not in English are dropped (fragment rate >= 2%,
    scripts/writer/quality.py)
  - a scene is not a training target if it has no heading, no text, or more than MAX_WORDS words
    (runaway "scenes" where the XML lost a run of headings; the longest raw one is 40,181 words)
Scene parsing and Fountain rules: scripts/writer/fountain.py. Acclaimed flags: scripts/writer/acclaimed.py.

Writes data/processed/writer/films.jsonl, data/processed/writer/{split}_scenes.parquet and
data/outputs/writer_dataset_stats.json.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.breakdown.screenplay import heading_time_of_day
from scripts.writer import acclaimed as acc
from scripts.writer.fountain import (cue_name, moviesum_to_scenes, parse_fountain, scene_card,
                                     to_fountain)
from scripts.writer.quality import FRAG_MAX, fragment_rate

SPLITS = ["train", "val", "test"]
RAW_DIR = Path("data/raw/moviesum")
OUT_DIR = Path("data/processed/writer")
STATS = Path("data/outputs/writer_dataset_stats.json")
MIN_SCENES = 20
MAX_WORDS = 1500
PREV_TAIL_WORDS = 120
CAST_MIN_LINES = 3
TOKENIZER_REPO = "Qwen/Qwen3-8B"  # cached locally; a proxy for the final base model's tokenizer


def load_tokenizer():
    """The cached Qwen3 tokenizer, or None (then token counts are left empty). Never downloads."""
    from huggingface_hub import try_to_load_from_cache
    path = try_to_load_from_cache(TOKENIZER_REPO, "tokenizer.json")
    if not isinstance(path, str):
        return None
    from tokenizers import Tokenizer
    return Tokenizer.from_file(path)


def film_cast(scenes) -> list[str]:
    """Speakers with at least CAST_MIN_LINES cues in the film, most lines first."""
    c = Counter(cue_name(t) for s in scenes for k, t in s["elements"] if k == "character")
    return [n for n, k in c.most_common() if k >= CAST_MIN_LINES]


def tail(text: str, max_words: int) -> str:
    """Last lines of a Fountain scene, up to max_words words, cut at a line break."""
    out, n = [], 0
    for line in reversed(text.rstrip().split("\n")):
        n += len(line.split())
        if n > max_words and out:
            break
        out.append(line)
    return "\n".join(reversed(out)).strip()


def drop_reason(scene, words: int) -> str | None:
    if scene["heading"] is None:
        return "no_heading"
    if words == 0:
        return "empty"
    if words > MAX_WORDS:
        return "too_long"
    return None


def film_rows(row: dict, split: str, flags: dict) -> tuple[dict, list[dict], dict]:
    scenes, counts = moviesum_to_scenes(row["script"])
    convention = "int_ext"
    if sum(1 for s in scenes if s["heading"]) < MIN_SCENES:
        fallback, fcounts = moviesum_to_scenes(row["script"], any_heading=True)
        if sum(1 for s in fallback if s["heading"]) >= MIN_SCENES:
            scenes, counts, convention = fallback, fcounts, "any_heading"
    counts = {**counts, "films_any_heading": int(convention == "any_heading")}
    cast = film_cast(scenes)
    out, outline, prev_text, last_tod = [], [], "", None
    master = [s for s in scenes if s["heading"]]
    for idx, s in enumerate(scenes):
        text = to_fountain(s["heading"], s["elements"])
        tod = None
        if s["heading"]:
            tod = heading_time_of_day(s["heading"])
            tod = last_tod if tod == "CARRY" else tod
            last_tod = tod if tod else last_tod
        card = scene_card(s["heading"] or "", s["elements"], tod, cast)
        parsed = parse_fountain(text)
        reason = drop_reason(s, card["words"])
        out.append({"film": row["movie_name"], "imdb_id": row["imdb_id"], "split": split,
                    "scene_idx": idx, "n_scenes": len(scenes), "heading": s["heading"],
                    "card": json.dumps(card), "prev_tail": tail(prev_text, PREV_TAIL_WORDS),
                    "target": text, "n_words": card["words"],
                    "roundtrip_ok": parsed["heading"] == s["heading"] and parsed["elements"] == s["elements"],
                    "keep": reason is None, "drop_reason": reason, **flags})
        if s["heading"]:
            outline.append({k: card[k] for k in ("heading", "speakers", "opening", "length")})
        prev_text = text
    film = {"film": row["movie_name"], "imdb_id": row["imdb_id"], "split": split,
            "summary": row["summary"], "n_master_scenes": len(master), "heading_convention": convention,
            "cast": cast[:20],
            "outline": outline, **flags}
    return film, out, counts


def build_dataset() -> dict:
    flags_df = (pd.read_csv(acc.OUT_CSV) if acc.OUT_CSV.exists() else acc.build_acclaimed())
    flags_df = flags_df.drop_duplicates("imdb").set_index("imdb")
    rows = {s: [json.loads(l) for l in open(RAW_DIR / f"{s}.jsonl", encoding="utf-8")] for s in SPLITS}
    held_out = {r["imdb_id"] for s in ("val", "test") for r in rows[s]}
    tok = load_tokenizer()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = {"min_scenes": MIN_SCENES, "max_words": MAX_WORDS, "fragment_rate_max": FRAG_MAX, "prev_tail_words": PREV_TAIL_WORDS,
             "tokenizer": TOKENIZER_REPO if tok else None, "splits": {}}

    with open(OUT_DIR / "films.jsonl", "w", encoding="utf-8") as ffilms:
        for split in SPLITS:
            seen, removed, conv = set(), Counter(), Counter()
            scene_rows = []
            for r in rows[split]:
                if split == "train" and r["imdb_id"] in held_out:
                    removed["overlap_with_val_or_test"] += 1
                    continue
                if r["imdb_id"] in seen:
                    removed["duplicate_imdb_id"] += 1
                    continue
                seen.add(r["imdb_id"])
                f = flags_df.loc[r["imdb_id"]] if r["imdb_id"] in flags_df.index else None
                flags = {"acclaimed": bool(f is not None and f["acclaimed"]),
                         "oscar_craft": bool(f is not None and f["oscar_craft"]),
                         "imdb_high": bool(f is not None and f["imdb_high"])}
                film, srows, counts = film_rows(r, split, flags)
                if film["n_master_scenes"] < MIN_SCENES:
                    removed["under_min_scenes"] += 1
                    continue
                film["fragment_rate"] = round(fragment_rate([x["target"] for x in srows if x["keep"]]), 4)
                if film["fragment_rate"] >= FRAG_MAX:
                    removed["cut_or_non_english_text"] += 1
                    continue
                conv.update(counts)
                ffilms.write(json.dumps(film) + "\n")
                scene_rows += srows
            df = pd.DataFrame(scene_rows)
            if tok is not None:
                df["n_tokens"] = [len(e.ids) for e in tok.encode_batch(df["target"].tolist())]
            df.to_parquet(OUT_DIR / f"{split}_scenes.parquet", index=False)
            stats["splits"][split] = split_stats(df, removed, conv)
            k = stats["splits"][split]
            print(f"{split:5s}: {k['films']} films ({k['acclaimed_films']} acclaimed), "
                  f"{k['targets']} targets ({k['acclaimed_targets']} acclaimed)")
    STATS.write_text(json.dumps(stats, indent=2))
    return stats


def _pct(x, qs=(10, 50, 90, 99)) -> dict:
    x = np.asarray(x)
    return {f"p{q}": int(np.percentile(x, q)) for q in qs} | {"max": int(x.max())} if len(x) else {}


def split_stats(df: pd.DataFrame, removed: Counter, conv: Counter) -> dict:
    kept = df[df["keep"]]
    films = df.drop_duplicates("imdb_id")
    s = {"films": int(len(films)), "acclaimed_films": int(films["acclaimed"].sum()),
         "oscar_craft_films": int(films["oscar_craft"].sum()),
         "films_removed": dict(removed), "conversion": dict(conv),
         "scenes": int(len(df)), "targets": int(len(kept)),
         "acclaimed_targets": int(kept["acclaimed"].sum()),
         "dropped": df["drop_reason"].value_counts().to_dict(),
         "roundtrip_ok_rate": round(float(kept["roundtrip_ok"].mean()), 5),
         "words_per_target": _pct(kept["n_words"])}
    if "n_tokens" in df:
        s["tokens_per_target"] = _pct(kept["n_tokens"])
        s["target_tokens_total"] = int(kept["n_tokens"].sum())
        s["acclaimed_target_tokens_total"] = int(kept.loc[kept["acclaimed"], "n_tokens"].sum())
    return s


def main():
    build_dataset()


if __name__ == "__main__":
    main()
