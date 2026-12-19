"""
Writer stage: packed training examples (Shreya's pick, 2026-12-10, option A).

One example is a chat:
  system:    how to write (Fountain, follow the card, continue the story)
  user:      story header (genre, main characters, plot summary), the tail of the scene before the
             pack, then the first scene card
  assistant: that scene in Fountain
  user:      next scene card
  assistant: next scene ... up to PACK_SCENES scenes.
Loss falls on assistant turns only. Why packs: the 827-token summary is two thirds of a one-scene
example (data/outputs/writer_data_report.json); sharing it across 4 scenes cuts the context share, and
scene k+1 is written with the real scene k right above it, the same continuity the writer needs when
it writes a film scene by scene.

Packs never cross a dropped scene (the story would jump) and stop early above MAX_PACK_TOKENS.
Only an index is stored (film, scene_idx list, token counts); the text is rendered from films.jsonl
and {split}_scenes.parquet by render_pack, so the training code and this file cannot drift.
Writes data/processed/writer/{split}_packs.parquet and data/outputs/writer_pack_stats.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.writer.genres import film_genres
from scripts.writer.make_dataset import OUT_DIR, load_tokenizer

PACK_SCENES = 4
MAX_PACK_TOKENS = 4096
CAST_IN_HEADER = 8
MESSAGE_OVERHEAD_TOKENS = 5  # Qwen chat format: <|im_start|>role\n ... <|im_end|>\n
STATS = Path("data/outputs/writer_pack_stats.json")

SYSTEM = ("You are a screenwriter. Write each scene in Fountain screenplay format: the scene heading, "
          "action, character cues, parentheticals and dialogue. Follow the scene card, stay true to the "
          "story and the characters, and continue from the scene before it.")


def render_header(film: dict, genres: list[str]) -> str:
    cast = ", ".join(film.get("cast", [])[:CAST_IN_HEADER]) or "unknown"
    return (f"GENRE: {', '.join(genres) or 'unknown'}\n"
            f"MAIN CHARACTERS: {cast}\n"
            f"STORY:\n{film['summary'].strip()}")


def render_card(card: dict) -> str:
    lines = [f"SCENE CARD", f"Heading: {card['heading']}"]
    lines.append(f"Speaking: {', '.join(card['speakers']) or 'nobody'}")
    if card["also_present"]:
        lines.append(f"Also present: {', '.join(card['also_present'])}")
    if card["opening"]:
        lines.append(f"Opens with: {card['opening']}")
    lines.append(f"Length: {card['length']}, about {card['words']} words")
    return "\n".join(lines)


def render_pack(film: dict, genres: list[str], scenes: pd.DataFrame, prev_tail: str = "") -> list[dict]:
    """Chat messages for one pack. scenes: rows of {split}_scenes.parquet in story order."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for i, (_, s) in enumerate(scenes.iterrows()):
        card = render_card(json.loads(s["card"]))
        if i == 0:
            before = f"\n\nTHE SCENE BEFORE ENDS:\n{prev_tail}" if prev_tail else "\n\nThis is the first scene."
            card = f"{render_header(film, genres)}{before}\n\n{card}"
        msgs += [{"role": "user", "content": card}, {"role": "assistant", "content": s["target"]}]
    return msgs


def runs_of_kept(df: pd.DataFrame) -> list[list[int]]:
    """Row positions of consecutive kept scenes, one list per unbroken run inside a film."""
    runs, cur, last = [], [], None
    for pos, (film, idx, keep) in enumerate(zip(df["imdb_id"], df["scene_idx"], df["keep"])):
        if keep and cur and last == (film, idx - 1):
            cur.append(pos)
        else:
            if cur:
                runs.append(cur)
            cur = [pos] if keep else []
        last = (film, idx)
    if cur:
        runs.append(cur)
    return runs


def split_run(run: list[int], cost: list[int], header_cost: int) -> list[list[int]]:
    """Cut a run into packs of at most PACK_SCENES scenes and MAX_PACK_TOKENS tokens (>= 1 scene)."""
    packs, cur, total = [], [], header_cost
    for pos in run:
        if cur and (len(cur) == PACK_SCENES or total + cost[pos] > MAX_PACK_TOKENS):
            packs.append(cur)
            cur, total = [], header_cost
        cur.append(pos)
        total += cost[pos]
    if cur:
        packs.append(cur)
    return packs


def build_packs(split: str, films: dict, genres: dict, tok) -> pd.DataFrame:
    df = pd.read_parquet(OUT_DIR / f"{split}_scenes.parquet")
    df = df[df["imdb_id"].isin(films)].sort_values(["imdb_id", "scene_idx"]).reset_index(drop=True)
    enc = lambda xs: [len(e.ids) for e in tok.encode_batch(list(xs))]
    card_tok = enc(render_card(json.loads(c)) for c in df["card"])
    tail_tok = enc(df["prev_tail"])
    cost = [c + t + 2 * MESSAGE_OVERHEAD_TOKENS for c, t in zip(card_tok, df["n_tokens"])]
    header_tok = dict(zip(films, enc(render_header(f, genres.get(i, {}).get("coarse", [])) for i, f in films.items())))
    system_tok = len(tok.encode(SYSTEM).ids) + MESSAGE_OVERHEAD_TOKENS

    rows = []
    for run in runs_of_kept(df):
        imdb = df.at[run[0], "imdb_id"]
        for pack in split_run(run, cost, system_tok + header_tok[imdb]):
            first = pack[0]
            context = system_tok + header_tok[imdb] + tail_tok[first] + sum(card_tok[p] + MESSAGE_OVERHEAD_TOKENS for p in pack)
            target = sum(int(df.at[p, "n_tokens"]) + MESSAGE_OVERHEAD_TOKENS for p in pack)
            rows.append({"imdb_id": imdb, "film": df.at[first, "film"], "split": split,
                         "scene_idxs": [int(df.at[p, "scene_idx"]) for p in pack],
                         "genres": genres.get(imdb, {}).get("coarse", []),
                         "acclaimed": bool(df.at[first, "acclaimed"]), "oscar_craft": bool(df.at[first, "oscar_craft"]),
                         "tokens_context": int(context), "tokens_target": int(target),
                         "tokens_total": int(context + target)})
    return pd.DataFrame(rows)


def _summary(p: pd.DataFrame) -> dict:
    if p.empty:
        return {}
    return {"packs": int(len(p)), "scenes": int(p["scene_idxs"].str.len().sum()),
            "scenes_per_pack": {str(k): int(v) for k, v in p["scene_idxs"].str.len().value_counts().sort_index().items()},
            "tokens_per_pack_p50": int(p["tokens_total"].median()),
            "tokens_per_pack_p99": int(np.percentile(p["tokens_total"], 99)),
            "tokens_per_epoch": int(p["tokens_total"].sum()),
            "target_share": round(float(p["tokens_target"].sum() / p["tokens_total"].sum()), 4)}


def main():
    tok = load_tokenizer()
    if tok is None:
        raise RuntimeError("Qwen3 tokenizer not cached: packing needs real token counts")
    films = {}
    for line in open(OUT_DIR / "films.jsonl"):
        f = json.loads(line)
        films.setdefault(f["split"], {})[f["imdb_id"]] = f
    genres = film_genres()
    stats = {"pack_scenes": PACK_SCENES, "max_pack_tokens": MAX_PACK_TOKENS, "tokenizer": "Qwen/Qwen3-8B",
             "message_overhead_tokens_assumed": MESSAGE_OVERHEAD_TOKENS, "splits": {}}
    for split in ("train", "val", "test"):
        p = build_packs(split, films[split], genres, tok)
        p.to_parquet(OUT_DIR / f"{split}_packs.parquet", index=False)
        stats["splits"][split] = {"all": _summary(p), "acclaimed": _summary(p[p["acclaimed"]])}
        print(split, json.dumps(stats["splits"][split]["acclaimed"]))
    STATS.write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
