"""
Writer stage: the evaluation cards and scene generation, shared by the bake-off and the test comparison.

Evaluation cards: one scene each, from acclaimed films, written from the same context the model trains
on (system prompt, story header, the end of the scene before, the card). Only scenes with a scene
before them, at most PER_FILM per film so long films cannot dominate, stratified by the card's length
bucket, seeded. Every tier and both fine-tuned arms write for the same cards: same split, same n.

Decoding: sampling at temperature 0.7, top-p 0.9 (greedy decoding loops on long creative text), seeded
per batch. Prompts are sorted by length and left-padded; batched output was checked to equal
one-at-a-time output on a tiny Qwen3.5 (2026-12-10) and is checked again on the GPU (batch_check).
MAX_NEW_TOKENS covers the val p99 scene (1,424 tokens); scenes that hit it are counted.
"""

import json

import numpy as np
import pandas as pd
import torch

from scripts.writer.chat_data import prompt_text
from scripts.writer.pack import render_pack

MAX_NEW_TOKENS = 1536
SAMPLING = {"do_sample": True, "temperature": 0.7, "top_p": 0.9}
PER_FILM = 5


# --- cards ----------------------------------------------------------------------------------

def eval_cards(source, n: int, seed: int = 0, per_film: int = PER_FILM) -> pd.DataFrame:
    """n seeded scenes from acclaimed films with a previous scene, <= per_film per film, stratified
    by the card's length bucket (short / medium / long) in proportion to the pool."""
    s = source.scenes.reset_index()
    films = {i for i, f in source.films.items() if f.get("acclaimed")}
    pool = s[s["keep"] & s["imdb_id"].isin(films) & (s["scene_idx"] > 0)].copy()
    pool["bucket"] = [json.loads(c)["length"] for c in pool["card"]]
    pool = pool.sample(frac=1.0, random_state=seed)
    pool = pool.groupby("imdb_id", group_keys=False).head(per_film)
    shares = pool["bucket"].value_counts(normalize=True)
    want = (shares * n).round().astype(int)
    want.iloc[0] += n - want.sum()                       # rounding remainder to the largest bucket
    parts = [pool[pool["bucket"] == b].head(k) for b, k in want.items()]
    out = pd.concat(parts).sort_values(["imdb_id", "scene_idx"]).reset_index(drop=True)
    if len(out) != n:
        raise ValueError(f"asked for {n} cards, the pool gave {len(out)}")
    return out


def card_messages(source, row) -> list[dict]:
    """[system, user, assistant=real scene] for one card, rendered exactly like a training pack."""
    film = source.films[row["imdb_id"]]
    scene = source.scenes.loc[[(row["imdb_id"], int(row["scene_idx"]))]].reset_index()
    genres = source.genres.get(row["imdb_id"], {}).get("coarse", [])
    return render_pack(film, genres, scene, prev_tail=scene.iloc[0]["prev_tail"])


# --- generation -----------------------------------------------------------------------------

def _eos_ids(model, tokenizer) -> set[int]:
    eos = model.generation_config.eos_token_id
    ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) if eos is not None else set()
    return ids | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set())


@torch.no_grad()
def generate(model, tokenizer, prompts: list[str], max_new_tokens: int = MAX_NEW_TOKENS, batch_size: int = 8,
             seed: int = 0, sampling: dict | None = None) -> list[dict]:
    """One {"text", "new_tokens", "hit_limit"} per prompt, in the input order."""
    sampling = SAMPLING if sampling is None else sampling
    was_training = model.training
    model.eval()
    tokenizer.padding_side = "left"
    eos = _eos_ids(model, tokenizer)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else min(eos)
    device = model.get_input_embeddings().weight.device
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[dict | None] = [None] * len(prompts)
    for b, start in enumerate(range(0, len(order), batch_size)):
        idx = order[start:start + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(device)
        torch.manual_seed(seed + b)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=pad, use_cache=True, **sampling)
        for i, row in zip(idx, gen[:, enc["input_ids"].shape[1]:].tolist()):
            stop = next((k for k, t in enumerate(row) if t in eos), None)
            ids = row if stop is None else row[:stop]
            out[i] = {"text": tokenizer.decode(ids, skip_special_tokens=True).strip(),
                      "new_tokens": len(ids), "hit_limit": stop is None}
    if was_training:
        model.train()
    return out


def batch_check(model, tokenizer, prompts: list[str], new_tokens: int = 48) -> bool:
    """Greedy output of prompts[0] alone equals its output inside a left-padded batch with the others."""
    greedy = {"do_sample": False}
    alone = generate(model, tokenizer, prompts[:1], new_tokens, batch_size=1, sampling=greedy)[0]["text"]
    batched = generate(model, tokenizer, prompts, new_tokens, batch_size=len(prompts), sampling=greedy)[0]["text"]
    return alone == batched


def prompts_for(tokenizer, source, cards: pd.DataFrame, extra=None) -> tuple[list[str], list[str], list[dict]]:
    """(prompts, real scenes, card dicts). extra(messages, row) may rewrite the messages (retrieval tier)."""
    prompts, reals, card_dicts = [], [], []
    for _, row in cards.iterrows():
        msgs = card_messages(source, row)
        real = msgs[-1]["content"]
        msgs = msgs[:-1]
        if extra is not None:
            msgs = extra(msgs, row)
        prompts.append(prompt_text(tokenizer, msgs))
        reals.append(real)
        card_dicts.append(json.loads(row["card"]))
    return prompts, reals, card_dicts


def summarize_lengths(results: list[dict]) -> dict:
    n = np.array([r["new_tokens"] for r in results])
    return {"new_tokens_p50": int(np.median(n)), "new_tokens_p95": int(np.percentile(n, 95)),
            "hit_limit": int(sum(r["hit_limit"] for r in results))}
