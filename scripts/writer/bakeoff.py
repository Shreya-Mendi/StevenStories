"""
Writer stage, step 1: base-model bake-off on val, zero-shot, before any training.

Candidates (Apache 2.0, sizes and licenses from the Hub API, 2026-12-10):
  qwen3.5-9b    Qwen/Qwen3.5-9B         9.7B   bf16 (LoRA later)
  gemma4-12b    google/gemma-4-12B-it   12.0B  bf16 (LoRA later)
  qwen3.6-27b   Qwen/Qwen3.6-27B        27.8B  4-bit NF4 (QLoRA later): 27.8B x 2 bytes = 56 GB in bf16
                                               does not fit the 40 GB A100, so it is scored the way it
                                               would be trained
All three get the same seeded val sample:
  - NLL per scene word on N_PACKS acclaimed val packs: how much each model already expects acclaimed
    screenplay writing. Per word, so tokenizers of different sizes compare. Forward passes only.
  - format validity and card fidelity of N_CARDS generated val scenes
  - whether a left-padded batch generates exactly what one prompt alone does (batch_check)
  - load time, generation speed
Pick: lowest NLL per word among models with format validity >= FORMAT_MIN. If none reaches it, the
lowest NLL wins and the result says so (fine-tuning is what teaches the format).
"""

import json
import time
from pathlib import Path

import numpy as np

from scripts.writer.generate import batch_check, eval_cards, generate, prompts_for, summarize_lengths
from scripts.writer.score import card_fidelity, format_validity
from scripts.writer.train_lora import TrainConfig, encode_packs, evaluate_nll, load_model

CANDIDATES = {
    "qwen3.5-9b": {"model_id": "Qwen/Qwen3.5-9B", "quant4": False},
    "gemma4-12b": {"model_id": "google/gemma-4-12B-it", "quant4": False},
    "qwen3.6-27b": {"model_id": "Qwen/Qwen3.6-27B", "quant4": True},
}
N_PACKS, N_CARDS, FORMAT_MIN, SEED = 300, 60, 0.80, 0
# Download size in GB (safetensors on the Hub, measured 2026-12-10; bf16 files even when loaded in 4-bit).
SIZE_GB = {"qwen3.5-9b": 19.3, "gemma4-12b": 24.0, "qwen3.6-27b": 55.6}


def val_packs(source, n: int = N_PACKS, seed: int = SEED):
    """n seeded packs from acclaimed val films (1,489 exist)."""
    return source.packs[source.packs["acclaimed"]].sample(n, random_state=seed).reset_index(drop=True)


def score_candidate(key: str, source, out_dir: Path, log=print, loader=None, tokenizer_loader=None,
                    n_packs: int = N_PACKS, n_cards: int = N_CARDS, batch_size: int = 8,
                    max_new_tokens: int | None = None) -> dict:
    """Load one candidate, score it, save its generated scenes next to the real ones, free nothing
    (the caller frees the GPU). loader / tokenizer_loader are swapped for tiny models in tests."""
    spec = CANDIDATES[key]
    cfg = TrainConfig(quant4=spec["quant4"])
    t0 = time.time()
    if tokenizer_loader is None:
        from transformers import AutoTokenizer
        tokenizer_loader = AutoTokenizer.from_pretrained
    tok = tokenizer_loader(spec["model_id"])
    model, info = (loader or load_model)(spec["model_id"], cfg)
    load_s = time.time() - t0
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    t1 = time.time()
    enc = encode_packs(tok, source, val_packs(source, n_packs), cfg.max_len)
    nll = evaluate_nll(model, enc, pad)
    nll_s = time.time() - t1
    log(f"{key}: NLL/word {nll['nll_per_word']} on {nll['n_packs']} val packs ({nll_s / 60:.1f} min)")

    cards = eval_cards(source, n_cards, SEED)
    prompts, reals, card_dicts = prompts_for(tok, source, cards)
    same = batch_check(model, tok, prompts[:4])
    t2 = time.time()
    gens = generate(model, tok, prompts, batch_size=batch_size, seed=SEED,
                    **({"max_new_tokens": max_new_tokens} if max_new_tokens else {}))
    gen_s = time.time() - t2
    fmt = [format_validity(g["text"], c) for g, c in zip(gens, card_dicts)]
    fid = [card_fidelity(g["text"], c) for g, c in zip(gens, card_dicts)]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"bakeoff_{key}_val.jsonl", "w", encoding="utf-8") as f:
        for (_, row), g, c, real, v in zip(cards.iterrows(), gens, card_dicts, reals, fmt):
            f.write(json.dumps({"imdb_id": row["imdb_id"], "scene_idx": int(row["scene_idx"]), "card": c,
                                "generated": g["text"], "real": real, "valid": v["valid"],
                                "errors": v["errors"]}) + "\n")
    result = {
        "model_id": spec["model_id"], "quant4": spec["quant4"], "load": info,
        "nll": nll,
        "format_valid": round(float(np.mean([v["valid"] for v in fmt])), 4),
        "parses": round(float(np.mean([v["parses"] for v in fmt])), 4),
        "heading_match": round(float(np.mean([v["heading_match"] for v in fmt])), 4),
        "speakers_covered": round(float(np.mean([x["speakers_covered"] for x in fid])), 4),
        "length_match": round(float(np.mean([x["length_match"] for x in fid])), 4),
        "batch_matches_single": same, **summarize_lengths(gens),
        "n_cards": len(cards),
        "seconds": {"load": round(load_s, 1), "nll": round(nll_s, 1), "generate": round(gen_s, 1)},
        "new_tokens_per_second": round(sum(g["new_tokens"] for g in gens) / max(gen_s, 1e-9), 1),
    }
    log(f"{key}: format valid {result['format_valid']}, heading match {result['heading_match']}, "
        f"batch == single {same}, {result['hit_limit']} scenes hit the token limit")
    return result


def pick(results: dict) -> dict:
    eligible = [k for k, r in results.items() if r["format_valid"] >= FORMAT_MIN]
    pool = eligible or list(results)
    winner = min(pool, key=lambda k: (results[k]["nll"]["nll_per_word"], list(results).index(k)))
    return {"winner": winner, "model_id": results[winner]["model_id"], "quant4": results[winner]["quant4"],
            "met_format_bar": bool(eligible), "format_min": FORMAT_MIN,
            "table": {k: {"nll_per_word": r["nll"]["nll_per_word"], "format_valid": r["format_valid"]}
                      for k, r in results.items()}}
