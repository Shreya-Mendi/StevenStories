"""
Writer stage: the real-or-generated judge, the headline test metric.

For one scene card the judge sees two scenes, the real one from the acclaimed film and a generated one,
and is asked which a professional screenwriter wrote. Each card is judged twice with the order swapped,
so a judge that always says "A" scores exactly 50%. Fool rate = 1 - judge accuracy; 50% means the judge
cannot tell the tier's scenes from the real ones.

The answer is read from the judge's next-token logits for "A" vs "B", never parsed from generated text
(ShotVL lost 66 of 485 answers to parsing, 2026-12-10). Both scenes are cut to the same word cap, so
length alone cannot give the real one away when it is long.

The judge is a model from the OTHER family than the writer (Gemma 4 31B for a Qwen writer, Qwen3.6-27B
for a Gemma writer), loaded in 4-bit NF4 to fit the 40 GB A100 next to nothing else; it never wrote any
of the scenes. Instrument check before its numbers are used: on val it must pick the real scene over the
naive tier in at least INSTRUMENT_MIN of trials in EACH order. If it cannot tell zero-shot output from
acclaimed screenplays, its fool rates mean nothing and are not reported.
"""

import numpy as np
import torch

from scripts.writer.chat_data import prompt_text
from scripts.writer.pack import render_card

JUDGES = {"qwen": "google/gemma-4-31B-it", "gemma": "Qwen/Qwen3.6-27B"}
INSTRUMENT_MIN = 0.70
MAX_SCENE_WORDS = 600

INSTRUCTIONS = ("You are an experienced script reader. Below is a scene card from a film and two versions of "
                "that scene. One was written by the film's professional screenwriter; the other was written "
                "by a language model. Read both and decide which one the professional wrote. Judge the "
                "writing itself: specificity, subtext, voice, economy. Answer with one letter, A or B.")


def judge_for(writer_model_id: str) -> str:
    """A judge from the other model family than the writer."""
    return JUDGES["gemma" if "gemma" in writer_model_id.lower() else "qwen"]


def _cut(text: str, words: int = MAX_SCENE_WORDS) -> str:
    w = text.split()
    return text.strip() if len(w) <= words else " ".join(w[:words]) + " ..."


def judge_messages(card: dict, first: str, second: str) -> list[dict]:
    body = (f"{render_card(card)}\n\n=== SCENE A ===\n{_cut(first)}\n\n=== SCENE B ===\n{_cut(second)}\n\n"
            "Which scene did the professional screenwriter write? Answer A or B.")
    return [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": body}]


def letter_ids(tokenizer) -> tuple[int, int]:
    ids = [tokenizer.encode(x, add_special_tokens=False) for x in ("A", "B")]
    if any(len(i) != 1 for i in ids):
        raise ValueError(f"'A' / 'B' are not single tokens for this judge: {ids}")
    return ids[0][0], ids[1][0]


@torch.no_grad()
def judge_pairs(model, tokenizer, cards: list[dict], reals: list[str], generated: list[str],
                batch_size: int = 4) -> list[dict]:
    """Two trials per card (real first, then real second). One record per trial."""
    a_id, b_id = letter_ids(tokenizer)
    tokenizer.padding_side = "left"
    device = model.get_input_embeddings().weight.device
    trials = []
    for i, (card, real, gen) in enumerate(zip(cards, reals, generated)):
        trials.append({"card": i, "real_first": True, "prompt": prompt_text(tokenizer, judge_messages(card, real, gen))})
        trials.append({"card": i, "real_first": False, "prompt": prompt_text(tokenizer, judge_messages(card, gen, real))})
    model.eval()
    for start in range(0, len(trials), batch_size):
        chunk = trials[start:start + batch_size]
        enc = tokenizer([t["prompt"] for t in chunk], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(device)
        # Left padding: the last position is every row's next token. logits_to_keep=1 computes only that
        # position (full logits for 4 x 2,500 tokens x a 262k vocab would be ~5 GB).
        logits = model(**enc, logits_to_keep=1).logits[:, -1].float()
        for t, row in zip(chunk, logits):
            margin = float(row[a_id] - row[b_id])          # > 0: the judge prefers A
            t["says_a"] = margin > 0
            t["picked_real"] = t["says_a"] == t["real_first"]
            t["margin"] = round(margin, 4)
    for t in trials:
        del t["prompt"]
    return trials


def summarize(trials: list[dict]) -> dict:
    def acc(rows):
        return round(float(np.mean([t["picked_real"] for t in rows])), 4) if rows else None
    first = [t for t in trials if t["real_first"]]
    second = [t for t in trials if not t["real_first"]]
    accuracy = acc(trials)
    return {"judge_accuracy": accuracy, "fool_rate": round(1 - accuracy, 4),
            "accuracy_real_first": acc(first), "accuracy_real_second": acc(second),
            "says_a_share": round(float(np.mean([t["says_a"] for t in trials])), 4),
            "n_cards": len(first), "n_trials": len(trials)}


def instrument_ok(summary: dict) -> bool:
    return min(summary["accuracy_real_first"], summary["accuracy_real_second"]) >= INSTRUMENT_MIN
