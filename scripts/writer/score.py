"""
Writer stage: metrics. Rationale for each is in docs/writer_training_plan.md, Step 3.

  - nll_per_word: negative log-likelihood of the real scenes given the real context, summed over the
    scene tokens and divided by the scene's words. Per word, so tokenizers of different sizes compare.
  - format_validity: the scene parses as Fountain with no errors and its heading matches the card.
  - card_fidelity: card speakers that got a cue, heading match, length bucket match.
  - NGramIndex.copy_rate: share of a scene's 8-word sequences that appear verbatim in the training
    scenes (the ethics number: a writer trained on real screenplays must not regurgitate them).
"""

import hashlib
import re

import numpy as np
import torch

from scripts.writer.chat_data import IGNORE
from scripts.writer.fountain import cue_name, parse_fountain, scene_words

_WORD = re.compile(r"[a-z0-9']+")


# --- likelihood -----------------------------------------------------------------------------

@torch.no_grad()
def sequence_nll(model, batch: dict) -> torch.Tensor:
    """Summed NLL over labeled tokens, one value per row. Only labeled positions are taken out of the
    logits before the float32 cross-entropy, so a 150K-token vocabulary does not blow up memory."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    labels = batch["labels"][:, 1:]
    logits = logits[:, :-1]
    out = torch.zeros(labels.shape[0], dtype=torch.float32, device=logits.device)
    for r in range(labels.shape[0]):
        keep = labels[r] != IGNORE
        if keep.any():
            out[r] = torch.nn.functional.cross_entropy(logits[r][keep].float(), labels[r][keep], reduction="sum")
    return out


def words_in_targets(messages: list[dict]) -> int:
    return sum(len(m["content"].split()) for m in messages if m["role"] == "assistant")


# --- format and card ------------------------------------------------------------------------

def _norm_heading(h: str | None) -> str:
    return re.sub(r"\s+", " ", (h or "").lstrip(".").upper()).strip()


_THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.S)
_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n|\n?```\s*$")


def clean(text: str) -> str:
    """Remove a leading (empty) think block and a markdown code fence around the scene, the same for
    every tier. Anything else before the heading stays and counts as a format error."""
    return _FENCE.sub("", _THINK.sub("", text)).strip() + "\n"


def format_validity(text: str, card: dict) -> dict:
    p = parse_fountain(clean(text))
    heading_ok = _norm_heading(p["heading"]) == _norm_heading(card["heading"])
    return {"valid": not p["errors"] and heading_ok, "parses": not p["errors"],
            "heading_match": heading_ok, "errors": p["errors"]}


def card_fidelity(text: str, card: dict) -> dict:
    p = parse_fountain(clean(text))
    cues = {cue_name(t) for k, t in p["elements"] if k == "character"}
    want = card["speakers"]
    words, _ = scene_words(p["elements"])
    bucket = "short" if words < 60 else "medium" if words <= 250 else "long"
    return {"speakers_covered": (sum(s in cues for s in want) / len(want)) if want else 1.0,
            "heading_match": _norm_heading(p["heading"]) == _norm_heading(card["heading"]),
            "length_match": bucket == card["length"], "words": words}


# --- copying --------------------------------------------------------------------------------

def _ngram_hashes(text: str, n: int) -> np.ndarray:
    w = _WORD.findall(text.lower())
    if len(w) < n:
        return np.empty(0, dtype=np.int64)
    grams = (" ".join(w[i:i + n]).encode() for i in range(len(w) - n + 1))
    return np.fromiter((int.from_bytes(hashlib.blake2b(g, digest_size=8).digest(), "little", signed=True)
                        for g in grams), dtype=np.int64)


class NGramIndex:
    """Sorted unique hashes of every n-word sequence in a set of texts (stable hash, not Python's)."""

    def __init__(self, texts, n: int = 8):
        self.n = n
        parts = [_ngram_hashes(t, n) for t in texts]
        self.hashes = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)

    def copy_rate(self, text: str) -> float:
        h = _ngram_hashes(text, self.n)
        if not len(h):
            return 0.0
        return float(np.isin(h, self.hashes, assume_unique=False).mean())
