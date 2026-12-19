"""
Writer stage, middle tier: retrieval of similar acclaimed scenes as in-context examples.

Each acclaimed train scene is indexed by its card text (heading, location, opening line, speakers'
count, length, film genres) with TF-IDF (sublinear tf, word 1-2 grams, English stop words removed).
For a new card the 3 nearest scenes by cosine similarity are shown to the model before the card, up to
MAX_EXAMPLE_WORDS words in total. This is the conditioned-without-training tier: the same base model as
the naive tier, with real acclaimed writing in its context instead of in its weights.
"""

import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

K = 3
MAX_EXAMPLE_WORDS = 900  # ~1,500 tokens of examples (inferred from ~1.6 tokens per word in the targets)


def card_text(card: dict, genres: list[str]) -> str:
    n = len(card["speakers"])
    talk = "silent" if n == 0 else "monologue" if n == 1 else "dialogue" if n == 2 else "group"
    return " ".join([card["heading"], card.get("location", ""), card.get("opening", ""), talk,
                     card["length"], *genres])


class CardIndex:
    def __init__(self, scenes: pd.DataFrame, genres: dict):
        """scenes: kept acclaimed train rows of {split}_scenes.parquet (imdb_id, card, target)."""
        self.scenes = scenes.reset_index(drop=True)
        texts = [card_text(json.loads(c), genres.get(i, {}).get("coarse", []))
                 for c, i in zip(self.scenes["card"], self.scenes["imdb_id"])]
        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, stop_words="english")
        self.matrix = self.vec.fit_transform(texts)

    def neighbors(self, card: dict, genres: list[str], k: int = K) -> list[int]:
        q = self.vec.transform([card_text(card, genres)])
        sims = (self.matrix @ q.T).toarray().ravel()
        return [int(i) for i in np.argsort(-sims, kind="stable")[:k]]

    def examples_block(self, card: dict, genres: list[str]) -> str:
        parts, used = [], 0
        for i in self.neighbors(card, genres):
            words = self.scenes.at[i, "target"].split()
            take = words[: max(0, MAX_EXAMPLE_WORDS - used)]
            if not take:
                break
            used += len(take)
            body = self.scenes.at[i, "target"] if len(take) == len(words) else " ".join(take) + " ..."
            parts.append(f"EXAMPLE {len(parts) + 1}:\n{body.strip()}")
        return ("EXAMPLE SCENES FROM ACCLAIMED SCREENPLAYS (for craft and format only; do not copy them):\n\n"
                + "\n\n".join(parts))


def with_examples(messages: list[dict], block: str) -> list[dict]:
    """Insert the examples into the last user turn, right before its scene card."""
    msgs = [dict(m) for m in messages]
    last = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    content = msgs[last]["content"]
    at = content.rfind("SCENE CARD")
    msgs[last]["content"] = (content[:at] + block + "\n\n" + content[at:]) if at >= 0 else (block + "\n\n" + content)
    return msgs
