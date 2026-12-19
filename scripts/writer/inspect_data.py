"""
Writer stage: look at the built dataset before any model touches it.

Prints 5 random acclaimed training examples exactly as a model will see them (card, previous-scene
tail, target scene), and writes data/outputs/writer_data_report.json with:
  - label-like distributions of the cards (INT/EXT, time of day, length, speakers, dialogue share)
  - how often targets carry camera directions (what the writer can learn about shots from real scripts)
  - tokens per training example and per epoch, for the acclaimed subset and for all train films,
    which sets how long fine-tuning takes
"""

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.breakdown.screenplay import _CAMERA_WORDS
from scripts.writer.make_dataset import OUT_DIR, load_tokenizer

REPORT = Path("data/outputs/writer_data_report.json")


def load(split: str) -> pd.DataFrame:
    df = pd.read_parquet(OUT_DIR / f"{split}_scenes.parquet")
    return df[df["keep"]].reset_index(drop=True)


def card_stats(df: pd.DataFrame) -> dict:
    cards = [json.loads(c) for c in df["card"]]
    n = len(cards)
    share = lambda c: {k: round(v / n, 4) for k, v in c.most_common()}
    return {"n": n,
            "int_ext": share(Counter(c["int_ext"] for c in cards)),
            "time_of_day": share(Counter(c["time_of_day"] or "none" for c in cards)),
            "length": share(Counter(c["length"] for c in cards)),
            "n_speakers": share(Counter(min(len(c["speakers"]), 5) for c in cards)),
            "no_dialogue": round(sum(c["dialogue_share"] == 0 for c in cards) / n, 4),
            "mean_dialogue_share": round(float(np.mean([c["dialogue_share"] for c in cards])), 4),
            "targets_with_camera_direction": round(float(np.mean(
                [bool(_CAMERA_WORDS.search(t)) for t in df["target"]])), 4)}


def token_budget(df: pd.DataFrame, films: dict, tok) -> dict:
    if tok is None or "n_tokens" not in df:
        return {}
    summ = {i: len(e.ids) for i, e in zip(films, tok.encode_batch([f["summary"] for f in films.values()]))}
    tail = np.array([len(e.ids) for e in tok.encode_batch(df["prev_tail"].tolist())])
    card = np.array([len(e.ids) for e in tok.encode_batch(df["card"].tolist())])
    per_ex = df["imdb_id"].map(summ).to_numpy() + card + tail + df["n_tokens"].to_numpy()
    return {"examples": int(len(df)), "summary_tokens_p50": int(np.median(list(summ.values()))),
            "card_tokens_p50": int(np.median(card)),
            "example_tokens_p50": int(np.median(per_ex)), "example_tokens_p99": int(np.percentile(per_ex, 99)),
            "tokens_per_epoch": int(per_ex.sum()), "target_tokens_per_epoch": int(df["n_tokens"].sum())}


def show(df: pd.DataFrame, films: dict, k: int = 5, seed: int = 0):
    rng = random.Random(seed)
    for i in rng.sample(range(len(df)), k):
        r = df.iloc[i]
        print("=" * 100)
        print(f"{r['film']}  scene {r['scene_idx']}/{r['n_scenes']}  ({r['n_words']} words)")
        print("CARD:", json.dumps(json.loads(r["card"]), indent=None)[:700])
        print("PREVIOUS SCENE TAIL:\n" + ("\n".join(r["prev_tail"].split("\n")[-6:]) or "(none)"))
        print("TARGET:\n" + r["target"][:1500])


def main():
    films = {json.loads(l)["imdb_id"]: json.loads(l) for l in open(OUT_DIR / "films.jsonl")}
    tok = load_tokenizer()
    report = {}
    for split in ("train", "val", "test"):
        df = load(split)
        acc = df[df["acclaimed"]]
        report[split] = {"all": card_stats(df), "acclaimed": card_stats(acc)}
        if split == "train":
            report[split]["budget_all"] = token_budget(df, films, tok)
            report[split]["budget_acclaimed"] = token_budget(acc, films, tok)
    REPORT.write_text(json.dumps(report, indent=2))
    show(load("train").query("acclaimed"), films)
    print(json.dumps({k: report["train"][k] for k in ("budget_all", "budget_acclaimed")}, indent=1))


if __name__ == "__main__":
    main()
