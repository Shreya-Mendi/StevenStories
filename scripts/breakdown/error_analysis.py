"""
Breakdown stage: find the specific mispredictions to read (the rubric asks for 5 per stage, each with
a cause and a mitigation).

For a model with predictions on the test split, collects the most confident mistakes of each kind:
  - boundary false positives: a new scene predicted where the screenplay continues
  - boundary false negatives: a real scene change the model missed
  - INT/EXT and DAY/NIGHT confusions, shot-scale confusions
with the surrounding units, so the cause can be read off the text instead of guessed. Confidence comes
from the classical model's probabilities (re-scored from models/breakdown_classical.joblib).

Writes data/outputs/breakdown_error_candidates_{model}.json. Picking the 5 and writing cause and
mitigation is the analysis itself, done by reading these.
"""

import json
import sys

import joblib
import numpy as np
import pandas as pd

from scripts.breakdown.build_features import load_scenes, load_units
from scripts.breakdown.train_classical import MODEL_PATH, boundary_features
from scripts.breakdown.train_naive import PREDS
from src.almighty.runlog import OUTPUTS

PER_KIND = 8


def _context(units: pd.DataFrame, row: int, before: int = 2, after: int = 1) -> list[str]:
    film, i = units.at[row, "film"], units.at[row, "i"]
    window = units[(units["film"] == film) & (units["i"].between(i - before, i + after))]
    return [("> " if r == row else "  ") + t[:200] for r, t in zip(window.index, window["text"])]


def boundary_candidates(units: pd.DataFrame, pred: np.ndarray, proba: np.ndarray) -> dict:
    gold = units["boundary"].to_numpy()
    cand = units["i"].to_numpy() > 0
    out = {}
    for kind, mask, order in [("false_positive", cand & (pred == 1) & (gold == 0), -proba),
                              ("false_negative", cand & (pred == 0) & (gold == 1), proba)]:
        rows = np.flatnonzero(mask)
        rows = rows[np.argsort(order[rows])][:PER_KIND]
        out[kind] = [{"film": units.at[r, "film"], "i": int(units.at[r, "i"]), "p_boundary": round(float(proba[r]), 3),
                      "context": _context(units, r)} for r in rows]
    return out


def label_candidates(gold: pd.Series, pred: pd.Series, texts: pd.Series, meta: pd.DataFrame) -> list[dict]:
    wrong = gold.notna() & (gold != pred)
    pairs = (gold[wrong] + " -> " + pred[wrong]).value_counts()
    out = []
    for pair in pairs.index[:3]:
        idx = wrong[wrong].index[(gold[wrong] + " -> " + pred[wrong]) == pair][:3]
        out.append({"confusion": pair, "count": int(pairs[pair]),
                    "examples": [{**meta.loc[k].to_dict(), "text": texts[k][:300]} for k in idx]})
    return out


def main(model: str = "classical", split: str = "test"):
    u, s = load_units(split), load_scenes(split)
    pu = pd.read_parquet(PREDS / f"{model}_{split}_units.parquet")
    ps = pd.read_parquet(PREDS / f"{model}_{split}_scenes.parquet")
    clf = joblib.load(MODEL_PATH)["boundary"]
    proba = clf["clf"].predict_proba(boundary_features(u, clf["vec"], clf.get("structure", True)))[:, 1]
    action = u["kind"] == "action"
    report = {
        "model": model, "split": split,
        "boundary": boundary_candidates(u, pu["boundary"].to_numpy(), proba),
        "int_ext": label_candidates(s["int_ext"], ps["int_ext"], s["text"], s[["film", "scene"]]),
        "time_of_day": label_candidates(s["tod"], ps["tod"], s["text"], s[["film", "scene"]]),
        "shot": label_candidates(u.loc[action, "shot"], pu.loc[action, "shot"], u.loc[action, "text"],
                                 u.loc[action, ["film", "i"]]),
    }
    path = OUTPUTS / f"breakdown_error_candidates_{model}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    for kind in ("false_positive", "false_negative"):
        print(f"\n=== boundary {kind} (most confident) ===")
        for c in report["boundary"][kind][:4]:
            print(f"{c['film']} unit {c['i']} p={c['p_boundary']}")
            print("\n".join(c["context"]))
    for task in ("int_ext", "time_of_day", "shot"):
        print(f"\n=== {task}: top confusions ===")
        for c in report[task]:
            print(f"{c['confusion']}: {c['count']}")
    print(f"\n-> {path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
