"""
Breakdown stage, NAIVE model: no learning beyond counting.

  boundary:  a new scene starts at an action line that opens with a time or place cue
             ("Later", "That night", "Meanwhile", "Outside", ...). The obvious hand rule.
  INT/EXT, DAY/NIGHT, shot: the majority class in train.

Writes predictions to data/processed/breakdown/preds/naive_{split}_{units|scenes}.parquet.
"""

import json
import re
from pathlib import Path

from scripts.breakdown.build_features import load_scenes, load_units

PREDS = Path("data/processed/breakdown/preds")
MODEL = Path("models/breakdown_naive.json")

CUES = re.compile(
    r"^(later|moments later|minutes later|hours later|that night|that evening|that afternoon"
    r"|the next (morning|day|night|evening)|next (morning|day)|the following (morning|day)"
    r"|meanwhile|elsewhere|outside|inside|morning|night|dawn|dusk|back at|at the|across town)\b",
    re.I,
)


def predict_boundary(text: str, kind: str) -> int:
    return int(kind == "action" and bool(CUES.match(text)))


def fit() -> dict:
    s, u = load_scenes("train"), load_units("train")
    model = {
        "int_ext": s["int_ext"].dropna().mode()[0],
        "tod": s["tod"].dropna().mode()[0],
        "shot": u["shot"].dropna().mode()[0],
    }
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    MODEL.write_text(json.dumps(model, indent=2))
    return model


def structure_boundary(units) -> list[int]:
    """Second naive rule, screenplay format only: an action line right after a dialogue line.

    96% of scene-opening units are action lines vs 27% of other units (test split), so this shows
    how much a model gets from format alone, before reading any words.
    """
    prev_kind = units["kind"].shift(1)
    return ((units["kind"] == "action") & (prev_kind == "dialogue")).astype(int).tolist()


def predict(model: dict, split: str) -> None:
    u, s = load_units(split), load_scenes(split)
    PREDS.mkdir(parents=True, exist_ok=True)
    sp = s[["film", "scene"]].copy()
    sp["int_ext"], sp["tod"] = model["int_ext"], model["tod"]
    rules = {
        "naive": [predict_boundary(t, k) for t, k in zip(u["text"], u["kind"])],
        "naive_structure": structure_boundary(u),
    }
    for name, boundary in rules.items():
        up = u[["film", "i"]].copy()
        up["boundary"] = boundary
        up.loc[u["i"] == 0, "boundary"] = 1
        up["shot"] = model["shot"]
        up.loc[u["kind"] != "action", "shot"] = None
        up.to_parquet(PREDS / f"{name}_{split}_units.parquet", index=False)
        sp.to_parquet(PREDS / f"{name}_{split}_scenes.parquet", index=False)


def main():
    model = fit()
    print("naive majority classes:", model)
    for split in ["val", "test"]:
        predict(model, split)


if __name__ == "__main__":
    main()
