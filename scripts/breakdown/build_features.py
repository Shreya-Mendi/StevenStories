"""
Breakdown stage: flatten the per-film JSONL into two tables every model reads.

  units  (one row per action or dialogue unit): film, i, text, kind, scene, boundary, shot
  scenes (one row per gold scene):              film, scene, text, n_units, int_ext, tod

Learned features (TF-IDF) are fit inside train_classical.py on train only, so nothing from val or
test leaks into a vocabulary.
"""

import json
from pathlib import Path

import pandas as pd

PROCESSED = Path("data/processed/breakdown")
SPLITS = ["train", "val", "test"]


def _tables(split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    units, scenes = [], []
    with open(PROCESSED / f"{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            film = json.loads(line)
            scene_text: dict[int, list[str]] = {}
            for i, u in enumerate(film["units"]):
                units.append((film["film"], i, u["text"], u["kind"], u["scene"], u["boundary"], u["shot"]))
                scene_text.setdefault(u["scene"], []).append(u["text"])
            for s, sc in enumerate(film["scenes"]):
                texts = scene_text.get(s, [])
                scenes.append((film["film"], s, " ".join(texts), len(texts), sc["int_ext"], sc["tod"]))
    u = pd.DataFrame(units, columns=["film", "i", "text", "kind", "scene", "boundary", "shot"])
    s = pd.DataFrame(scenes, columns=["film", "scene", "text", "n_units", "int_ext", "tod"])
    return u, s


def build(split: str) -> None:
    u, s = _tables(split)
    u.to_parquet(PROCESSED / f"{split}_units.parquet", index=False)
    s.to_parquet(PROCESSED / f"{split}_scenes.parquet", index=False)
    print(f"{split:5s}: {len(u):,} units, {len(s):,} scenes, {u['film'].nunique()} films")


def load_units(split: str) -> pd.DataFrame:
    p = PROCESSED / f"{split}_units.parquet"
    if not p.exists():
        build(split)
    return pd.read_parquet(p)


def load_scenes(split: str) -> pd.DataFrame:
    p = PROCESSED / f"{split}_scenes.parquet"
    if not p.exists():
        build(split)
    return pd.read_parquet(p)


def main():
    for split in SPLITS:
        build(split)


if __name__ == "__main__":
    main()
