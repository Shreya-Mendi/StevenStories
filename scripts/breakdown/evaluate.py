"""
Breakdown stage: score every model that has predictions on the SAME split, same films, same n.

Reads data/processed/breakdown/preds/{model}_{split}_{units|scenes}.parquet for naive, classical
and deep_learning (whichever exist), writes data/outputs/breakdown_{model}_{split}.json through
runlog, and data/outputs/breakdown_comparison_{split}.json with the headline numbers side by side.
"""

import json
import sys

from scripts.breakdown.build_features import load_scenes, load_units
from scripts.breakdown.metrics import boundary_scores, label_scores
from scripts.breakdown.train_classical import INT_EXT, SHOTS, TOD, _per_film
from scripts.breakdown.train_naive import PREDS
from src.almighty.runlog import OUTPUTS, save_results

MODELS = ["naive", "naive_structure", "classical", "classical_text_only", "deep_learning"]
CODE = {
    "naive": ["scripts/breakdown/train_naive.py"],
    "naive_structure": ["scripts/breakdown/train_naive.py"],
    "classical": ["scripts/breakdown/train_classical.py"],
    "classical_text_only": ["scripts/breakdown/train_classical.py"],
    "deep_learning": ["scripts/breakdown/train_deep_learning.py"],
}
SHARED_CODE = ["scripts/breakdown/screenplay.py", "scripts/breakdown/make_dataset.py",
               "scripts/breakdown/build_features.py", "scripts/breakdown/metrics.py",
               "scripts/breakdown/evaluate.py"]


def score(model: str, split: str) -> dict | None:
    up, sp_ = PREDS / f"{model}_{split}_units.parquet", PREDS / f"{model}_{split}_scenes.parquet"
    if not (up.exists() and sp_.exists()):
        return None
    import pandas as pd
    u, s = load_units(split), load_scenes(split)
    pu, ps = pd.read_parquet(up), pd.read_parquet(sp_)
    if not (pu[["film", "i"]].equals(u[["film", "i"]]) and ps[["film", "scene"]].equals(s[["film", "scene"]])):
        raise ValueError(f"{model} predictions are not aligned with the {split} split")
    action = u["kind"] == "action"
    return {
        "boundary": boundary_scores(_per_film(u, u["boundary"].to_numpy()), _per_film(u, pu["boundary"].to_numpy())),
        "int_ext": label_scores(s["int_ext"].tolist(), ps["int_ext"].tolist(), INT_EXT),
        "time_of_day": label_scores(s["tod"].tolist(), ps["tod"].tolist(), TOD),
        "shot": label_scores(u.loc[action, "shot"].tolist(), pu.loc[action, "shot"].tolist(), SHOTS),
    }, {"films": int(u["film"].nunique()), "units": len(u), "scenes": len(s),
        "shot_labeled_units": int(u["shot"].notna().sum())}


def discover(split: str) -> list[str]:
    """Known tiers first, then any other run (e.g. a deep learning sweep) with predictions on disk."""
    found = {p.name[: -len(f"_{split}_units.parquet")] for p in PREDS.glob(f"*_{split}_units.parquet")}
    return [m for m in MODELS if m in found] + sorted(found - set(MODELS))


def main(split: str = "test"):
    table = {}
    for model in discover(split):
        out = score(model, split)
        if out is None:
            continue
        metrics, n = out
        save_results(f"breakdown_{model}_{split}", stage="breakdown", model=model, split=split, n=n,
                     metrics=metrics, code_files=SHARED_CODE + CODE.get(model, CODE["deep_learning"]), seed=0)
        table[model] = {
            "boundary_f1_exact": metrics["boundary"]["exact"]["f1"],
            "boundary_f1_within_1": metrics["boundary"]["within_1"]["f1"],
            "int_ext_macro_f1": metrics["int_ext"]["macro_f1"],
            "time_of_day_macro_f1": metrics["time_of_day"]["macro_f1"],
            "shot_macro_f1": metrics["shot"]["macro_f1"],
            "n": n,
        }
    (OUTPUTS / f"breakdown_comparison_{split}.json").write_text(json.dumps(table, indent=2))
    cols = ["boundary_f1_exact", "boundary_f1_within_1", "int_ext_macro_f1", "time_of_day_macro_f1", "shot_macro_f1"]
    print(f"{'model':14s}" + "".join(f"{c:>24s}" for c in cols))
    for m, row in table.items():
        print(f"{m:14s}" + "".join(f"{row[c]:>24.4f}" for c in cols))
    return table


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test")
