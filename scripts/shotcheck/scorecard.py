"""
Scorecard for shot-scale graders: the metrics and the prediction files every model is scored from.

Metric rationale: CineScale's classes are imbalanced per director (Scorsese is mostly medium
close-ups, Tarr mostly foreground and close-ups), so accuracy rewards a model that leans on the
big classes. Macro-F1 weighs every class equally and is the headline number (NLP I, RecSys).
Accuracy, per-class F1 and the confusion matrix are reported next to it. Everything is reported
twice: on the 5 MovieShots classes and on the 3 coarse classes the breakdown stage plans with.

Same-n rule: every model's predictions are stored as a CSV of (path, pred) and must cover the
test split row for row before they are scored. A partial run cannot slip into the table.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from scripts.shotcheck.labels import SCALE3, SCALE5, UNPARSED, scale5_to_scale3
from scripts.shotcheck.make_dataset import OUT_DIR

PRED_DIR = OUT_DIR / "predictions"


def score_labels(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    """accuracy, macro_f1, per_class_f1, confusion (rows true, columns predicted, in `labels` order).

    Macro-F1 averages over the classes that occur in y_true or y_pred. A class that is neither
    in the data nor predicted has no F1 (None) and does not pull the average down; this matters
    for small hand-labeled sets where a class can be absent.
    A prediction outside `labels` (UNPARSED) is a miss for its true class and is left out of the
    confusion matrix; it is counted in n_unparsed.
    """
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    seen = set(y_true) | set(y_pred)
    f1 = {c: (round(float(f), 4) if c in seen else None) for c, f in zip(labels, per_class)}
    present = [float(f) for c, f in zip(labels, per_class) if c in seen]
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(sum(present) / len(present), 4) if present else 0.0,
        "per_class_f1": f1,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": list(labels),
        "n_unparsed": int(sum(p not in labels for p in y_pred)),
    }


def score(y_true5: list[str], y_pred5: list[str]) -> dict:
    """Both views: the 5 training classes and the 3 coarse classes."""
    y_true3 = [scale5_to_scale3(y) for y in y_true5]
    y_pred3 = [scale5_to_scale3(y) for y in y_pred5]
    return {"scale5": score_labels(list(y_true5), list(y_pred5), SCALE5),
            "scale3": score_labels(y_true3, y_pred3, SCALE3)}


# --- prediction files -----------------------------------------------------------------------

def write_predictions(name: str, test: pd.DataFrame, preds: list[str], meta: dict,
                      pred_dir: str | Path = PRED_DIR, split: str = "test") -> Path:
    """Save one model's predictions on a split as {name}_{split}.csv plus .json (params, timing)."""
    if len(preds) != len(test):
        raise ValueError(f"{name}: {len(preds)} predictions for {len(test)} {split} frames")
    pred_dir = Path(pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"path": test["path"].values, "pred": list(preds)}).to_csv(
        pred_dir / f"{name}_{split}.csv", index=False)
    (pred_dir / f"{name}_{split}.json").write_text(json.dumps(meta, indent=2))
    return pred_dir / f"{name}_{split}.csv"


def check_alignment(test: pd.DataFrame, preds: pd.DataFrame, name: str = "model", split: str = "test") -> None:
    """Raise unless preds covers the split row for row (same n, same frames, same order)."""
    if len(preds) != len(test):
        raise ValueError(f"{name}: {len(preds)} predictions but the {split} split has {len(test)} frames")
    if list(preds["path"]) != list(test["path"]):
        raise ValueError(f"{name}: prediction rows do not match the {split} split frames")


def read_predictions(name: str, test: pd.DataFrame, pred_dir: str | Path = PRED_DIR, split: str = "test"):
    """(preds, meta) for a model on a split, or None if it has no prediction file. Checks alignment."""
    csv = Path(pred_dir) / f"{name}_{split}.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv, keep_default_na=False)
    check_alignment(test, df, name, split)
    meta_path = csv.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return [str(p) if p in SCALE5 else UNPARSED for p in df["pred"]], meta


def file_sha256(path: str | Path) -> str:
    """sha256 of a file (checkpoints), read in 1 MB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
