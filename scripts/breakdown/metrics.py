"""
Breakdown metrics, shared by every model so all three are scored the same way.

Boundary: precision / recall / F1 over candidate units (every unit except a film's first, which is
always a boundary), exact and with a +-1 unit tolerance. Tolerant matching is one-to-one: each true
boundary can absorb at most one prediction, so predicting every unit near a boundary is not rewarded.
Labels (INT/EXT, DAY/NIGHT, shot): macro-F1, because the classes are imbalanced (INT 61%,
INT/EXT 1.7%; close shots outnumber wide ~7 to 1).
"""

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def _prf(tp: int, n_pred: int, n_true: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_true if n_true else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": int(tp), "n_pred": int(n_pred), "n_true": int(n_true)}


def boundary_scores(films_true: list[np.ndarray], films_pred: list[np.ndarray], tolerance: int = 1) -> dict:
    """Exact and tolerant boundary P/R/F1. Each array is one film's 0/1 boundary labels per unit.

    Unit 0 of every film is excluded (always a boundary, so it would inflate every model equally).
    """
    tp_exact = tp_tol = n_pred = n_true = 0
    for t, p in zip(films_true, films_pred):
        t, p = np.asarray(t)[1:].astype(bool), np.asarray(p)[1:].astype(bool)
        n_true += int(t.sum())
        n_pred += int(p.sum())
        tp_exact += int((t & p).sum())
        unused = set(np.flatnonzero(t).tolist())
        offsets = [0] + [s * d for d in range(1, tolerance + 1) for s in (-1, 1)]
        for j in np.flatnonzero(p).tolist():
            # Closest unused true boundary within tolerance (earlier one wins a tie).
            for off in offsets:
                if j + off in unused:
                    unused.discard(j + off)
                    tp_tol += 1
                    break
    return {"exact": _prf(tp_exact, n_pred, n_true), f"within_{tolerance}": _prf(tp_tol, n_pred, n_true)}


def label_scores(y_true, y_pred, labels: list[str]) -> dict:
    """Macro-F1, per-class F1, accuracy and confusion matrix, skipping rows with no gold label."""
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if t is not None and t == t]
    t = [a for a, _ in pairs]
    p = [b if b is not None else "__none__" for _, b in pairs]
    per_class = f1_score(t, p, labels=labels, average=None, zero_division=0)
    return {
        "n": len(t),
        "macro_f1": round(float(f1_score(t, p, labels=labels, average="macro", zero_division=0)), 4),
        "accuracy": round(float(np.mean([a == b for a, b in zip(t, p)])), 4) if t else 0.0,
        "per_class_f1": {lab: round(float(v), 4) for lab, v in zip(labels, per_class)},
        "confusion": {"labels": labels, "matrix": confusion_matrix(t, p, labels=labels).tolist()},
    }
