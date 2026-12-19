"""
Shotcheck classical model: HOG + HSV histogram features -> StandardScaler -> LinearSVC.

Why a linear SVM (CV I, Occam's razor): 1,748 features and tens of thousands of training frames is
the regime where a linear max-margin model is fast, and a kernel SVM would not fit in memory.
StandardScaler first, because HOG cells and histogram bins live on different scales and the SVM
penalty treats every weight the same. class_weight="balanced" reweights the loss by inverse class
frequency, so rare classes are not ignored.

C (inverse regularization strength) is tuned on val macro-F1 over {0.01, 0.1, 1, 10}. The model kept
is the one fit on train with the best C; val is used only to choose, test is not touched here.
Writes models/shotcheck_classical.joblib (git-ignored) and data/outputs/shotcheck_classical_tuning.json.
"""

import os
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from scripts.shotcheck.features import CACHE_DIR, FEATURE_CONFIG, split_features
from scripts.shotcheck.labels import SCALE5
from scripts.shotcheck.make_dataset import load_split
from scripts.shotcheck.scorecard import score
from src.almighty.runlog import ROOT, save_results

MODEL_PATH = ROOT / "models" / "shotcheck_classical.joblib"
# First sweep (2026-10-16, val macro-F1): C=0.01 0.402, 0.1 0.378, 1 0.354, and C=10 was stopped after
# 10+ min. Smaller C kept winning, so the grid brackets 0.01 from below.
C_GRID = [0.001, 0.003, 0.01, 0.03]
MAX_ITER = 5000
SEED = 0
CODE_FILES = ["scripts/shotcheck/labels.py", "scripts/shotcheck/make_dataset.py",
              "scripts/shotcheck/frames.py", "scripts/shotcheck/features.py",
              "scripts/shotcheck/scorecard.py", "scripts/shotcheck/train_classical.py"]


def build_pipeline(C: float, seed: int = SEED):
    return make_pipeline(StandardScaler(),
                         LinearSVC(C=C, class_weight="balanced", max_iter=MAX_ITER, random_state=seed))


def to_labels(class_ids) -> list[str]:
    return [SCALE5[int(i)] for i in class_ids]


def tune(X_train, y_train, X_val, y_val, grid=C_GRID, seed: int = SEED):
    """Fit one pipeline per C on train, score on val. Returns (best pipeline, best C, table)."""
    table, best = [], None
    for C in grid:
        t0 = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            pipe = build_pipeline(C, seed).fit(X_train, y_train)
        val = score(to_labels(y_val), to_labels(pipe.predict(X_val)))
        row = {"C": C, "val_macro_f1": val["scale5"]["macro_f1"], "val_accuracy": val["scale5"]["accuracy"],
               "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught),
               "seconds": round(time.time() - t0, 2)}
        table.append(row)
        print(f"C={C:<5} val macro-F1 {row['val_macro_f1']:.4f}  acc {row['val_accuracy']:.4f}"
              f"  converged {row['converged']}  {row['seconds']}s")
        if best is None or row["val_macro_f1"] > best[2]["val_macro_f1"]:
            best = (pipe, C, row)
    return best[0], best[1], table


def n_params(pipe) -> int:
    """Learned numbers: scaler mean and scale, SVM weights and intercepts."""
    scaler, svm = pipe[0], pipe[-1]
    return int(scaler.mean_.size + scaler.scale_.size + svm.coef_.size + svm.intercept_.size)


def save_model(pipe, C: float, path: str | Path = MODEL_PATH) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "C": C, "classes": SCALE5, "feature_config": FEATURE_CONFIG}, path)


def load_model(path: str | Path = MODEL_PATH) -> dict:
    model = joblib.load(path)
    if model["feature_config"] != FEATURE_CONFIG:
        raise ValueError(f"{path} was trained with different feature settings; retrain it.")
    return model


def main():
    t0 = time.time()
    X_train, y_train = split_features(load_split("train"), CACHE_DIR / "train.npz")
    X_val, y_val = split_features(load_split("val"), CACHE_DIR / "val.npz")
    pipe, C, table = tune(X_train, y_train, X_val, y_val)
    save_model(pipe, C)
    val = score(to_labels(y_val), to_labels(pipe.predict(X_val)))
    path = save_results(
        "shotcheck_classical_tuning", stage="shotcheck", model="hog_hsv_linearsvc", split="val",
        n={"train_frames": int(len(y_train)), "val_frames": int(len(y_val))},
        metrics={"best_C": C, "tuning": table, "val": val},
        code_files=CODE_FILES, seed=SEED, seconds=time.time() - t0,
        config={"features": FEATURE_CONFIG, "C_grid": C_GRID, "class_weight": "balanced",
                "max_iter": MAX_ITER, "feature_dim": int(X_train.shape[1])},
        extra={"params": n_params(pipe), "model_path": os.path.relpath(MODEL_PATH, ROOT),
               "train_class_counts": dict(zip(SCALE5, np.bincount(y_train, minlength=5).tolist()))},
    )
    print(f"best C={C}, val macro-F1 {val['scale5']['macro_f1']} -> {path}")


if __name__ == "__main__":
    main()
