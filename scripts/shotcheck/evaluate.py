"""
Shotcheck evaluation: every model on the SAME split with the same n, for two splits:
  test       held-out trailerShotScale films (in-domain)
  shotbench  ShotBench shot-size frames (another dataset, expert-labeled, prize-winning cinematography)

Rows: naive (class-prior random), classical (HOG + HSV + LinearSVC), each trained ResNet-50
checkpoint (one row per freeze mode), and each VLM reference row (Qwen3-VL, ShotVL) when its
predictions exist. Each row
reports accuracy, macro-F1, per-class F1 and the confusion matrix on the 5 MovieShots classes and on
the 3 coarse classes, plus parameter count and inference time (CV II).

Where predictions come from:
  - naive and classical are cheap and are predicted here
  - ResNet checkpoints are predicted here when torch is installed (Colab) and cached in
    data/processed/shotcheck/predictions/; on the Mac the cache is read instead. When the
    checkpoint is on disk, the cache is only trusted if its sha256 matches it
  - the VLM row is read from the cache written by vlm_reference.main()
Every cached file must match its split row for row (scorecard.check_alignment).
Writes data/outputs/shotcheck_{model}_{split}.json per model and shotcheck_{split}_summary.json.
"""

import importlib.util
import time

import pandas as pd

from scripts.shotcheck import train_classical, train_naive
from scripts.shotcheck.features import CACHE_DIR, featurize_path, split_features
from scripts.shotcheck.frames import resolve_frame
from scripts.shotcheck.labels import SCALE5
from scripts.shotcheck.make_dataset import load_split
from scripts.shotcheck.scorecard import PRED_DIR, file_sha256, read_predictions, score, write_predictions
from src.almighty.runlog import ROOT, save_results

MODELS_DIR = ROOT / "models"
TIMING_SAMPLE = 100
_BASE = ["scripts/shotcheck/labels.py", "scripts/shotcheck/make_dataset.py",
         "scripts/shotcheck/scorecard.py", "scripts/shotcheck/evaluate.py"]
CODE_FILES = {
    "naive": _BASE + ["scripts/shotcheck/train_naive.py"],
    "classical": _BASE + ["scripts/shotcheck/frames.py", "scripts/shotcheck/features.py",
                          "scripts/shotcheck/train_classical.py"],
    "resnet50": _BASE + ["scripts/shotcheck/frames.py", "scripts/shotcheck/train_deep_learning.py"],
    "vlm": _BASE + ["scripts/shotcheck/frames.py", "scripts/shotcheck/vlm_reference.py"],
}


def has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None


# --- one function per model row; each returns (preds, info) or None ---------------------------

def naive_row(test: pd.DataFrame):
    if not train_naive.MODEL_PATH.exists():
        print("naive: no models/shotcheck_naive.json, run --train-naive first")
        return None
    model = train_naive.ClassPriorGuesser.load(train_naive.MODEL_PATH)
    t0 = time.perf_counter()
    preds = model.predict(len(test), train_naive.SEED)
    ms = (time.perf_counter() - t0) / max(1, len(test)) * 1000
    return preds, {"params": {"total": len(SCALE5)}, "ms_per_image": round(ms, 5), "device": "cpu",
                   "config": {"priors": model.priors}, "seed": train_naive.SEED}


def classical_row(test: pd.DataFrame, root=None, split: str = "test"):
    if not train_classical.MODEL_PATH.exists():
        print("classical: no models/shotcheck_classical.joblib, run --train-classical first")
        return None
    model = train_classical.load_model(train_classical.MODEL_PATH)
    pipe = model["pipeline"]
    X, _ = split_features(test, CACHE_DIR / f"{split}.npz", root)
    preds = train_classical.to_labels(pipe.predict(X))
    # Grading cost of one new image: load, features, predict, on this machine's CPU.
    sample = list(test["path"][:TIMING_SAMPLE])
    t0 = time.perf_counter()
    for p in sample:
        pipe.predict(featurize_path(resolve_frame(p, root))[None, :])
    ms = (time.perf_counter() - t0) / max(1, len(sample)) * 1000
    return preds, {"params": {"total": train_classical.n_params(pipe)}, "ms_per_image": round(ms, 3),
                   "device": "cpu, one image at a time incl. loading", "config": {"C": model["C"]},
                   "seed": train_classical.SEED}


def resnet_names(split: str = "test") -> list[str]:
    """resnet50_<freeze> for every checkpoint on disk or cached prediction file."""
    names = {p.stem.removeprefix("shotcheck_") for p in MODELS_DIR.glob("shotcheck_resnet50_*.pt")}
    names |= {p.name.removesuffix(f"_{split}.csv") for p in PRED_DIR.glob(f"resnet50_*_{split}.csv")}
    return sorted(names)


def resnet_row(name: str, test: pd.DataFrame, root=None, split: str = "test"):
    ckpt = MODELS_DIR / f"shotcheck_{name}.pt"
    cached = read_predictions(name, test, PRED_DIR, split)
    sha = file_sha256(ckpt) if ckpt.exists() else None
    if cached and (sha is None or cached[1].get("checkpoint_sha256") == sha):
        return cached
    if sha and has_torch():
        from scripts.shotcheck.train_deep_learning import predict_paths
        preds, info = predict_paths(ckpt, list(test["path"]), root)
        info["ms_per_image"] = info["ms_per_image_forward"]
        info["seed"] = info["config"]["seed"]
        write_predictions(name, test, preds, info, PRED_DIR, split)
        return preds, info
    if cached:
        print(f"{name}: cached predictions are from a different checkpoint, skipped")
    else:
        print(f"{name}: checkpoint found but torch is not installed here; run evaluate on Colab")
    return None


def vlm_row(name: str, test: pd.DataFrame, split: str = "test"):
    cached = read_predictions(name, test, PRED_DIR, split)
    if cached is None:
        print(f"{name}: no {split} predictions yet, run vlm_reference.main('{name}') on Colab")
        return None
    preds, info = cached
    info["ms_per_image"] = info.get("ms_per_image_end_to_end")
    return preds, info


# --- scoring --------------------------------------------------------------------------------

def evaluate_all(test: pd.DataFrame, root=None, split: str = "test") -> dict:
    """Score every available model on one split. Returns {name: (metrics, info)}."""
    from scripts.shotcheck.vlm_reference import VLMS
    rows = {"naive": naive_row(test), "classical": classical_row(test, root, split)}
    for name in resnet_names(split):
        rows[name] = resnet_row(name, test, root, split)
    for name in VLMS:
        rows[name] = vlm_row(name, test, split)
    scored = {}
    for name, row in rows.items():
        if row is None:
            continue
        preds, info = row
        if len(preds) != len(test):
            raise ValueError(f"{name}: {len(preds)} predictions for {len(test)} {split} frames")
        scored[name] = (score(list(test["label5"]), preds), info)
    return scored


def family(name: str) -> str:
    return "resnet50" if name.startswith("resnet50") else "vlm" if name.startswith("vlm_") else name


def main(splits=("test", "shotbench")):
    for split in splits:
        evaluate_split(split)


def evaluate_split(split: str):
    t0 = time.time()
    test = load_split(split)
    n = {"frames": len(test), "films": int(test["film"].nunique())}
    scored = evaluate_all(test, split=split)
    summary = {}
    for name, (metrics, info) in scored.items():
        save_results(
            f"shotcheck_{name}_{split}", stage="shotcheck", model=name, split=split, n=n,
            metrics=metrics, code_files=CODE_FILES[family(name)], config=info.get("config"),
            seed=info.get("seed"),
            extra={"params": info.get("params"), "ms_per_image": info.get("ms_per_image"),
                   "timing_device": info.get("device"),
                   "checkpoint_sha256": info.get("checkpoint_sha256"),
                   "model_id": info.get("model_id")},
        )
        summary[name] = {"macro_f1_5": metrics["scale5"]["macro_f1"], "accuracy_5": metrics["scale5"]["accuracy"],
                         "macro_f1_3": metrics["scale3"]["macro_f1"], "accuracy_3": metrics["scale3"]["accuracy"],
                         "params": (info.get("params") or {}).get("total"), "ms_per_image": info.get("ms_per_image")}
    all_code = sorted({f for name in scored for f in CODE_FILES[family(name)]})
    path = save_results(f"shotcheck_{split}_summary", stage="shotcheck", model="all", split=split, n=n,
                        metrics=summary, code_files=all_code, seconds=time.time() - t0)
    print(f"\n{split}: {n['frames']} frames, {n['films']} films")
    print(f"{'model':22s} {'macroF1-5':>9s} {'acc-5':>6s} {'macroF1-3':>9s} {'acc-3':>6s} {'params':>12s} {'ms/img':>8s}")
    for name, s in summary.items():
        print(f"{name:22s} {s['macro_f1_5']:9.4f} {s['accuracy_5']:6.4f} {s['macro_f1_3']:9.4f} "
              f"{s['accuracy_3']:6.4f} {str(s['params']):>12s} {str(s['ms_per_image']):>8s}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
