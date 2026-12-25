"""
How our grader really compares with the reference vision-language models, frame by frame.

The results tables score an unreadable VLM answer as a miss. ShotVL-7B left some answers empty or named no
option, so "our ResNet matches ShotVL at three sizes" could be an artifact of answer reading. This checks it:

  - scores each pair of models on the same frames, first on all of them, then only where the VLM's answer was
    readable;
  - best_case: the score the VLM would get if every unreadable answer had been right (an upper bound);
  - a paired bootstrap over frames for the macro-F1 difference (ours minus theirs), so "matches" means the
    95% range holds zero, not that two decimals look alike.

    python -m scripts.shotcheck.reference_check     -> data/outputs/shotcheck_reference_check.json   (Mac, seconds)
"""

import time

import numpy as np

from scripts.shotcheck.labels import SCALE3, SCALE5, scale5_to_scale3
from scripts.shotcheck.make_dataset import OUT_DIR
from scripts.shotcheck.scorecard import PRED_DIR
from src.almighty.runlog import save_results

OURS = "resnet50_full"
REFERENCES = ("vlm_shotvl", "vlm_qwen3vl")
RESAMPLES = 10_000
SEED = 0


def codes(labels, names: list[str]) -> np.ndarray:
    """Class number per label; an answer outside the classes becomes len(names)."""
    at = {n: i for i, n in enumerate(names)}
    return np.array([at.get(x, len(names)) for x in labels])


def macro_f1(y: np.ndarray, p: np.ndarray, k: int, rows: np.ndarray | None = None) -> np.ndarray:
    """Macro-F1 over k classes, once per row of `rows` (each row is a list of frame indices)."""
    rows = np.arange(len(y))[None] if rows is None else rows
    out = np.zeros(len(rows))
    for c in range(k):
        t, q = (y == c)[rows], (p == c)[rows]
        denom = t.sum(1) + q.sum(1)
        out += np.divide(2.0 * (t & q).sum(1), denom, out=np.zeros(len(rows)), where=denom > 0)
    return out / k


def compare(y: np.ndarray, ours: np.ndarray, theirs: np.ndarray, k: int, seed: int = SEED) -> dict:
    """Both scores on these frames, and the 95% range of the difference when the frames are redrawn."""
    draw = np.random.default_rng(seed).integers(0, len(y), (RESAMPLES, len(y)), dtype=np.int32)
    gap = macro_f1(y, ours, k, draw) - macro_f1(y, theirs, k, draw)
    lo, hi = np.percentile(gap, [2.5, 97.5])
    a, b = float(macro_f1(y, ours, k)[0]), float(macro_f1(y, theirs, k)[0])
    return {"n": len(y), "ours_macro_f1": round(a, 4), "theirs_macro_f1": round(b, 4), "difference": round(a - b, 4),
            "range95": [round(float(lo), 4), round(float(hi), 4)], "same_within_noise": bool(lo <= 0 <= hi),
            "ours_accuracy": round(float((y == ours).mean()), 4),
            "theirs_accuracy": round(float((y == theirs).mean()), 4)}


def check(reference: str, split: str) -> dict:
    import pandas as pd
    gold = pd.read_csv(OUT_DIR / f"{split}.csv").set_index("path")["label5"]
    ours, theirs = (pd.read_csv(PRED_DIR / f"{m}_{split}.csv", keep_default_na=False).set_index("path")["pred"]
                    .reindex(gold.index) for m in (OURS, reference))
    if ours.isna().any() or theirs.isna().any():
        raise ValueError(f"{reference} and {OURS} do not cover the same {split} frames")
    readable = theirs.isin(SCALE5).to_numpy()
    out = {"unreadable": int((~readable).sum())}
    for name, names, to in (("sizes5", SCALE5, lambda s: list(s)),
                            ("sizes3", SCALE3, lambda s: [scale5_to_scale3(x) if x in SCALE5 else x for x in s])):
        y, a, b = (codes(to(s), names) for s in (gold, ours, theirs))
        k = len(names)
        out[name] = {"all_frames": compare(y, a, b, k), "readable_only": compare(y[readable], a[readable], b[readable], k),
                     "best_case": compare(y, a, np.where(readable, b, y), k)}
    return out


def main() -> None:
    t0 = time.time()
    metrics = {split: {r.removeprefix("vlm_"): check(r, split) for r in REFERENCES} for split in ("test", "shotbench")}
    path = save_results("shotcheck_reference_check", stage="shotcheck", model=OURS, split="test+shotbench",
                        n={s: metrics[s]["shotvl"]["sizes5"]["all_frames"]["n"] for s in metrics}, metrics=metrics,
                        config={"resamples": RESAMPLES, "references": list(REFERENCES)}, seed=SEED,
                        seconds=round(time.time() - t0, 1),
                        code_files=["scripts/shotcheck/reference_check.py", "scripts/shotcheck/scorecard.py", "scripts/shotcheck/labels.py"])
    for split, by in metrics.items():
        for ref, m in by.items():
            for size in ("sizes5", "sizes3"):
                for view, c in m[size].items():
                    print(f"{split:9} {ref:8} {size} {view:13} n={c['n']} ours {c['ours_macro_f1']:.3f} "
                          f"theirs {c['theirs_macro_f1']:.3f} diff {c['difference']:+.3f} {c['range95']}")
    print("->", path)


if __name__ == "__main__":
    main()
