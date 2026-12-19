"""
Shotcheck naive model: guess a shot scale at random, weighted by how often each class appears in
the training split.

Same idea as the UAV project's naive "random detector conditioned on dataset statistics". It sees
no pixels, so any model that does not clearly beat it has learned nothing from the image. Its
expected accuracy is sum over classes of p_train(c) * p_test(c).
Writes models/shotcheck_naive.json and data/outputs/shotcheck_naive_train.json (val scores).
"""

import json
import time
from pathlib import Path

import numpy as np

from scripts.shotcheck.labels import SCALE5
from scripts.shotcheck.make_dataset import load_split
from scripts.shotcheck.scorecard import score
from src.almighty.runlog import ROOT, save_results

MODEL_PATH = ROOT / "models" / "shotcheck_naive.json"
SEED = 0
CODE_FILES = ["scripts/shotcheck/labels.py", "scripts/shotcheck/make_dataset.py",
              "scripts/shotcheck/scorecard.py", "scripts/shotcheck/train_naive.py"]


class ClassPriorGuesser:
    """Samples labels from the training class frequencies."""

    def __init__(self, priors: dict[str, float] | None = None):
        self.priors = priors or {}

    def fit(self, labels: list[str]) -> "ClassPriorGuesser":
        counts = np.array([sum(1 for y in labels if y == c) for c in SCALE5], dtype=float)
        self.priors = {c: float(n / counts.sum()) for c, n in zip(SCALE5, counts)}
        return self

    def predict(self, n: int, seed: int = SEED) -> list[str]:
        rng = np.random.default_rng(seed)
        p = np.array([self.priors[c] for c in SCALE5])
        return [str(c) for c in rng.choice(SCALE5, size=n, p=p / p.sum())]

    def save(self, path: str | Path = MODEL_PATH) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"priors": self.priors}, indent=2))

    @classmethod
    def load(cls, path: str | Path = MODEL_PATH) -> "ClassPriorGuesser":
        return cls(json.loads(Path(path).read_text())["priors"])


def main():
    t0 = time.time()
    train, val = load_split("train"), load_split("val")
    model = ClassPriorGuesser().fit(list(train["label5"]))
    model.save()
    metrics = score(list(val["label5"]), model.predict(len(val), SEED))
    path = save_results(
        "shotcheck_naive_train", stage="shotcheck", model="class_prior_random", split="val",
        n={"train_frames": len(train), "val_frames": len(val)}, metrics={"val": metrics},
        code_files=CODE_FILES, config={"priors": model.priors}, seed=SEED, seconds=time.time() - t0,
    )
    print(f"priors {model.priors}")
    print(f"val macro-F1 {metrics['scale5']['macro_f1']} (5-class), {metrics['scale3']['macro_f1']} (3-class) -> {path}")


if __name__ == "__main__":
    main()
