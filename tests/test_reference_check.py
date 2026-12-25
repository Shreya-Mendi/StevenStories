"""The bootstrap behind "our grader matches ShotVL at three sizes"."""

import numpy as np
from sklearn.metrics import f1_score

from scripts.shotcheck import reference_check as rc


def test_macro_f1_matches_sklearn_with_unreadable_answers():
    g = np.random.default_rng(1)
    y, p = g.integers(0, 3, 200), g.integers(0, 4, 200)   # 3 = unreadable, never right
    assert rc.macro_f1(y, p, 3)[0] == np.float64(f1_score(y, p, labels=[0, 1, 2], average="macro")).round(15) or \
        abs(rc.macro_f1(y, p, 3)[0] - f1_score(y, p, labels=[0, 1, 2], average="macro")) < 1e-12


def test_equal_models_are_the_same_within_noise_and_a_better_one_is_not(monkeypatch):
    monkeypatch.setattr(rc, "RESAMPLES", 500)
    y = np.random.default_rng(0).integers(0, 3, 300)
    assert rc.compare(y, y, y, 3)["same_within_noise"]
    worse = np.where(np.arange(300) % 3 == 0, (y + 1) % 3, y)
    out = rc.compare(y, y, worse, 3)
    assert not out["same_within_noise"] and out["range95"][0] > 0


def test_answers_outside_the_classes_get_their_own_code():
    assert rc.codes(["close", "UNPARSED", "wide"], ["close", "medium", "wide"]).tolist() == [0, 3, 2]
