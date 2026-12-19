"""Hand-computed expectations for the breakdown metrics."""

import numpy as np

from scripts.breakdown.metrics import boundary_scores, label_scores


def test_boundary_exact_and_tolerant():
    # Units 0..9. True boundaries at 0 (excluded), 3, 7. Predictions at 0 (excluded), 4, 7, 8.
    t = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0])
    p = np.array([1, 0, 0, 0, 1, 0, 0, 1, 1, 0])
    s = boundary_scores([t], [p], tolerance=1)
    # Exact: only 7 matches -> P = 1/3, R = 1/2.
    assert s["exact"]["tp"] == 1 and s["exact"]["n_pred"] == 3 and s["exact"]["n_true"] == 2
    # Tolerant: 4 matches 3, 7 matches 7, 8 is near 7 but 7 is already used -> TP = 2.
    assert s["within_1"]["tp"] == 2
    assert s["within_1"]["precision"] == round(2 / 3, 4) and s["within_1"]["recall"] == 1.0


def test_boundary_unit_zero_excluded():
    s = boundary_scores([np.array([1, 0, 0])], [np.array([1, 0, 0])])
    assert s["exact"]["n_true"] == 0 and s["exact"]["n_pred"] == 0


def test_label_scores_skip_missing_gold():
    y_true = ["INT", "EXT", None, "INT", "INT/EXT"]
    y_pred = ["INT", "INT", "EXT", "INT", "INT"]
    s = label_scores(y_true, y_pred, ["INT", "EXT", "INT/EXT"])
    assert s["n"] == 4
    # INT: P 2/4, R 2/2 -> F1 2/3. EXT and INT/EXT: 0. Macro = 2/9.
    assert s["per_class_f1"]["INT"] == round(2 / 3, 4)
    assert s["macro_f1"] == round(2 / 9, 4)
    assert s["accuracy"] == 0.5
