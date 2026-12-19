"""The naive rule and the classical models on a tiny synthetic corpus.

Synthetic films alternate two kinds of scenes with disjoint vocabularies (a kitchen at night, a
street in the day), so a working classical pipeline must beat the naive cue rule on boundaries and
must recover INT/EXT and DAY/NIGHT from words alone. That checks the pipeline can learn.
"""

import numpy as np
import pandas as pd

from scripts.breakdown.metrics import boundary_scores, label_scores
from scripts.breakdown.train_classical import (
    INT_EXT, TOD, _per_film, fit_boundary, fit_scene_label, predict_boundary,
)
from scripts.breakdown.train_naive import predict_boundary as naive_boundary

KITCHEN = "kettle stove spoon cupboard sink kitchen counter lamp"
STREET = "traffic pavement taxi crosswalk street sunlight bus kiosk"


def _corpus(n_films: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    units, scenes = [], []
    for f in range(n_films):
        i = 0
        for s in range(8):
            vocab, ie, tod = (KITCHEN, "INT", "NIGHT") if s % 2 == 0 else (STREET, "EXT", "DAY")
            words = vocab.split()
            n_units = int(rng.integers(3, 7))
            texts = [" ".join(rng.choice(words, size=6)) for _ in range(n_units)]
            for k, t in enumerate(texts):
                units.append((f"film{f}", i, t, "action", s, int(k == 0), None))
                i += 1
            scenes.append((f"film{f}", s, " ".join(texts), n_units, ie, tod))
    u = pd.DataFrame(units, columns=["film", "i", "text", "kind", "scene", "boundary", "shot"])
    s = pd.DataFrame(scenes, columns=["film", "scene", "text", "n_units", "int_ext", "tod"])
    return u, s


def test_naive_cue_rule():
    assert naive_boundary("Later, the house is quiet.", "action") == 1
    assert naive_boundary("THE NEXT MORNING. Rain.", "action") == 1
    assert naive_boundary('"Later," she says.', "dialogue") == 0
    assert naive_boundary("She waits.", "action") == 0


def test_classical_learns_boundaries_and_labels():
    tu, ts = _corpus(12, seed=1)
    vu, vs = _corpus(4, seed=2)
    eu, es = _corpus(4, seed=3)
    model = fit_boundary(tu, vu, vocab_films=12, max_features=500, films_per_chunk=5, epochs=5)
    pred = predict_boundary(model, eu)
    truth = _per_film(eu, eu["boundary"].to_numpy())
    classical_f1 = boundary_scores(truth, _per_film(eu, pred))["within_1"]["f1"]
    naive_pred = np.array([naive_boundary(t, k) for t, k in zip(eu["text"], eu["kind"])])
    naive_f1 = boundary_scores(truth, _per_film(eu, naive_pred))["within_1"]["f1"]
    assert classical_f1 > 0.8 > naive_f1

    ie = fit_scene_label(ts, vs, "int_ext", INT_EXT, max_features=500)
    pred_ie = ie["clf"].predict(ie["vec"].transform(es["text"]))
    assert label_scores(es["int_ext"].tolist(), pred_ie.tolist(), ["INT", "EXT"])["macro_f1"] == 1.0
    tod = fit_scene_label(ts, vs, "tod", TOD, max_features=500)
    pred_tod = tod["clf"].predict(tod["vec"].transform(es["text"]))
    assert label_scores(es["tod"].tolist(), pred_tod.tolist(), TOD)["macro_f1"] == 1.0
