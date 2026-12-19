"""
Breakdown stage, CLASSICAL model: TF-IDF features + logistic regression.

  boundary: per unit, TF-IDF (1-2 grams) of the unit and of the previous unit, plus lexical
            cohesion: cosine similarity between the 3 units before and the 3 units after the
            candidate point (the TextTiling idea, Hearst 1997: vocabulary shifts at topic and scene
            changes). Logistic regression trained with SGD over film chunks so every train film is
            used on a 16 GB machine; balanced sample weights (~10% of units are boundaries).
            Regularization and decision threshold tuned on val (F1 within +-1 unit).
  INT/EXT, DAY/NIGHT: scene-level TF-IDF -> logistic regression (SGD), balanced classes, alpha
            tuned on val macro-F1.
  shot:     TF-IDF of camera-labeled action units -> multinomial logistic regression, balanced,
            C tuned on val macro-F1.

TF-IDF vocabularies are fit on train only. Writes models/breakdown_classical.joblib and
predictions to data/processed/breakdown/preds/classical_{split}_{units|scenes}.parquet.
"""

import time

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier

from scripts.breakdown.build_features import load_scenes, load_units
from scripts.breakdown.metrics import boundary_scores, label_scores
from scripts.breakdown.train_naive import PREDS

SEED = 0
MODEL_PATH = "models/breakdown_classical.joblib"
INT_EXT = ["INT", "EXT", "INT/EXT"]
TOD = ["DAY", "NIGHT"]
SHOTS = ["close", "medium", "wide"]


# --- boundary --------------------------------------------------------------------------------

def _rowcos(a: sp.csr_matrix, b: sp.csr_matrix) -> np.ndarray:
    num = np.asarray(a.multiply(b).sum(axis=1)).ravel()
    den = np.sqrt(np.asarray(a.multiply(a).sum(axis=1)).ravel() * np.asarray(b.multiply(b).sum(axis=1)).ravel())
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def boundary_features(units: pd.DataFrame, vec: TfidfVectorizer, structure: bool = True) -> sp.csr_matrix:
    """Features for every unit. `units` must be ordered by film, then i, with films contiguous.

    structure=False drops the line-type and length features (the text-only ablation): those are
    screenplay format, and story prose has no clean action/dialogue split.
    """
    u = vec.transform(units["text"]).astype(np.float32).tocsr()
    n = u.shape[0]
    pad = sp.vstack([u, sp.csr_matrix((1, u.shape[1]), dtype=np.float32)]).tocsr()
    i = units["i"].to_numpy()
    film_len = units.groupby("film", sort=False)["i"].transform("size").to_numpy()
    pos = np.arange(n)

    def shifted(k: int) -> np.ndarray:
        j = i + k
        return np.where((j >= 0) & (j < film_len), pos + k, n)  # n = the zero row

    prev = pad[shifted(-1)]
    before = pad[shifted(-1)] + pad[shifted(-2)] + pad[shifted(-3)]
    after = u + pad[shifted(1)] + pad[shifted(2)]
    is_action = (units["kind"] == "action").to_numpy(dtype=np.float32)
    prev_action = np.where(i > 0, np.roll(is_action, 1), 0).astype(np.float32)
    n_words = units["text"].str.split().str.len().to_numpy(dtype=np.float32)
    cols = [_rowcos(prev, u), _rowcos(before, after)]
    if structure:
        cols += [is_action, prev_action, np.log1p(n_words) / 5]
    dense = np.column_stack(cols).astype(np.float32)
    return sp.hstack([u, prev, sp.csr_matrix(dense)], format="csr")


def _film_chunks(units: pd.DataFrame, films_per_chunk: int) -> list[pd.DataFrame]:
    films = units["film"].unique()
    return [units[units["film"].isin(films[k:k + films_per_chunk])]
            for k in range(0, len(films), films_per_chunk)]


def _per_film(units: pd.DataFrame, values: np.ndarray) -> list[np.ndarray]:
    return [values[idx] for idx in units.groupby("film", sort=False).indices.values()]


def fit_boundary(train: pd.DataFrame, val: pd.DataFrame, *, vocab_films: int = 400, max_features: int = 30000,
                 films_per_chunk: int = 150, epochs: int = 3, alphas=(1e-6, 1e-5, 1e-4),
                 structure: bool = True) -> dict:
    rng = np.random.default_rng(SEED)
    films = train["film"].unique()
    sample = train[train["film"].isin(rng.choice(films, size=min(vocab_films, len(films)), replace=False))]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, min_df=min(5, len(sample) // 50 + 1),
                          sublinear_tf=True, dtype=np.float32)
    vec.fit(sample["text"])

    chunks = []
    for c in _film_chunks(train, films_per_chunk):
        keep = (c["i"] > 0).to_numpy()  # unit 0 is always a boundary: not a decision
        chunks.append((boundary_features(c, vec, structure)[keep], c["boundary"].to_numpy()[keep]))
    y_all = np.concatenate([y for _, y in chunks])
    w_pos = len(y_all) / (2 * y_all.sum())
    w_neg = len(y_all) / (2 * (len(y_all) - y_all.sum()))

    xv = boundary_features(val, vec, structure)
    best = None
    for alpha in alphas:
        clf = SGDClassifier(loss="log_loss", alpha=alpha, random_state=SEED)
        order = np.arange(len(chunks))
        for _ in range(epochs):
            rng.shuffle(order)
            for k in order:
                x, y = chunks[k]
                clf.partial_fit(x, y, classes=[0, 1], sample_weight=np.where(y == 1, w_pos, w_neg))
        proba = clf.predict_proba(xv)[:, 1]
        for thr in np.round(np.arange(0.1, 0.96, 0.05), 2):
            pred = (proba >= thr).astype(int)
            pred[val["i"].to_numpy() == 0] = 1
            f1 = boundary_scores(_per_film(val, val["boundary"].to_numpy()), _per_film(val, pred))["within_1"]["f1"]
            if best is None or f1 > best["val_f1_within_1"]:
                best = {"alpha": alpha, "threshold": float(thr), "val_f1_within_1": f1, "clf": clf}
    return {"vec": vec, "structure": structure, **best}


def predict_boundary(model: dict, units: pd.DataFrame) -> np.ndarray:
    proba = model["clf"].predict_proba(boundary_features(units, model["vec"], model.get("structure", True)))[:, 1]
    pred = (proba >= model["threshold"]).astype(int)
    pred[units["i"].to_numpy() == 0] = 1
    return pred


# --- scene labels and shot -------------------------------------------------------------------

def fit_scene_label(train: pd.DataFrame, val: pd.DataFrame, column: str, labels: list[str], *,
                    vocab_scenes: int = 60000, max_features: int = 50000, alphas=(1e-6, 1e-5, 1e-4)) -> dict:
    tr, va = train[train[column].notna()], val[val[column].notna()]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, min_df=min(5, len(tr) // 50 + 1),
                          sublinear_tf=True, dtype=np.float32)
    vec.fit(tr["text"].sample(n=min(vocab_scenes, len(tr)), random_state=SEED))
    xt, xv = vec.transform(tr["text"]), vec.transform(va["text"])
    best = None
    for alpha in alphas:
        clf = SGDClassifier(loss="log_loss", alpha=alpha, class_weight="balanced", random_state=SEED)
        clf.fit(xt, tr[column])
        f1 = label_scores(va[column].tolist(), clf.predict(xv).tolist(), labels)["macro_f1"]
        if best is None or f1 > best["val_macro_f1"]:
            best = {"alpha": alpha, "val_macro_f1": f1, "clf": clf}
    return {"vec": vec, **best}


def fit_shot(train: pd.DataFrame, val: pd.DataFrame, Cs=(0.1, 1.0, 10.0)) -> dict:
    tr, va = train[train["shot"].notna()], val[val["shot"].notna()]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    xt, xv = vec.fit_transform(tr["text"]), vec.transform(va["text"])
    best = None
    for C in Cs:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=SEED)
        clf.fit(xt, tr["shot"])
        f1 = label_scores(va["shot"].tolist(), clf.predict(xv).tolist(), SHOTS)["macro_f1"]
        if best is None or f1 > best["val_macro_f1"]:
            best = {"C": C, "val_macro_f1": f1, "clf": clf}
    return {"vec": vec, **best}


def _predict_labels(model: dict, texts: pd.Series) -> np.ndarray:
    return model["clf"].predict(model["vec"].transform(texts))


# --- pipeline --------------------------------------------------------------------------------

def predict(models: dict, split: str, name: str = "classical", boundary_key: str = "boundary") -> None:
    u, s = load_units(split), load_scenes(split)
    up = u[["film", "i"]].copy()
    up["boundary"] = predict_boundary(models[boundary_key], u)
    up["shot"] = None
    action = (u["kind"] == "action").to_numpy()
    up.loc[action, "shot"] = _predict_labels(models["shot"], u.loc[action, "text"])
    sp_ = s[["film", "scene"]].copy()
    sp_["int_ext"] = _predict_labels(models["int_ext"], s["text"])
    sp_["tod"] = _predict_labels(models["tod"], s["text"])
    PREDS.mkdir(parents=True, exist_ok=True)
    up.to_parquet(PREDS / f"{name}_{split}_units.parquet", index=False)
    sp_.to_parquet(PREDS / f"{name}_{split}_scenes.parquet", index=False)


def main():
    t0 = time.time()
    tu, vu = load_units("train"), load_units("val")
    ts, vs = load_scenes("train"), load_scenes("val")
    models = {}
    models["boundary"] = fit_boundary(tu, vu)
    print(f"boundary: alpha={models['boundary']['alpha']} thr={models['boundary']['threshold']} "
          f"val F1@1={models['boundary']['val_f1_within_1']} ({time.time() - t0:.0f}s)")
    models["boundary_text_only"] = fit_boundary(tu, vu, structure=False)
    print(f"boundary text-only ablation: alpha={models['boundary_text_only']['alpha']} "
          f"thr={models['boundary_text_only']['threshold']} "
          f"val F1@1={models['boundary_text_only']['val_f1_within_1']} ({time.time() - t0:.0f}s)")
    models["int_ext"] = fit_scene_label(ts, vs, "int_ext", INT_EXT)
    models["tod"] = fit_scene_label(ts, vs, "tod", TOD)
    models["shot"] = fit_shot(tu, vu)
    for k in ("int_ext", "tod", "shot"):
        print(f"{k}: val macro-F1={models[k]['val_macro_f1']} ({time.time() - t0:.0f}s)")
    joblib.dump(models, MODEL_PATH)
    for split in ["val", "test"]:
        predict(models, split)
        predict(models, split, name="classical_text_only", boundary_key="boundary_text_only")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
