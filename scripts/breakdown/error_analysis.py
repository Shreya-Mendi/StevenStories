"""
Breakdown stage: find the specific mispredictions to read (the rubric asks for 5 per stage, each with
a cause and a mitigation).

For a model with predictions on the test split, collects the most confident mistakes of each kind:
  - boundary false positives: a new scene predicted where the screenplay continues
  - boundary false negatives: a real scene change the model missed
  - INT/EXT and DAY/NIGHT confusions, shot-scale confusions
with the surrounding units, so the cause can be read off the text instead of guessed. Confidence comes
from the classical model's probabilities (re-scored from models/breakdown_classical.joblib), because the
deep model's saved predictions are labels only. Each candidate also says whether the classical model made
the same mistake (shared = the text itself is ambiguous; deep-only = something the deep model learned).
Label examples are a seeded random draw, not the first rows, so one film cannot fill the list.

Writes data/outputs/breakdown_error_candidates_{model}.json. Picking the 5 and writing cause and
mitigation is the analysis itself, done by reading these.
"""

import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.breakdown.build_features import load_scenes, load_units
from scripts.breakdown.train_classical import MODEL_PATH, boundary_features
from scripts.breakdown.train_naive import PREDS
from src.almighty.runlog import OUTPUTS, save_results

PER_KIND = 8
SEED = 0


def _context(units: pd.DataFrame, row: int, before: int = 2, after: int = 1) -> list[str]:
    film, i = units.at[row, "film"], units.at[row, "i"]
    window = units[(units["film"] == film) & (units["i"].between(i - before, i + after))]
    return [("> " if r == row else "  ") + t[:200] for r, t in zip(window.index, window["text"])]


def boundary_candidates(units: pd.DataFrame, pred: np.ndarray, proba: np.ndarray, other: np.ndarray) -> dict:
    gold = units["boundary"].to_numpy()
    cand = units["i"].to_numpy() > 0
    out = {}
    for kind, mask, order in [("false_positive", cand & (pred == 1) & (gold == 0), -proba),
                              ("false_negative", cand & (pred == 0) & (gold == 1), proba)]:
        rows = np.flatnonzero(mask)
        rows = rows[np.argsort(order[rows])][:PER_KIND]
        out[kind] = [{"film": units.at[r, "film"], "i": int(units.at[r, "i"]), "p_boundary": round(float(proba[r]), 3),
                      "classical_same": bool(other[r] == pred[r]), "context": _context(units, r)} for r in rows]
    return out


def label_candidates(gold: pd.Series, pred: pd.Series, other: pd.Series, texts: pd.Series,
                     meta: pd.DataFrame, per_pair: int = 4) -> list[dict]:
    wrong = gold.notna() & (gold != pred)
    pair_of = gold[wrong] + " -> " + pred[wrong]
    pairs = pair_of.value_counts()
    rng = np.random.default_rng(SEED)
    out = []
    for pair in pairs.index[:3]:
        idx = pair_of.index[pair_of == pair]
        idx = rng.choice(idx, size=min(per_pair, len(idx)), replace=False)
        out.append({"confusion": pair, "count": int(pairs[pair]),
                    "shared_with_classical": int((other[pair_of.index[pair_of == pair]] == pred[pair_of.index[pair_of == pair]]).sum()),
                    "examples": [{**meta.loc[k].to_dict(), "classical_same": bool(other[k] == pred[k]),
                                  "text": texts[k][:400]} for k in idx]})
    return out


def main(model: str = "classical", split: str = "test"):
    u, s = load_units(split), load_scenes(split)
    pu = pd.read_parquet(PREDS / f"{model}_{split}_units.parquet")
    ps = pd.read_parquet(PREDS / f"{model}_{split}_scenes.parquet")
    cu = pd.read_parquet(PREDS / f"classical_{split}_units.parquet")
    cs = pd.read_parquet(PREDS / f"classical_{split}_scenes.parquet")
    clf = joblib.load(MODEL_PATH)["boundary"]
    proba = clf["clf"].predict_proba(boundary_features(u, clf["vec"], clf.get("structure", True)))[:, 1]
    action = u["kind"] == "action"
    report = {
        "model": model, "split": split,
        "confidence_from": "classical boundary probability",
        "boundary": boundary_candidates(u, pu["boundary"].to_numpy(), proba, cu["boundary"].to_numpy()),
        "int_ext": label_candidates(s["int_ext"], ps["int_ext"], cs["int_ext"], s["text"], s[["film", "scene"]]),
        "time_of_day": label_candidates(s["tod"], ps["tod"], cs["tod"], s["text"], s[["film", "scene"]]),
        "shot": label_candidates(u.loc[action, "shot"], pu.loc[action, "shot"], cu.loc[action, "shot"],
                                 u.loc[action, "text"], u.loc[action, ["film", "i"]]),
    }
    path = OUTPUTS / f"breakdown_error_candidates_{model}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    for kind in ("false_positive", "false_negative"):
        print(f"\n=== boundary {kind} (most confident) ===")
        for c in report["boundary"][kind][:4]:
            print(f"{c['film']} unit {c['i']} p={c['p_boundary']}")
            print("\n".join(c["context"]))
    for task in ("int_ext", "time_of_day", "shot"):
        print(f"\n=== {task}: top confusions ===")
        for c in report[task]:
            print(f"{c['confusion']}: {c['count']}")
    print(f"\n-> {path}")


# --- the five written-up mispredictions -------------------------------------------------------
# Picked by reading breakdown_error_candidates_deep_learning.json and the raw MovieSum XML, one per
# cause, covering all four heads. The slice numbers that back each cause are computed below, never
# typed, and the cause text is filled from them, so the page cannot drift from the data.

ERRORS_MODEL = "deep_learning"
MID_LINE_CHARS = 40  # a shot cue this far into an action line labels only the part after it
TIME_WORDS = re.compile(
    r"\b(?:night|nights|tonight|midnight|dark|darkness|moon|moonlight|stars|lamp|lamps|candle|streetlight|neon"
    r"|dawn|dusk|sunset|sunrise|sun|sunlight|sunny|morning|noon|afternoon|evening|daylight|bright|asleep|bed"
    r"|pajamas|breakfast|lunch|dinner)\b", re.I)

PICKS = [
    {"number": 1, "head": "boundary", "kind": "missed break", "film": "The Theory of Everything_2014", "i": 419,
     "cause": ("The scene cuts from Stephen's room to the hallway in the middle of an argument. Headings are removed "
               "from the input, so both sides of the cut are lines of the same shouting match and nothing in the text "
               "marks the change. When a cut falls between two lines of dialogue the model finds {dd_found} of "
               "{dd_total}; everywhere else it finds {other_recall_pct}."),
     "mitigation": ("Keep the writer's headings when the script has them, which Claude's Fountain scripts do, and use "
                    "the model only on prose. For prose, keep the off-screen marks (O.S., V.O.) that the parser drops "
                    "today. Here the off-screen mark moves from Jane to Stephen at the cut, which is the only sign the "
                    "camera changed rooms.")},
    {"number": 2, "head": "boundary", "kind": "false break", "film": "Taxi Driver_1976", "i": 743,
     "cause": ("The label is wrong, not the model. The writer moves to Harlem with CUT TO: and no heading, so MovieSum "
               "keeps the line in the old scene. One line later its parser reads the tail of a sentence, \".38 Smith "
               "and Wesson bulge\", as a heading and starts a scene there. The model breaks at the real change and at "
               "the fake one. {double} of the {fp} false breaks sit right next to a break the model found, so many "
               "are one change marked twice rather than a scene made up."),
     "mitigation": ("Audit gold breaks whose heading names no INT/EXT and no time ({headless} test scenes), and count "
                    "a CUT TO: with no heading after it as a break. For the model, allow one break per two neighbouring "
                    "lines and keep the stronger, which needs its probabilities saved with the predictions.")},
    {"number": 3, "head": "int_ext", "kind": "INT read as EXT", "film": "The Farewell_2019", "scene": 94,
     "cause": ("The whole scene is two short sentences: Billi tries to console Hao Hao, and they can't communicate. "
               "There is no place in them, so the model guesses, and it guessed outside. The scene before is set in a room with a stage. Short scenes are "
               "where INT/EXT fails most: the error is {short_err} under 100 characters and {long_err} over 1,000."),
     "mitigation": ("Give the model the scenes before and after as extra context, since they often name the room, and "
                    "show short scenes as unsure in the app instead of guessing. Copying the scene before is not "
                    "enough on its own: neighbouring scenes share INT/EXT only {ie_persist_pct} of the time.")},
    {"number": 4, "head": "time_of_day", "kind": "NIGHT read as DAY", "film": "Mother and Child_2009", "scene": 95,
     "cause": ("Elizabeth writes a letter, and nothing in the scene says what time it is. The heading said NIGHT and "
               "the scene before was night too, but headings never reach the model. Only {cue_pct} of scenes have a "
               "time word in their text, while a scene keeps the time of the scene before it {tod_persist_pct} of "
               "the time."),
     "mitigation": ("Read the film as a sequence of scenes, for example a small recurrent layer or CRF over the scene "
                    "predictions, so a scene with no clue can borrow time from its neighbours. On scenes with no time "
                    "word, copying the true label of the scene before would be right {copy_gold_pct} of the time, but "
                    "copying the model's own previous guess only {copy_pred_pct}, so the sequence has to be learned "
                    "from the scenes that do name the time.")},
    {"number": 5, "head": "shot", "kind": "wide read as close", "film": "A Star Is Born_2018", "i": 1203,
     "cause": ("The line holds two shots: Ally looking up with tears in her eyes, then WIDE SHOT of the billboard. The "
               "label comes from the camera word, so it only describes the second half, and the model answered close, "
               "which fits the first. When the camera word sits partway into a line the error is {mid_err} against "
               "{start_err} when it opens the line, and those lines hold {mid_errors} of the {shot_errors} shot "
               "errors."),
     "mitigation": ("Split action lines at camera words before labeling, so each unit holds one shot and its own "
                    "label. The rule that finds the label already finds the split point.")},
]


def raw_action_text(split: str, films: set[str]) -> pd.DataFrame:
    """Replay the parser on the raw MovieSum XML and return each action unit's raw text, in unit order."""
    from scripts.breakdown import screenplay as sp
    from scripts.breakdown.make_dataset import RAW_DIR
    seen, real = [], sp.clean_action

    def spy(text):
        out = real(text)
        if out[0]:
            seen.append(sp.detokenize(text))
        return out

    rows = []
    sp.clean_action = spy
    try:
        for line in open(RAW_DIR / f"{split}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["movie_name"] not in films:
                continue
            seen.clear()
            parsed = sp.parse_screenplay(r["script"])
            acts = [x for x in parsed["units"] if x["kind"] == "action"]
            assert len(acts) == len(seen)
            rows += [(r["movie_name"], k, raw) for k, raw in enumerate(seen)]
    finally:
        sp.clean_action = real
    return pd.DataFrame(rows, columns=["film", "k", "raw"])


def _first_cue(text: str) -> int:
    from scripts.breakdown import screenplay as sp
    pos = [m.start() for _, rx in sp._SHOT_SCALE + sp._SHOT_ANYCASE for m in rx.finditer(text)]
    return min(pos) if pos else -1


def slice_stats(split: str = "test") -> dict:
    u, s = load_units(split), load_scenes(split)
    du = pd.read_parquet(PREDS / f"{ERRORS_MODEL}_{split}_units.parquet")
    ds = pd.read_parquet(PREDS / f"{ERRORS_MODEL}_{split}_scenes.parquet")
    assert (u["film"].values == du["film"].values).all() and (u["i"].values == du["i"].values).all()
    out = {}
    # boundary: dialogue-to-dialogue cuts, and false breaks next to a found break
    g, d, cand = u["boundary"].values, du["boundary"].values, (u["i"] > 0).values
    film = u["film"].values
    same_prev = np.r_[False, film[1:] == film[:-1]]
    same_next = np.r_[film[1:] == film[:-1], False]
    kind = u["kind"].values
    dd = (kind == "dialogue") & np.r_[False, kind[:-1] == "dialogue"] & same_prev
    true_b = (g == 1) & cand
    tp, fp = true_b & (d == 1), (g == 0) & cand & (d == 1)
    next_to_tp = (np.r_[tp[1:], False] & same_next) | (np.r_[False, tp[:-1]] & same_prev)
    headless = s["int_ext"].isna() & s["tod"].isna() & (s["scene"] > 0)
    out["boundary"] = {
        "true_breaks": int(true_b.sum()), "missed": int((true_b & (d == 0)).sum()),
        "dialogue_to_dialogue_breaks": int((true_b & dd).sum()), "dialogue_to_dialogue_found": int((tp & dd).sum()),
        "recall_elsewhere": round(float((tp & ~dd).sum() / (true_b & ~dd).sum()), 4),
        "false_breaks": int(fp.sum()), "false_breaks_next_to_found_break": int((fp & next_to_tp).sum()),
        "scenes_with_heading_lacking_int_ext_and_time": int(headless.sum()),
    }
    # scene labels: text length, time words, persistence across neighbouring scenes
    prev_ok = s["film"].eq(s["film"].shift())
    has_time = s["text"].str.contains(TIME_WORDS)
    length = s["text"].str.len()
    for col in ("int_ext", "tod"):
        lab = s[col].notna()
        wrong = lab & (s[col] != ds[col])
        prev_gold, prev_pred = s[col].shift(), ds[col].shift()
        both = lab & prev_ok & prev_gold.notna()
        rec = {"n": int(lab.sum()), "errors": int(wrong.sum()),
               "error_rate_by_length": {f"{lo}-{hi}": {"n": int((lab & length.between(lo, hi - 1)).sum()),
                                                       "error": round(float(wrong[lab & length.between(lo, hi - 1)].mean()), 4)}
                                        for lo, hi in [(0, 100), (100, 300), (300, 1000), (1000, 10**9)]},
               "same_as_previous_scene": round(float((s[col][both] == prev_gold[both]).mean()), 4)}
        if col == "tod":
            nc = both & ~has_time
            rec.update({"share_with_time_word": round(float(has_time[lab].mean()), 4),
                        "no_time_word": {"n": int(nc.sum()),
                                         "model_accuracy": round(float((s[col][nc] == ds[col][nc]).mean()), 4),
                                         "copy_previous_gold_accuracy": round(float((s[col][nc] == prev_gold[nc]).mean()), 4),
                                         "copy_previous_prediction_accuracy": round(float((s[col][nc] == prev_pred[nc]).mean()), 4)}})
        out[col] = rec
    # shot: where the camera word sits in the raw action line
    act = u[u["kind"] == "action"].copy()
    act["k"] = act.groupby("film").cumcount()
    raw = raw_action_text(split, set(act["film"]))
    act = act.reset_index().merge(raw, on=["film", "k"], how="left").set_index("index")
    lab = act["shot"].notna()
    wrong = lab & (du.loc[act.index, "shot"] != act["shot"])
    mid = lab & (act["raw"].map(_first_cue) >= MID_LINE_CHARS)
    out["shot"] = {"labeled": int(lab.sum()), "errors": int(wrong.sum()),
                   "cue_mid_line": {"n": int(mid.sum()), "errors": int(wrong[mid].sum()),
                                    "error": round(float(wrong[mid].mean()), 4)},
                   "cue_at_line_start": {"n": int((lab & ~mid).sum()), "error": round(float(wrong[lab & ~mid].mean()), 4)},
                   "medium_found": int(((act["shot"] == "medium") & (du.loc[act.index, "shot"] == "medium")).sum()),
                   "medium_total": int((act["shot"] == "medium").sum())}
    return out, (u, s, du, ds), act


def _pct(x: float) -> str:
    return f"{x:.0%}"


def write_errors(split: str = "test") -> Path:
    import time
    t0 = time.time()
    st, (u, s, du, ds), act = slice_stats(split)
    cu = pd.read_parquet(PREDS / f"classical_{split}_units.parquet")
    cs = pd.read_parquet(PREDS / f"classical_{split}_scenes.parquet")
    b, ie, tod, sh = st["boundary"], st["int_ext"], st["tod"], st["shot"]
    fill = {
        "dd_found": b["dialogue_to_dialogue_found"], "dd_total": f"{b['dialogue_to_dialogue_breaks']:,}",
        "other_recall_pct": _pct(b["recall_elsewhere"]), "double": f"{b['false_breaks_next_to_found_break']:,}",
        "fp": f"{b['false_breaks']:,}", "headless": f"{b['scenes_with_heading_lacking_int_ext_and_time']:,}",
        "short_err": f"{ie['error_rate_by_length']['0-100']['error']:.3f}",
        "long_err": f"{ie['error_rate_by_length']['1000-1000000000']['error']:.3f}",
        "ie_persist_pct": _pct(ie["same_as_previous_scene"]),
        "cue_pct": _pct(tod["share_with_time_word"]), "tod_persist_pct": _pct(tod["same_as_previous_scene"]),
        "copy_gold_pct": _pct(tod["no_time_word"]["copy_previous_gold_accuracy"]),
        "copy_pred_pct": _pct(tod["no_time_word"]["copy_previous_prediction_accuracy"]),
        "mid_err": f"{sh['cue_mid_line']['error']:.3f}", "start_err": f"{sh['cue_at_line_start']['error']:.3f}",
        "mid_errors": sh["cue_mid_line"]["errors"], "shot_errors": sh["errors"],
    }
    picks = []
    for p in PICKS:
        rec = {k: v for k, v in p.items() if k not in ("cause", "mitigation")}
        rec["cause"], rec["mitigation"] = p["cause"].format(**fill), p["mitigation"].format(**fill)
        rec["mitigation_tested"] = False
        if "i" in p:
            row = u.index[(u["film"] == p["film"]) & (u["i"] == p["i"])][0]
            col = "boundary" if p["head"] == "boundary" else "shot"
            rec.update(gold=u.at[row, col], pred=du.at[row, col], classical=cu.at[row, col],
                       context=_context(u, row, before=2, after=1))
            if p["head"] == "shot":
                rec["raw_line"] = act.at[row, "raw"]
                rec["context"] = [u.at[row, "text"]]
        else:
            row = s.index[(s["film"] == p["film"]) & (s["scene"] == p["scene"])][0]
            col = {"time_of_day": "tod"}.get(p["head"], p["head"])
            rec.update(gold=s.at[row, col], pred=ds.at[row, col], classical=cs.at[row, col],
                       context=[f"Scene before ({s.at[row - 1, col]}): " + s.at[row - 1, "text"][:300],
                                "> " + s.at[row, "text"][:300]])
        if p["head"] == "boundary":
            assert (rec["gold"], rec["pred"]) == ((1, 0) if p["kind"] == "missed break" else (0, 1)), p
        else:
            assert rec["gold"] != rec["pred"], p
        rec = {k: (v.item() if hasattr(v, "item") else v) for k, v in rec.items()}
        picks.append(rec)
    return save_results(
        "breakdown_errors", stage="breakdown", model=ERRORS_MODEL, split=split,
        n={"units": int(len(u)), "scenes": int(len(s)), "films": int(u["film"].nunique())},
        metrics={"slices": st, "mispredictions": picks},
        config={"mid_line_chars": MID_LINE_CHARS, "time_words": TIME_WORDS.pattern},
        code_files=["scripts/breakdown/error_analysis.py", "scripts/breakdown/screenplay.py"],
        seconds=time.time() - t0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["errors"]:
        path = write_errors(*sys.argv[2:])
        rec = json.loads(path.read_text())
        print(json.dumps(rec["metrics"]["slices"], indent=1))
        for m in rec["metrics"]["mispredictions"]:
            print(f"\n{m['number']}. {m['film']} {m['head']} gold={m['gold']} pred={m['pred']} classical={m['classical']}")
            print("  cause:", m["cause"]); print("  fix:", m["mitigation"])
        print(f"\n-> {path}")
    else:
        main(*sys.argv[1:])
