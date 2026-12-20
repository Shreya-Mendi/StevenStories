"""
Shotcheck, anime extension: how far Claude's labels can be trusted, and the labeled splits.

Agreement is measured on the anime test split, where Shreya labeled blind:
  - Cohen's kappa on the 5 classes, over frames neither labeler dropped. Kappa rather than accuracy
    because it discounts agreement expected by chance under each labeler's class mix (with an
    imbalanced mix, two labelers agree often by luck).
  - linear-weighted kappa on the 5 classes. The classes are ordered (ECS < CS < MS < FS < LS), so a
    one-class miss (MS vs FS) costs less than a far one (MS vs LS). Reported next to the gate metric,
    never in place of it: the gate stays unweighted kappa_5, set before any labels were seen.
  - a seeded bootstrap 95% range on both kappas (frames resampled with replacement), since ~70-80
    test frames leave kappa uncertain by about +-0.13.
  - kappa on the 3 coarse classes (what the anime stills are graded on).
  - how many classes apart each disagreement is (0, 1, 2+).
  - drop agreement, and the 6x6 confusion matrix with DROP as a class.
TRUST_KAPPA is the line for training on Claude's labels: 0.7 on the 5 classes, around where kappa is
read as substantial agreement. Below it the train split needs her labels too (or fewer, coarser classes).

Labeled splits (data/processed/shotcheck/anime_{train,val,test}.csv, same schema as the trailer splits):
  test       Shreya's label. Frames she dropped are removed. Unsure frames are kept (flag in label_raw).
             labels_shreya_revisions.csv, when present, replaces her blind label on the frames she
             revised after reviewing disagreements (2026-12-18: all 25, to Claude's label). Agreement
             is always computed on her blind labels, never the revised ones.
  train/val  Claude's label, frames it dropped or failed on removed. Built only when kappa passes,
             unless --force.

Writes data/outputs/anime_label_agreement.json and the three split CSVs.

--score PILOT_CSV scores one pilot run (labels_claude_pilot_<run>.csv) against her labels on the test
frames both have, with and without the frames she marked unsure, and writes
data/outputs/anime_label_agreement_pilot_<run>.json. It builds no splits. It prints the summary
numbers only, not the confusion matrix, so the printout cannot steer her remaining test labels.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from scripts.shotcheck.anime_catalog import OUT as ANIME_DIR
from scripts.shotcheck.labels import SCALE3, SCALE5, scale5_to_scale3
from scripts.shotcheck.make_dataset import COLUMNS, OUT_DIR as SHOTCHECK_DIR
from src.almighty.runlog import save_results

TRUST_KAPPA = 0.7
CHOICES = SCALE5 + ["DROP"]
BOOT = 2000
SEED = 0
PILOT_PREFIX = "labels_claude_pilot_"


def latest(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.drop_duplicates("post_id", keep="last").set_index("post_id")


def kappa_ci(h: pd.Series, m: pd.Series, weights: str | None = None, n_boot: int = BOOT,
             seed: int = SEED) -> list[float]:
    """Percentile bootstrap 95% range of 5-class kappa: resample frames with replacement."""
    h, m = h.to_numpy(), m.to_numpy()
    rng = np.random.default_rng(seed)
    ks = []
    with warnings.catch_warnings():         # a resample can hold one class only: kappa is nan, skipped below
        warnings.simplefilter("ignore")
        for _ in range(n_boot):
            i = rng.integers(0, len(h), len(h))
            ks.append(cohen_kappa_score(h[i], m[i], labels=SCALE5, weights=weights))
    lo, hi = np.nanpercentile(ks, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def agreement(human: pd.Series, model: pd.Series) -> dict:
    """human, model: label per post_id (ECS..LS or DROP). Only frames both labeled are compared."""
    both = pd.concat({"h": human, "m": model}, axis=1, join="inner").dropna()
    both = both[both["h"].isin(CHOICES) & both["m"].isin(CHOICES)]
    kept = both[(both["h"] != "DROP") & (both["m"] != "DROP")]
    out = {
        "frames_compared": int(len(both)),
        "frames_both_kept": int(len(kept)),
        "dropped_by_human_only": int(((both["h"] == "DROP") & (both["m"] != "DROP")).sum()),
        "dropped_by_model_only": int(((both["m"] == "DROP") & (both["h"] != "DROP")).sum()),
        "dropped_by_both": int(((both["h"] == "DROP") & (both["m"] == "DROP")).sum()),
        "confusion_6x6": {"labels": CHOICES, "rows_human_cols_model":
                          confusion_matrix(both["h"], both["m"], labels=CHOICES).tolist()},
    }
    if len(kept) >= 2:
        h3, m3 = kept["h"].map(scale5_to_scale3), kept["m"].map(scale5_to_scale3)
        apart = (kept["h"].map(SCALE5.index) - kept["m"].map(SCALE5.index)).abs()
        out.update(
            accuracy_5=round(float((kept["h"] == kept["m"]).mean()), 4),
            kappa_5=round(float(cohen_kappa_score(kept["h"], kept["m"], labels=SCALE5)), 4),
            kappa_5_ci95=kappa_ci(kept["h"], kept["m"]),
            weighted_kappa_5=round(float(cohen_kappa_score(kept["h"], kept["m"], labels=SCALE5,
                                                           weights="linear")), 4),
            weighted_kappa_5_ci95=kappa_ci(kept["h"], kept["m"], weights="linear"),
            classes_apart={"0": int((apart == 0).sum()), "1": int((apart == 1).sum()),
                           "2+": int((apart >= 2).sum())},
            accuracy_3=round(float((h3 == m3).mean()), 4),
            kappa_3=round(float(cohen_kappa_score(h3, m3, labels=SCALE3)), 4),
            human_class_counts=kept["h"].value_counts().reindex(SCALE5, fill_value=0).to_dict(),
            model_class_counts=kept["m"].value_counts().reindex(SCALE5, fill_value=0).to_dict(),
        )
    return out


def labeled_split(frames: pd.DataFrame, labels: pd.DataFrame, unsure_col: str | None = None) -> pd.DataFrame:
    """frames: frames_<split>.csv rows; labels: indexed by post_id with a `label` column."""
    lab = labels.reindex(frames["shot"].to_numpy())
    keep = lab["label"].isin(SCALE5).to_numpy()
    out = frames[keep].copy()
    lab = lab[keep]
    out["label5"] = lab["label"].to_numpy()
    out["label3"] = out["label5"].map(scale5_to_scale3)
    raw = lab["label"].astype(str)
    if unsure_col and unsure_col in lab:
        raw = np.where(lab[unsure_col].fillna(0).astype(int) == 1, raw + "?", raw)
    out["label_raw"] = raw
    return out[COLUMNS].reset_index(drop=True)


SUMMARY = ("frames_compared", "frames_both_kept", "kappa_5", "kappa_5_ci95", "weighted_kappa_5",
           "weighted_kappa_5_ci95", "kappa_3", "accuracy_5", "accuracy_3", "classes_apart",
           "dropped_by_human_only", "dropped_by_model_only", "dropped_by_both")


def score(human: pd.DataFrame, pilot_csv: Path) -> dict:
    """Agreement of one pilot run with her test labels. human: latest() of her labels, test frames only."""
    t0 = time.time()
    run = pilot_csv.stem.removeprefix(PILOT_PREFIX)
    model = latest(pilot_csv)
    sure = human[human["unsure"].fillna(0).astype(int) == 0] if "unsure" in human else human
    agree, agree_sure = agreement(human["label"], model["label"]), agreement(sure["label"], model["label"])
    report = {"run": run, "pilot_csv": pilot_csv.name, "trust_kappa": TRUST_KAPPA,
              "passes_gate": bool(agree.get("kappa_5", 0) >= TRUST_KAPPA),
              "agreement_on_test": agree, "agreement_without_unsure": agree_sure}
    save_results(f"anime_label_agreement_pilot_{run}", stage="shotcheck", model="anime_labels", split="test",
                 n={"compared": agree["frames_compared"], "both_kept": agree["frames_both_kept"]},
                 metrics={k: agree.get(k) for k in ("kappa_5", "weighted_kappa_5", "kappa_3", "accuracy_5")},
                 seed=SEED, config={"bootstrap_resamples": BOOT, "kappa_weights": "linear"},
                 code_files=[__file__], seconds=time.time() - t0, extra=report)
    return report


def revise(human: pd.DataFrame, revisions_path: Path) -> tuple[pd.DataFrame, int]:
    """Her labels after review. A revisions row replaces her blind label on that frame; its unsure flag
    is cleared, since the label was decided on review. Never use the result for agreement."""
    if not Path(revisions_path).exists():
        return human, 0
    rev = pd.read_csv(revisions_path).set_index("post_id")
    rev = rev[rev.index.isin(human.index)]
    out = human.copy()
    out.loc[rev.index, "label"] = rev["label"]
    if "unsure" in out:
        out.loc[rev.index, "unsure"] = 0
    return out, int(len(rev))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default=str(ANIME_DIR / "labels_shreya.csv"))
    ap.add_argument("--model", default=str(ANIME_DIR / "labels_claude.csv"))
    ap.add_argument("--force", action="store_true", help="build train/val even if kappa is under TRUST_KAPPA")
    ap.add_argument("--score", metavar="PILOT_CSV", help="score one pilot run; builds no splits")
    ap.add_argument("--revisions", help="her post-review label changes (default labels_shreya_revisions.csv)")
    args = ap.parse_args(argv)
    t0 = time.time()
    human = latest(args.human)
    test = pd.read_csv(ANIME_DIR / "frames_test.csv")
    human = human[human.index.isin(test["shot"])]
    if args.score:
        rep = score(human, Path(args.score))
        print(json.dumps({"run": rep["run"], "passes_gate": rep["passes_gate"],
                          **{k: rep["agreement_on_test"].get(k) for k in SUMMARY},
                          "without_unsure": {k: rep["agreement_without_unsure"].get(k) for k in SUMMARY[:7]}},
                         indent=1))
        return
    model = latest(args.model)
    agree = agreement(human["label"], model["label"])
    trusted = agree.get("kappa_5", 0) >= TRUST_KAPPA
    SHOTCHECK_DIR.mkdir(parents=True, exist_ok=True)
    final, n_revised = revise(human, args.revisions or ANIME_DIR / "labels_shreya_revisions.csv")
    built = {"test": labeled_split(test, final, unsure_col="unsure")}
    if trusted or args.force:
        for split in ("train", "val"):
            built[split] = labeled_split(pd.read_csv(ANIME_DIR / f"frames_{split}.csv"), model)
    for split, df in built.items():
        df.to_csv(SHOTCHECK_DIR / f"anime_{split}.csv", index=False)
    report = {"trust_kappa": TRUST_KAPPA, "trusted": bool(trusted), "forced": bool(args.force and not trusted),
              "agreement_on_test": agree,
              "test_labels": f"her blind labels, revised on {n_revised} frames after reviewing disagreements",
              "revised_frames": n_revised,
              "split_sizes": {s: int(len(d)) for s, d in built.items()},
              "split_class_counts": {s: d["label5"].value_counts().reindex(SCALE5, fill_value=0).to_dict()
                                     for s, d in built.items()}}
    save_results("anime_label_agreement", stage="shotcheck", model="anime_labels", split="test",
                 n={"compared": agree["frames_compared"], "both_kept": agree["frames_both_kept"]},
                 metrics={k: agree.get(k) for k in ("kappa_5", "kappa_3", "accuracy_5", "accuracy_3")},
                 code_files=[__file__], seconds=time.time() - t0, extra=report)
    print(report)


if __name__ == "__main__":
    main()
