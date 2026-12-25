"""
Shotcheck, live-action: the five written-up mispredictions of the selected grader (ResNet-50 full
fine-tune) on the trailer test split, each with a cause and a mitigation (rubric: "Identify 5
specific mispredictions").

The saved test predictions (A100 run) are labels only, so the checkpoint is re-run here on the Mac
for softmax probabilities; the re-run must reproduce the saved labels before anything is read from
it. Each error also records what the classical model (HOG + SVM) and the zero-shot reference
(Qwen3-VL) said, so a shared mistake (hard frame or doubtful label) can be told from a ResNet one.

Steps:
  python -m scripts.shotcheck.live_errors look    every error on a captioned contact sheet (local only,
                                                 git-ignored: trailer frames never go in the repo)
  python -m scripts.shotcheck.live_errors write   slices + the five picks -> data/outputs/shotcheck_errors.json

The abstain cut-off for the "not sure" mitigation is picked on the validation split (hold back the
least confident ABSTAIN_SHARE of val frames) and only then applied to test.
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.shotcheck.anime_grader import captioned_sheet
from scripts.shotcheck.evaluate import MODELS_DIR, classical_row
from scripts.shotcheck.frames import load_frame, resolve_frame
from scripts.shotcheck.labels import SCALE5
from scripts.shotcheck.make_dataset import OUT_DIR, load_split
from scripts.shotcheck.scorecard import PRED_DIR, file_sha256, read_predictions
from src.almighty.runlog import save_results

MODEL = "resnet50_full"
CHECKPOINT = MODELS_DIR / f"shotcheck_{MODEL}.pt"
ABSTAIN_SHARE = 0.10
SHEET = OUT_DIR / "sheets" / "live_test_errors.jpg"
CODE_FILES = ["scripts/shotcheck/live_errors.py", "scripts/shotcheck/train_deep_learning.py",
              "scripts/shotcheck/frames.py"]

# Picked after reading the contact sheet of all errors, one per cause. Numbers in the text come from
# slices() through {fields}, never typed.
PICKS = [
    {"number": 1, "frame": "tt2114440_shot_0007_0", "kind": "not a shot",
     "cause": ("This is not a shot of anything. It is a black title card with a line of Turkish text, and the "
               "dataset labels it ECS anyway. The test set also holds a pure white frame labeled MS. With no person "
               "and no scene there is no size to read, and the model's confidence shows it: {p_pick} here, against "
               "a median of {med_correct} on frames it gets right."),
     "mitigation": ("Drop blank frames and title cards before training and testing. In the app, say \"not sure\" "
                    "instead of a size when confidence is low. A cut-off picked on the validation split to hold back "
                    "{abstain_val} of frames holds back {abstain_test} of test frames, which contain {caught} of the "
                    "{errors} errors, this card and the white frame among them.")},
    {"number": 2, "frame": "tt2089723_shot_0011_3", "kind": "the ECS/CS line",
     "cause": ("A face with the shoulders showing is labeled an extreme close-up. Our grader, the classical model "
               "and Qwen all call it a close-up. Where ECS stops and CS starts is a judgment call, and {ecs_cs} of "
               "the {errors} errors sit on that one line."),
     "mitigation": ("Grade at three sizes (close, medium, wide) wherever the shot plan only needs that, as the anime "
                    "grader already does; at three sizes {vanish} of the {errors} errors go away. For five sizes, "
                    "write the ECS rule down (for example, part of the face is cut off) and relabel the frames near "
                    "the line.")},
    {"number": 3, "frame": "tt2107648_shot_0036_3", "kind": "bodies hidden by a table",
     "cause": ("A family eats at a table, and the label is a full shot. The table hides everyone below the waist, "
               "so the picture looks like a medium shot, and Qwen calls it medium too. The label goes by how far "
               "back the camera is, with the whole table and the room in view, while the model can only measure how "
               "much body it sees. It is one of {confident} errors made with 0.9 confidence or more."),
     "mitigation": ("Teach the difference between a body hidden by furniture and a body cut by the frame edge. The "
                    "pose model in the reference stage already finds hips and knees, so the grader can be given "
                    "that signal and more seated group frames in train.")},
    {"number": 4, "frame": "tt2203939_shot_0046_3", "kind": "a person in a long shot",
     "cause": ("A beach with {beach_people} people on it, the tallest only {beach_h} of the picture height, is "
               "labeled a long shot and called a full shot. On the wide end the grader seems to decide by whether "
               "anyone is in the picture, not by how big they are: long shots with a person in them are wrong "
               "{ls_person} of the time (n={ls_person_n}), long shots without one only {ls_empty} (n={ls_empty_n}), "
               "and full shots without a person {fs_empty} (n={fs_empty_n})."),
     "mitigation": ("Give the grader the tallest person's height, which the reference stage's detector already "
                    "measures, and add long shots with people in them to train, so person size and not person "
                    "presence decides between FS and LS.")},
    {"number": 5, "frame": "tt2187114_shot_0020_3", "kind": "a doubtful label",
     "cause": ("A city skyline at dusk with one car on the highway is labeled a full shot. Our grader says long "
               "shot, and so does Qwen, which never saw these labels. On {qwen_agree} of the {errors} errors Qwen "
               "picks the same wrong answer as our grader, so some test labels are likely wrong rather than the "
               "model."),
     "mitigation": ("Have a person relabel those {qwen_agree} frames blind, the way the anime test labels were "
                    "checked, and report the score on both label sets. Until then the top of the results table "
                    "carries some label noise.")},
]


def probabilities(frames: pd.DataFrame, split: str = "test") -> np.ndarray:
    """Softmax over SCALE5 for every frame of a split, cached against the checkpoint hash."""
    sha = file_sha256(CHECKPOINT)
    cache = OUT_DIR / "predictions" / f"{MODEL}_{split}_probs.npz"
    test = frames
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if str(z["sha"]) == sha and list(z["paths"]) == list(test["path"]):
            return z["probs"]
    import torch
    from torch.utils.data import DataLoader

    from scripts.shotcheck.train_deep_learning import FrameDataset, build_transforms, load_checkpoint, pick_device
    device = pick_device()
    net, cfg = load_checkpoint(CHECKPOINT, device)
    net.eval()
    loader = DataLoader(FrameDataset(list(test["path"]), None, build_transforms(cfg["image_size"], False), None),
                        batch_size=64, shuffle=False, num_workers=0)
    out = []
    with torch.inference_mode():
        for images, _ in loader:
            out.append(torch.softmax(net(images.to(device)).float(), dim=1).cpu().numpy())
    probs = np.concatenate(out)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, probs=probs, paths=np.array(test["path"]), sha=sha)
    return probs


PEOPLE_CACHE = OUT_DIR / "predictions" / "test_people.csv"


def people(test: pd.DataFrame) -> pd.DataFrame:
    """Person boxes per frame from the reference stage's YOLOX-L detector (weights already cached):
    how many people, and the tallest one's height as a share of the picture (black bars trimmed)."""
    if PEOPLE_CACHE.exists():
        cached = pd.read_csv(PEOPLE_CACHE)
        if list(cached["path"]) == list(test["path"]):
            return cached
    from scripts.reference.people import PeopleFinder
    finder = PeopleFinder()
    rows = []
    for path in test["path"]:
        rgb = load_frame(resolve_frame(path), trim_bars=True)
        boxes, _ = finder.boxes(rgb)
        heights = (boxes[:, 3] - boxes[:, 1]) / rgb.shape[0] if len(boxes) else np.array([0.0])
        rows.append({"path": path, "people": int(len(boxes)), "tallest": round(float(heights.max()), 4)})
    out = pd.DataFrame(rows)
    out.to_csv(PEOPLE_CACHE, index=False)
    return out


def has_bars(path: str) -> bool:
    full = resolve_frame(path)
    return load_frame(full, trim_bars=True).shape[:2] != load_frame(full, trim_bars=False).shape[:2]


def table() -> pd.DataFrame:
    test = load_split("test")
    saved, _ = read_predictions(MODEL, test, PRED_DIR, "test")
    probs = probabilities(test, "test")
    rerun = [SCALE5[i] for i in probs.argmax(1)]
    classical = classical_row(test)[0]
    qwen = read_predictions("vlm_qwen3vl", test, PRED_DIR, "test")
    df = test.assign(pred=saved, rerun=rerun, classical=classical,
                     qwen=qwen[0] if qwen else None,
                     p_pred=[probs[k, SCALE5.index(p)] for k, p in enumerate(saved)],
                     p_label=[probs[k, SCALE5.index(t)] for k, t in enumerate(test["label5"])],
                     p_max=probs.max(1))
    df["wrong"] = df["pred"] != df["label5"]
    df["apart"] = [abs(SCALE5.index(p) - SCALE5.index(t)) for p, t in zip(df["pred"], df["label5"])]
    df["bars"] = [has_bars(p) for p in df["path"]]
    gray = [load_frame(resolve_frame(p)).astype(np.float32).mean(2) for p in df["path"]]
    df["blank"] = [float(g.std()) < 2.0 for g in gray]
    return df.merge(people(test), on="path", how="left")


def slices(df: pd.DataFrame) -> dict:
    w = df[df["wrong"]]
    agree = float((df["rerun"] == df["pred"]).mean())
    out = {
        "frames": len(df), "films": int(df["film"].nunique()), "errors": int(len(w)),
        "rerun_matches_saved_labels": round(agree, 4),
        "one_size_off": int((w["apart"] == 1).sum()),
        "errors_by_true_size": {k: int((w["label5"] == k).sum()) for k in SCALE5},
        "frames_by_true_size": {k: int((df["label5"] == k).sum()) for k in SCALE5},
        "pairs": Counter(f"{a}->{b}" for a, b in zip(w["label5"], w["pred"])).most_common(),
        "classical_same_wrong_label": int((w["classical"] == w["pred"]).sum()),
        "classical_also_wrong": int((w["classical"] != w["label5"]).sum()),
        "confidence": {"median_p_max_correct": round(float(df.loc[~df["wrong"], "p_max"].median()), 4),
                       "median_p_max_wrong": round(float(w["p_max"].median()), 4)},
        "letterbox": {"frames": int(df["bars"].sum()),
                      "error_with_bars": round(float(df.loc[df["bars"], "wrong"].mean()), 4),
                      "error_without_bars": round(float(df.loc[~df["bars"], "wrong"].mean()), 4)},
    }
    if df["qwen"].notna().all():
        out["qwen_also_wrong"] = int((w["qwen"] != w["label5"]).sum())
        out["qwen_agrees_with_resnet"] = int((w["qwen"] == w["pred"]).sum())
    return out


def abstain(df: pd.DataFrame) -> dict:
    """Cut-off from val (hold back the least confident ABSTAIN_SHARE), then applied to test."""
    val = load_split("val")
    cut = float(np.quantile(probabilities(val, "val").max(1), ABSTAIN_SHARE))
    held = df["p_max"] < cut
    return {"cutoff_from_val": round(cut, 4), "val_share_held": ABSTAIN_SHARE,
            "test_share_held": round(float(held.mean()), 4), "test_frames_held": int(held.sum()),
            "errors_held": int((held & df["wrong"]).sum()),
            "error_rate_on_kept": round(float(df.loc[~held, "wrong"].mean()), 4),
            "held_frames": list(df.loc[held, "path"].map(lambda p: Path(p).stem))}


def wide_shortcut(df: pd.DataFrame) -> dict:
    out = {}
    for size in ("LS", "FS"):
        d = df[df["label5"] == size]
        for name, mask in (("with_person", d["people"] > 0), ("no_person", d["people"] == 0)):
            out[f"{size}_{name}"] = {"n": int(mask.sum()), "error": round(float(d.loc[mask, "wrong"].mean()), 4)}
    return out


def look() -> Path:
    df = table()
    st = slices(df)
    print(json.dumps(st, indent=1))
    w = df[df["wrong"]].sort_values(["label5", "p_pred"], ascending=[True, False])
    items = [(resolve_frame(r.path),
              f"#{k} {Path(r.path).stem} {r.label5}->{r.pred} p={r.p_pred:.2f}\n"
              f"hog {r.classical} qwen {r.qwen}{' bars' if r.bars else ''}")
             for k, r in enumerate(w.itertuples(), 1)]
    sheet = captioned_sheet(items, SHEET, cols=6, thumb=(320, 180))
    w.assign(k=range(1, len(w) + 1))[["k", "path", "film", "label5", "pred", "p_pred", "p_label", "classical",
                                       "qwen", "bars", "apart"]].to_csv(SHEET.with_suffix(".csv"), index=False)
    print(f"-> {sheet}")
    return sheet


def write() -> Path:
    t0 = time.time()
    df = table()
    st = slices(df)
    st["abstain"] = abstain(df)
    st["wide_shortcut"] = wide_shortcut(df)
    st["errors_with_confidence_0.9_or_more"] = int((df["wrong"] & (df["p_pred"] >= 0.9)).sum())
    to3 = {"ECS": "close", "CS": "close", "MS": "medium", "FS": "wide", "LS": "wide"}
    st["errors_at_3_sizes"] = int((df["pred"].map(to3) != df["label3"]).sum())
    st["ecs_cs_errors"] = int((df["wrong"] & df["label5"].isin(["ECS", "CS"]) & df["pred"].isin(["ECS", "CS"])).sum())
    st["blank_frames"] = list(df.loc[df["blank"], "path"].map(lambda p: Path(p).stem))
    df["stem"] = df["path"].map(lambda p: Path(p).stem)
    row = df.set_index("stem")
    beach = row.loc["tt2203939_shot_0046_3"]
    ws = st["wide_shortcut"]
    fill = {
        "med_correct": f"{st['confidence']['median_p_max_correct']:.2f}",
        "abstain_val": f"{ABSTAIN_SHARE:.0%}", "abstain_test": f"{st['abstain']['test_share_held']:.0%}",
        "caught": st["abstain"]["errors_held"], "errors": st["errors"],
        "ecs_cs": st["ecs_cs_errors"], "vanish": st["errors"] - st["errors_at_3_sizes"],
        "confident": st["errors_with_confidence_0.9_or_more"],
        "beach_people": int(beach["people"]), "beach_h": f"{beach['tallest']:.0%}",
        "ls_person": f"{ws['LS_with_person']['error']:.0%}", "ls_person_n": ws["LS_with_person"]["n"],
        "ls_empty": f"{ws['LS_no_person']['error']:.0%}", "ls_empty_n": ws["LS_no_person"]["n"],
        "fs_empty": f"{ws['FS_no_person']['error']:.0%}", "fs_empty_n": ws["FS_no_person"]["n"],
        "qwen_agree": st["qwen_agrees_with_resnet"],
    }
    held = set(st["abstain"]["held_frames"])
    picks = []
    for p in PICKS:
        r = row.loc[p["frame"]]
        assert r["wrong"], p["frame"]
        rec = {"number": p["number"], "frame": p["frame"], "path": r["path"], "film": r["film"], "kind": p["kind"],
               "label": r["label5"], "pred": r["pred"], "confidence": round(float(r["p_pred"]), 4),
               "p_label": round(float(r["p_label"]), 4), "classical": r["classical"], "qwen": r["qwen"],
               "people": int(r["people"]), "tallest_person": float(r["tallest"]),
               "classes_apart": int(r["apart"]), "held_by_abstain": p["frame"] in held,
               "cause": p["cause"].format(p_pick=f"{r['p_pred']:.2f}", **fill),
               "mitigation": p["mitigation"].format(**fill), "mitigation_tested": p["number"] == 1}
        picks.append(rec)
    assert picks[0]["held_by_abstain"] and all(b in held for b in st["blank_frames"]), "abstain claim in pick 1"
    return save_results(
        "shotcheck_errors", stage="shotcheck", model=MODEL, split="test",
        n={"frames": st["frames"], "films": st["films"], "wrong": st["errors"]},
        metrics={"slices": st, "mispredictions": picks},
        config={"abstain_share_on_val": ABSTAIN_SHARE, "blank_rule": "grayscale std < 2",
                "people": "YOLOX-L person boxes (reference stage), black bars trimmed",
                "probabilities": "checkpoint re-run on the Mac; must reproduce the saved A100 labels"},
        code_files=CODE_FILES, seed=0, seconds=time.time() - t0)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "look"
    path = {"look": look, "write": write}[step]()
    if step == "write":
        rec = json.loads(path.read_text())
        print(json.dumps({k: v for k, v in rec["metrics"]["slices"].items() if k not in ("pairs",)}, indent=1)[:2500])
        for m in rec["metrics"]["mispredictions"]:
            print(f"\n{m['number']}. {m['frame']} {m['label']}->{m['pred']} p={m['confidence']} hog {m['classical']} qwen {m['qwen']}")
            print("  cause:", m["cause"]); print("  fix:", m["mitigation"])
        print(f"\n-> {path}")
