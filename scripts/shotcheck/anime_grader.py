"""
Shotcheck, anime mode: the grader that checks shot size on anime frames (plan approved 2026-12-18).

Question: does the live-action grader work on anime as it is, and how much anime training closes
the gap? Everything runs on the Mac (Apple GPU), so the studio-owned frames never leave the machine.

Steps, in this order. Each writes data/outputs/shotcheck_anime_<step>.json and is skipped when that
file exists (--force redoes it). Training runs inside a step are resumable on their own too.
  look        class mix per split, Claude's confident flag by class, frame shapes; a 5-per-class sheet
  baselines   naive class prior and HOG + HSV LinearSVC, fit on anime train, C tuned on anime val
  zeroshot    the live-action ResNet on anime val with no training, plain and with AdaBN
  sweep       fine-tune from the live-action checkpoint in the 3 freeze modes at the live-action LRs
  lr          the winning mode at 3x lower and 3x higher LR; the best of the three is the selected model
  seed        the selected run again with seed 1 (run-to-run noise; the selection does not change)
  test        every row once on the same anime test frames, scored against the final labels and
              against Shreya's blind labels, plus the selected model on the live-action test
  errors      the selected model's test mispredictions as a captioned sheet, to pick 5 from
  experiment  live-action init vs ImageNet init on nested, stratified slices of anime train

Selection uses val macro-F1 on 5 classes, never test; test is read only in the test step.
Course concepts: transfer learning with partial freezing (CV I) and sequential transfer across
domains (ImageNet -> live-action -> anime); LR as the key hyperparameter (Neural Networks);
class-weighted loss for imbalance (NLP I); AdaBN as an unsupervised domain-adaptation diagnostic;
a learning curve for data efficiency.

Frame sheets go to data/processed/anime/sheets/ (git-ignored): studio frames never enter the repo.
Run:  .venv/bin/python -m scripts.shotcheck.anime_grader [--steps look baselines ...] [--force]
"""

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from scripts.shotcheck import train_classical
from scripts.shotcheck.anime_catalog import OUT as ANIME_DIR
from scripts.shotcheck.anime_labels import latest
from scripts.shotcheck.features import CACHE_DIR, featurize_path, split_features
from scripts.shotcheck.frames import resolve_frame
from scripts.shotcheck.labels import SCALE5
from scripts.shotcheck.make_dataset import load_split
from scripts.shotcheck.optimize import GRID, select
from scripts.shotcheck.scorecard import PRED_DIR, file_sha256, read_predictions, score, write_predictions
from scripts.shotcheck.train_naive import ClassPriorGuesser
from src.almighty.runlog import OUTPUTS, ROOT, save_results

DOMAIN = "anime"
SPLITS = {"train": "anime_train", "val": "anime_val", "test": "anime_test"}
STEPS = ["look", "baselines", "zeroshot", "sweep", "lr", "seed", "test", "errors", "experiment"]
SEED = 0
# The Mac has 16 GB of shared memory; full fine-tuning at batch 32 used 6.7 GB (timed 2026-12-18).
# The live-action A100 runs used 64.
BATCH = 32
# 8 workers stalled the Mac on 2026-12-18: train and val loaders together kept 16 processes with
# torch loaded, swap reached 19.8 of 20.5 GB and an epoch stopped finishing. Loading is not the
# bottleneck (a full-mode step takes ~2.5 s per batch of 32), so 4 is enough.
WORKERS = 4
TAG = "la"                                   # runs that start from the live-action checkpoint
# Anime train is ~6x smaller than live-action train, so the C grid reaches further both ways.
# First run (2026-12-18) peaked on the top edge, C=0.1, so the grid was extended to 1.
C_GRID = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
SUBSETS = [250, 500, 1000]                   # plus the whole train split
MAX_LR_EXTEND = 2
MAX_EPOCHS, MAX_PATIENCE = 40, 8             # caps for the small slices (see budget())
MODELS_DIR = ROOT / "models"
NAIVE_PATH = MODELS_DIR / "shotcheck_anime_naive.json"
CLASSICAL_PATH = MODELS_DIR / "shotcheck_anime_classical.joblib"
ADABN_PATH = MODELS_DIR / "shotcheck_anime_adabn_bn_stats.pt"
SHEETS = ANIME_DIR / "sheets"
NOTES_PATH = ANIME_DIR / "misprediction_notes.csv"
CODE_FILES = ["scripts/shotcheck/anime_grader.py", "scripts/shotcheck/train_deep_learning.py",
              "scripts/shotcheck/train_classical.py", "scripts/shotcheck/train_naive.py",
              "scripts/shotcheck/features.py", "scripts/shotcheck/frames.py", "scripts/shotcheck/labels.py",
              "scripts/shotcheck/scorecard.py", "scripts/shotcheck/optimize.py"]


# --- small helpers ---------------------------------------------------------------------------

def split(name: str) -> pd.DataFrame:
    return load_split(SPLITS[name])


def out_path(step: str) -> Path:
    return OUTPUTS / f"shotcheck_{DOMAIN}_{step}.json"


def read(step: str) -> dict:
    return json.loads(out_path(step).read_text())


def rel(path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))


def save(step: str, **kw) -> Path:
    return save_results(f"shotcheck_{DOMAIN}_{step}", stage="shotcheck", code_files=CODE_FILES, **kw)


def live_action_checkpoint() -> tuple[Path, str]:
    """The live-action model selected on val (shotcheck_dl_selection.json), sha256-checked."""
    sel = json.loads((OUTPUTS / "shotcheck_dl_selection.json").read_text())["metrics"]
    mode = sel["selected"]
    from scripts.shotcheck.train_deep_learning import checkpoint_path
    path = checkpoint_path(mode)
    if file_sha256(path) != sel["by_mode"][mode]["checkpoint_sha256"]:
        raise ValueError(f"{path} does not match the sha256 in shotcheck_dl_selection.json")
    return path, mode


def nested_subset(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """n frames, stratified by class, nested: a smaller n is always a subset of a larger one.
    One seeded permutation per class; slice k takes its first round(n * class share) frames."""
    rng = np.random.default_rng(seed)
    keep = []
    for c in SCALE5:
        idx = df.index[df["label5"] == c].to_numpy()
        keep += list(rng.permutation(idx)[:round(n * len(idx) / len(df))])
    return df.loc[sorted(keep)]


def budget(n: int, n_full: int) -> tuple[int, int]:
    """(max epochs, patience) for a train slice of n frames. A fixed epoch count would give a
    250-frame slice ~1/9 of the optimizer steps of the full split, so both scale up as the slice
    shrinks (15 epochs and patience 3 at full size, the live-action recipe), capped."""
    scale = n_full / n
    return min(MAX_EPOCHS, round(15 * scale)), min(MAX_PATIENCE, max(3, round(3 * scale)))


def base_cfg(**kw):
    from scripts.shotcheck.train_deep_learning import TrainConfig
    return TrainConfig(**{"domain": DOMAIN, "batch_size": BATCH, "num_workers": WORKERS, "seed": SEED, **kw})


def run_log_path(run_name: str) -> Path:
    return OUTPUTS / f"shotcheck_{DOMAIN}_deep_learning_train_{run_name}.json"


def run(cfg, train_df: pd.DataFrame | None = None) -> dict:
    """One training run, or the record of the same run if it already finished (same config)."""
    from scripts.shotcheck.train_deep_learning import train
    log = run_log_path(cfg.run_name)
    want = json.loads(json.dumps(asdict(cfg)))
    if log.exists():
        rec = json.loads(log.read_text())
        if rec["config"] == want:
            print(f"{cfg.run_name}: already ran, val macro-F1 {rec['metrics']['best_val_macro_f1']:.4f}")
            return summarize(rec)
        print(f"{cfg.run_name}: earlier log has other settings, training again")
    print(f"\n=== {cfg.name}: lr {cfg.lr:g}, init {cfg.init_checkpoint or 'ImageNet'} ===")
    train(cfg, split("train") if train_df is None else train_df, split("val"))
    return summarize(json.loads(log.read_text()))


def summarize(rec: dict) -> dict:
    cfg = rec["config"]
    return {"run_name": cfg["freeze"] + (f"_{cfg['tag']}" if cfg["tag"] else ""), "freeze": cfg["freeze"],
            "lr": cfg["lr"], "seed": cfg["seed"], "train_frames": rec["n"]["train_frames"],
            "best_val_macro_f1": rec["metrics"]["best_val_macro_f1"],
            "best_val_accuracy": rec["metrics"]["val"]["scale5"]["accuracy"],
            "best_val_macro_f1_3": rec["metrics"]["val"]["scale3"]["macro_f1"],
            "epochs_run": rec.get("epochs_run"), "params": rec.get("params"),
            "checkpoint": rec.get("checkpoint"), "checkpoint_sha256": rec.get("checkpoint_sha256"),
            "seconds": rec.get("seconds")}


def eval_loader(df: pd.DataFrame, image_size, labels: bool = True):
    from torch.utils.data import DataLoader
    from scripts.shotcheck.train_deep_learning import FrameDataset, build_transforms
    return DataLoader(FrameDataset(list(df["path"]), list(df["label5"]) if labels else None,
                                   build_transforms(image_size, False)),
                      batch_size=64, shuffle=False, num_workers=WORKERS)


def captioned_sheet(items: list[tuple[Path, str]], path: Path, cols: int = 5, thumb=(256, 144)) -> Path:
    """Frames in a grid, each with a caption under it."""
    w, h = thumb
    cap = 30
    rows = max(1, math.ceil(len(items) / cols))
    sheet = Image.new("RGB", (cols * (w + 6), rows * (h + cap + 6)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (p, text) in enumerate(items):
        r, c = divmod(i, cols)
        x, y = c * (w + 6), r * (h + cap + 6)
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail(thumb)
            sheet.paste(im, (x, y))
        draw.text((x + 2, y + h + 2), text, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=85)
    return path


# --- steps -----------------------------------------------------------------------------------

def look() -> dict:
    """Data look before any model: class mix, franchise caps, frame shapes, Claude's confidence."""
    t0 = time.time()
    frames = {k: split(k) for k in SPLITS}
    claude = latest(ANIME_DIR / "labels_claude.csv")
    report = {}
    for k, df in frames.items():
        sizes = Counter()
        for p in df["path"]:
            with Image.open(resolve_frame(p)) as im:
                sizes[im.size] += 1
        share43 = sum(v for (w, h), v in sizes.items() if abs(w / h - 4 / 3) < 0.05) / len(df)
        counts = df["label5"].value_counts().reindex(SCALE5, fill_value=0)
        per_film = df["film"].value_counts()
        report[k] = {"frames": len(df), "franchises": int(df["film"].nunique()),
                     "max_frames_per_franchise": int(per_film.max()),
                     "top10_franchise_share": round(float(per_film.head(10).sum() / len(df)), 3),
                     "class_counts": {c: int(v) for c, v in counts.items()},
                     "class_share": {c: round(float(v / len(df)), 3) for c, v in counts.items()},
                     "label3_counts": {c: int(v) for c, v in df["label3"].value_counts().items()},
                     "share_4x3": round(share43, 3),
                     "sizes_top5": {f"{w}x{h}": v for (w, h), v in sizes.most_common(5)}}
    tr = frames["train"].join(claude[["confident", "reason"]], on="shot")
    report["claude_confident_share_by_class_train"] = {
        c: round(float(tr.loc[tr["label5"] == c, "confident"].mean()), 3) for c in SCALE5}
    samples = [tr[tr["label5"] == c].sample(1, random_state=SEED).iloc[0] for c in SCALE5]
    report["samples"] = [{"post_id": int(s["shot"]), "franchise": s["film"], "label": s["label5"],
                          "claude_reason": s["reason"]} for s in samples]
    rows = [(c, [resolve_frame(p) for p in tr[tr["label5"] == c].sample(5, random_state=SEED)["path"]])
            for c in SCALE5]
    from scripts.shotcheck.inspect_data import contact_sheet
    sheet = SHEETS / "anime_train_samples.jpg"
    contact_sheet(rows, sheet)
    save("look", model="none", split="all", n={k: len(v) for k, v in frames.items()}, metrics=report,
         seed=SEED, seconds=time.time() - t0, extra={"sheet": rel(sheet)})
    for k in SPLITS:
        print(k, report[k]["frames"], report[k]["class_counts"], "4:3", report[k]["share_4x3"])
    print("Claude confident by class (train):", report["claude_confident_share_by_class_train"])
    for s in report["samples"]:
        print(f"  {s['label']:3s} {s['post_id']} {s['franchise']}: {s['claude_reason']}")
    print(f"sheet -> {sheet}")
    return report


def baselines() -> dict:
    """Naive (class prior from anime train) and classical (HOG + HSV, LinearSVC, C tuned on val)."""
    t0 = time.time()
    train_df, val_df = split("train"), split("val")
    naive = ClassPriorGuesser().fit(list(train_df["label5"]))
    naive.save(NAIVE_PATH)
    naive_val = score(list(val_df["label5"]), naive.predict(len(val_df), SEED))
    X_tr, y_tr = split_features(train_df, CACHE_DIR / "anime_train.npz")
    X_va, y_va = split_features(val_df, CACHE_DIR / "anime_val.npz")
    pipe, C, table = train_classical.tune(X_tr, y_tr, X_va, y_va, grid=C_GRID, seed=SEED)
    # A fit whose solver stopped at MAX_ITER is not the model its C describes, so only converged
    # fits can be chosen (2026-12-18: C=1.0 led by 0.002 without converging). Ties go to smaller C.
    ok = [r for r in table if r["converged"]]
    best = max(ok, key=lambda r: (r["val_macro_f1"], -r["C"])) if ok else None
    if best is not None and best["C"] != C:
        C = best["C"]
        pipe = train_classical.build_pipeline(C, SEED).fit(X_tr, y_tr)
    train_classical.save_model(pipe, C, CLASSICAL_PATH)
    classical_val = score(train_classical.to_labels(y_va), train_classical.to_labels(pipe.predict(X_va)))
    metrics = {"naive": {"priors": naive.priors, "val": naive_val},
               "classical": {"best_C": C, "best_C_on_grid_edge": C in (C_GRID[0], C_GRID[-1]),
                             "selection_rule": "best val macro-F1 among converged fits, ties to smaller C",
                             "tuning": table, "val": classical_val, "params": train_classical.n_params(pipe)}}
    save("baselines", model="class_prior_random + hog_hsv_linearsvc", split="val",
         n={"train_frames": len(train_df), "val_frames": len(val_df)}, metrics=metrics,
         config={"C_grid": C_GRID, "class_weight": "balanced"}, seed=SEED, seconds=time.time() - t0,
         extra={"naive_model": rel(NAIVE_PATH), "classical_model": rel(CLASSICAL_PATH)})
    print(f"naive val macro-F1 {naive_val['scale5']['macro_f1']}, classical (C={C}) "
          f"{classical_val['scale5']['macro_f1']}")
    return metrics


def zeroshot() -> dict:
    """Live-action ResNet on anime val with no anime training; then the same weights with AdaBN."""
    import torch
    from scripts.shotcheck.train_deep_learning import adapt_batchnorm, load_checkpoint, pick_device, predict_loader
    t0 = time.time()
    device = pick_device()
    ckpt, mode = live_action_checkpoint()
    net, cfg = load_checkpoint(ckpt, device)
    val_df = split("val")
    val_loader = eval_loader(val_df, cfg["image_size"])
    plain = score(list(val_df["label5"]), predict_loader(net, val_loader, device))
    train_df = split("train")
    adapt_batchnorm(net, eval_loader(train_df, cfg["image_size"]), device)
    stats = {k: v.detach().cpu() for k, v in net.state_dict().items() if "running_" in k or "num_batches" in k}
    torch.save(stats, ADABN_PATH)
    adabn = score(list(val_df["label5"]), predict_loader(net, val_loader, device))
    metrics = {"live_action_model": f"resnet50_{mode}", "val_plain": plain, "val_adabn": adabn}
    save("zeroshot", model=f"resnet50_{mode} (live-action)", split="val",
         n={"val_frames": len(val_df), "adabn_frames": len(train_df)}, metrics=metrics, seed=SEED,
         seconds=time.time() - t0,
         extra={"checkpoint": rel(ckpt), "checkpoint_sha256": file_sha256(ckpt),
                "adabn_stats": rel(ADABN_PATH), "adabn_stats_sha256": file_sha256(ADABN_PATH),
                "adabn_source": "anime train frames, eval transforms, labels unused"})
    print(f"zero-shot val macro-F1 {plain['scale5']['macro_f1']} (3-class {plain['scale3']['macro_f1']}); "
          f"with AdaBN {adabn['scale5']['macro_f1']} (3-class {adabn['scale3']['macro_f1']})")
    return metrics


def sweep() -> dict:
    """Three freeze modes from the live-action checkpoint, each at its live-action LR."""
    t0 = time.time()
    live, _ = live_action_checkpoint()
    runs = {mode: run(base_cfg(freeze=mode, lr=lr, tag=TAG, init_checkpoint=rel(live))) for mode, lr in GRID}
    best = select(runs)
    save("sweep", model=f"anime_resnet50_{best}_{TAG}", split="val", n={"runs": len(runs)},
         metrics={"by_mode": runs, "winner_mode": best, "winner_run": runs[best]["run_name"]},
         config={"grid": GRID, "init": rel(live), "batch_size": BATCH}, seed=SEED, seconds=time.time() - t0)
    print(f"sweep winner on val: {best} ({runs[best]['best_val_macro_f1']:.4f})")
    return runs


def lr_sweep() -> dict:
    """The winning mode at 3x lower and 3x higher LR. If the best LR is the lowest or highest tried,
    one more 3x step that way, at most MAX_LR_EXTEND times, so the pick is not an edge of the grid
    (2026-12-18: 9e-5, the top of 1e-5 / 3e-5 / 9e-5, won). The best run is the selected model;
    ties keep the earlier LR (the live-action one first)."""
    t0 = time.time()
    s = read("sweep")["metrics"]
    mode = s["winner_mode"]
    lr0 = dict(GRID)[mode]
    live, _ = live_action_checkpoint()
    runs = {lr0: s["by_mode"][mode]}

    def go(lr):
        runs[lr] = run(base_cfg(freeze=mode, lr=lr, tag=f"{TAG}_lr{lr:.2g}", init_checkpoint=rel(live)))

    def best_lr():
        order = list(runs)
        return max(order, key=lambda k: (runs[k]["best_val_macro_f1"], -order.index(k)))

    for lr in (lr0 / 3, lr0 * 3):
        go(lr)
    extended = 0
    while extended < MAX_LR_EXTEND:
        b, tried = best_lr(), sorted(runs)
        if b == tried[-1]:
            go(b * 3)
        elif b == tried[0]:
            go(b / 3)
        else:
            break
        extended += 1
    best = best_lr()
    chosen = runs[best]
    by_lr = {f"{lr:.2g}": runs[lr] for lr in sorted(runs)}
    save("lr", model=f"anime_resnet50_{chosen['run_name']}", split="val", n={"runs": len(runs)},
         metrics={"mode": mode, "by_lr": by_lr, "selected_lr": chosen["lr"], "extensions": extended,
                  "selected_is_grid_edge": best in (min(runs), max(runs))},
         seed=SEED, seconds=time.time() - t0)
    rec = json.loads(run_log_path(chosen["run_name"]).read_text())
    save("selection", model=f"anime_resnet50_{chosen['run_name']}", split="val",
         n={"candidates": len(GRID) + len(runs) - 1},
         metrics={"selected_run": chosen["run_name"], "mode": mode, "lr": chosen["lr"],
                  "val_macro_f1": chosen["best_val_macro_f1"]},
         config=rec["config"], seed=SEED,
         extra={"checkpoint": chosen["checkpoint"], "checkpoint_sha256": chosen["checkpoint_sha256"],
                "rule": "best val macro-F1 over the 3 freeze modes, then LRs of the winning mode "
                        "(3x below and above, extended 3x past an edge winner, at most twice)"})
    print(f"selected: {chosen['run_name']} val macro-F1 {chosen['best_val_macro_f1']:.4f}")
    return runs


def selected() -> dict:
    return read("selection")


def seed_check() -> dict:
    """The selected run again with seed 1. Measures run-to-run noise; the selection stays."""
    from scripts.shotcheck.train_deep_learning import TrainConfig
    t0 = time.time()
    sel = selected()
    cfg = dict(sel["config"], image_size=tuple(sel["config"]["image_size"]))
    cfg.update(seed=1, tag=f"{cfg['tag']}_seed1", keep_checkpoint=False, num_workers=WORKERS)
    again = run(TrainConfig(**cfg))
    first = sel["metrics"]["val_macro_f1"]
    spread = round(abs(again["best_val_macro_f1"] - first), 4)
    save("seed", model=sel["model"], split="val", n={"runs": 2},
         metrics={"seed0_val_macro_f1": first, "seed1_val_macro_f1": again["best_val_macro_f1"],
                  "spread": spread, "seed1_run": again}, seed=1, seconds=time.time() - t0)
    print(f"seed 0 {first:.4f}, seed 1 {again['best_val_macro_f1']:.4f}, spread {spread}")
    return again


def _row(preds: list[str], info: dict, test_df: pd.DataFrame, blind: pd.Series, mask: pd.Series) -> dict:
    """Score one row against the final labels (all test frames) and Shreya's blind labels (the frames
    she gave a class)."""
    if len(preds) != len(test_df):
        raise ValueError(f"{len(preds)} predictions for {len(test_df)} test frames")
    p = pd.Series(preds, index=test_df.index)
    return {"final": score(list(test_df["label5"]), preds),
            "blind": score(list(blind[mask]), list(p[mask])), "info": info, "preds": list(preds)}


def test() -> dict:
    """Every row on the same anime test frames, once. Plus the selected anime model and the
    live-action model on the live-action test, both on this Mac."""
    import torch
    from scripts.shotcheck.train_deep_learning import load_checkpoint, pick_device, predict_loader, predict_paths
    t0 = time.time()
    test_df = split("test")
    her = latest(ANIME_DIR / "labels_shreya.csv")
    blind = test_df["shot"].map(her["label"])
    mask = blind.isin(SCALE5)
    rows = {}

    naive = ClassPriorGuesser.load(NAIVE_PATH)
    rows["naive"] = _row(naive.predict(len(test_df), SEED), {"params": len(SCALE5), "ms_per_image": None},
                         test_df, blind, mask)

    model = train_classical.load_model(CLASSICAL_PATH)
    pipe = model["pipeline"]
    X, _ = split_features(test_df, CACHE_DIR / "anime_test.npz")
    t1 = time.perf_counter()
    for p in test_df["path"]:
        pipe.predict(featurize_path(resolve_frame(p))[None, :])
    ms = (time.perf_counter() - t1) / len(test_df) * 1000
    rows["classical"] = _row(train_classical.to_labels(pipe.predict(X)),
                             {"params": train_classical.n_params(pipe), "ms_per_image": round(ms, 3),
                              "C": model["C"], "device": "cpu, one image at a time incl. loading"},
                             test_df, blind, mask)

    paths = list(test_df["path"])
    live, mode = live_action_checkpoint()

    def resnet(name: str, ckpt: Path):
        preds, info = predict_paths(ckpt, paths, num_workers=WORKERS)
        info = {"params": info["params"]["total"], "ms_per_image": info["ms_per_image_forward"],
                "device": info["device"], "checkpoint": rel(ckpt), "checkpoint_sha256": info["checkpoint_sha256"]}
        rows[name] = _row(preds, info, test_df, blind, mask)

    resnet(f"zeroshot_resnet50_{mode}", live)

    device = pick_device()
    net, cfg = load_checkpoint(live, device)
    missing, unexpected = net.load_state_dict(torch.load(ADABN_PATH, map_location="cpu", weights_only=True),
                                              strict=False)
    if unexpected:
        raise ValueError(f"AdaBN stats hold unknown keys: {unexpected[:3]}")
    rows[f"zeroshot_adabn_resnet50_{mode}"] = _row(
        predict_loader(net, eval_loader(test_df, cfg["image_size"], labels=False), device),
        {"params": sum(p.numel() for p in net.parameters()), "ms_per_image": rows[f"zeroshot_resnet50_{mode}"]
         ["info"]["ms_per_image"], "adabn_stats_sha256": file_sha256(ADABN_PATH)}, test_df, blind, mask)

    sweep_runs = read("sweep")["metrics"]["by_mode"]
    sel = selected()
    finetuned = {r["run_name"]: r["checkpoint"] for r in sweep_runs.values()}
    finetuned[sel["metrics"]["selected_run"]] = sel["checkpoint"]
    for run_name, ckpt in finetuned.items():
        resnet(f"anime_resnet50_{run_name}", ROOT / ckpt)

    for name, r in rows.items():
        write_predictions(name, test_df, r["preds"], r["info"], PRED_DIR, SPLITS["test"])

    # (a) the live-action test: what anime training costs live-action, same Mac for both rows
    la_test = load_split("test")
    sel_name = f"anime_resnet50_{sel['metrics']['selected_run']}"
    live_action_rows = {}
    for name, ckpt in ((f"resnet50_{mode} (live-action)", live), (sel_name, ROOT / sel["checkpoint"])):
        preds, info = predict_paths(ckpt, list(la_test["path"]), num_workers=WORKERS)
        live_action_rows[name] = score(list(la_test["label5"]), preds)

    reference = score(list(test_df.loc[mask, "label5"]), list(blind[mask]))
    summary = {name: {"macro_f1_5": r["final"]["scale5"]["macro_f1"], "accuracy_5": r["final"]["scale5"]["accuracy"],
                      "macro_f1_3": r["final"]["scale3"]["macro_f1"], "accuracy_3": r["final"]["scale3"]["accuracy"],
                      "blind_macro_f1_5": r["blind"]["scale5"]["macro_f1"],
                      "blind_accuracy_5": r["blind"]["scale5"]["accuracy"],
                      "blind_macro_f1_3": r["blind"]["scale3"]["macro_f1"],
                      "params": r["info"].get("params"), "ms_per_image": r["info"].get("ms_per_image")}
               for name, r in rows.items()}
    metrics = {"rows": summary, "selected": sel_name,
               "live_action_test": {k: {"macro_f1_5": v["scale5"]["macro_f1"], "accuracy_5": v["scale5"]["accuracy"],
                                        "macro_f1_3": v["scale3"]["macro_f1"], "n": v["scale5"]["n"]}
                                    for k, v in live_action_rows.items()},
               "reference_blind_vs_final": {"macro_f1_5": reference["scale5"]["macro_f1"],
                                            "accuracy_5": reference["scale5"]["accuracy"],
                                            "macro_f1_3": reference["scale3"]["macro_f1"],
                                            "accuracy_3": reference["scale3"]["accuracy"]},
               "full_scores": {name: {"final": r["final"], "blind": r["blind"]} for name, r in rows.items()}}
    n = {"frames": len(test_df), "franchises": int(test_df["film"].nunique()), "blind_frames": int(mask.sum()),
         "live_action_test_frames": len(la_test)}
    save("test_summary", model="all", split="anime_test", n=n, metrics=metrics, seed=SEED,
         seconds=time.time() - t0,
         extra={"labels": "final = Claude's labels, human-verified (the 78 reviewed test frames equal Claude's); "
                          "blind = Shreya's labels before review, on the frames she gave a class"})
    print(f"\nanime test: {n['frames']} frames ({n['blind_frames']} with a blind label)")
    print(f"{'model':34s} {'F1-5':>6s} {'acc-5':>6s} {'F1-3':>6s} {'acc-3':>6s} {'blindF1-5':>9s} {'blindAcc-5':>10s}")
    for name, s in summary.items():
        print(f"{name:34s} {s['macro_f1_5']:6.4f} {s['accuracy_5']:6.4f} {s['macro_f1_3']:6.4f} {s['accuracy_3']:6.4f}"
              f" {s['blind_macro_f1_5']:9.4f} {s['blind_accuracy_5']:10.4f}")
    print("live-action test:", metrics["live_action_test"])
    print("Shreya blind vs final labels:", metrics["reference_blind_vs_final"])
    return metrics


def errors() -> dict:
    """The selected model's anime test mispredictions, captioned, plus any notes written for them
    (data/processed/anime/misprediction_notes.csv: post_id, cause, mitigation)."""
    t0 = time.time()
    test_df = split("test")
    sel = selected()
    cached = read_predictions(f"anime_resnet50_{sel['metrics']['selected_run']}", test_df, PRED_DIR, SPLITS["test"])
    if cached is None:
        raise FileNotFoundError("run the test step first; errors reads its predictions")
    preds = cached[0]
    her = latest(ANIME_DIR / "labels_shreya.csv")
    claude = latest(ANIME_DIR / "labels_claude.csv")
    notes = pd.read_csv(NOTES_PATH).set_index("post_id") if NOTES_PATH.exists() else pd.DataFrame()
    wrong = []
    for (_, r), p in zip(test_df.iterrows(), preds):
        if p == r["label5"]:
            continue
        pid = int(r["shot"])
        item = {"number": len(wrong) + 1, "post_id": pid, "franchise": r["film"], "label": r["label5"], "pred": p,
                "classes_apart": abs(SCALE5.index(p) - SCALE5.index(r["label5"])),
                "blind_label": her["label"].get(pid), "claude_reason": claude["reason"].get(pid)}
        if pid in notes.index:
            item |= {"cause": notes.loc[pid, "cause"], "mitigation": notes.loc[pid, "mitigation"]}
        wrong.append(item)
    sheet = captioned_sheet([(resolve_frame(f"sakuga/frames/{w['post_id']}.jpg"),
                              f"#{w['number']} {w['post_id']}  label {w['label']}  pred {w['pred']}\n"
                              f"your blind label {w['blind_label']}") for w in wrong],
                            SHEETS / "anime_test_errors.jpg")
    save("errors", model=sel["model"], split="anime_test", n={"frames": len(test_df), "wrong": len(wrong)},
         metrics={"mispredictions": wrong,
                  "by_pair": Counter(f"{w['label']}->{w['pred']}" for w in wrong).most_common()},
         seed=SEED, seconds=time.time() - t0, extra={"sheet": rel(sheet)})
    print(f"{len(wrong)} of {len(test_df)} test frames wrong -> {sheet}")
    for w in wrong:
        print(f"  #{w['number']:2d} {w['post_id']} {w['label']}->{w['pred']} (blind {w['blind_label']})")
    return {"wrong": wrong}


def experiment() -> dict:
    """Focused experiment: does starting from the live-action grader save anime labels?
    Live-action init (the selected mode and LR) vs ImageNet init (same mode at the LR tuned for
    ImageNet init on live-action), on nested stratified slices of anime train, scored on val."""
    t0 = time.time()
    sel = selected()
    mode, lr_live = sel["metrics"]["mode"], sel["metrics"]["lr"]
    lr_imagenet = dict(GRID)[mode]
    live, _ = live_action_checkpoint()
    train_df = split("train")
    full = len(train_df)
    table = []
    for init in ("live_action", "imagenet"):
        for n in SUBSETS + [full]:
            sub = train_df if n == full else nested_subset(train_df, n)
            if init == "live_action" and n == full:
                rec = summarize(json.loads(run_log_path(sel["metrics"]["selected_run"]).read_text()))
                rec["reused"] = "the selected run (same settings)"
            else:
                epochs, patience = budget(len(sub), full)
                short = "la" if init == "live_action" else "in"
                rec = run(base_cfg(freeze=mode, lr=lr_live if init == "live_action" else lr_imagenet,
                                   tag=f"exp_{short}_n{len(sub)}", epochs=epochs, patience=patience,
                                   init_checkpoint=rel(live) if init == "live_action" else None,
                                   pretrained=True, keep_checkpoint=False), train_df=sub)
            table.append({"init": init, "train_frames": len(sub), **rec})
            print(f"{init:12s} n={len(sub):5d}  val macro-F1 {rec['best_val_macro_f1']:.4f}")
    save("experiment", model=f"anime_resnet50_{mode}", split="val",
         n={"runs": len(table), "val_frames": len(split("val"))},
         metrics={"by_run": table, "mode": mode, "lr_live_action_init": lr_live, "lr_imagenet_init": lr_imagenet},
         config={"subsets": SUBSETS + [full], "subset_rule": "nested, stratified by class, seed 0",
                 "budget": "epochs min(40, 15*N/n), patience min(8, max(3, 3*N/n)), N = full train"},
         seed=SEED, seconds=time.time() - t0)
    return {"by_run": table}


STEP_FUNCS = {"look": look, "baselines": baselines, "zeroshot": zeroshot, "sweep": sweep, "lr": lr_sweep,
              "seed": seed_check, "test": test, "errors": errors, "experiment": experiment}
STEP_OUTPUT = {"lr": "selection", "test": "test_summary"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    ap.add_argument("--force", action="store_true", help="redo steps whose output already exists")
    args = ap.parse_args(argv)
    for step in args.steps:
        if out_path(STEP_OUTPUT.get(step, step)).exists() and not args.force:
            print(f"[{step}] done already ({out_path(STEP_OUTPUT.get(step, step)).name}), skipped")
            continue
        print(f"\n[{step}] {time.strftime('%H:%M:%S')}")
        t0 = time.time()
        STEP_FUNCS[step]()
        print(f"[{step}] finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
