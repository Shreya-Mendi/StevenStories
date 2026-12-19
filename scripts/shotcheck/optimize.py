"""
Shotcheck stage: pick the final ResNet-50 on val, never on test.

The three transfer-learning modes (CV I) are each trained with the learning rate that suits them:
a frozen backbone can take a high LR for its new head, full fine-tuning needs a low one so it does
not wreck the ImageNet features. Each run early-stops on val macro-F1; the mode with the best val
macro-F1 is the final model. Every mode stays a row in the evaluation table, so the comparison is
reported, and the selection is written to data/outputs/shotcheck_dl_selection.json.
"""

from dataclasses import replace

from scripts.shotcheck.train_deep_learning import TrainConfig, checkpoint_path, train
from src.almighty.runlog import save_results

GRID = [("features", 1e-3), ("partial", 1e-4), ("full", 3e-5)]


GATE_FRAMES = 2000
GATE_MARGIN = 0.10


def naive_val_macro_f1() -> float:
    """The naive row's val macro-F1 from the Mac run (data/outputs/shotcheck_naive_train.json)."""
    import json
    from src.almighty.runlog import OUTPUTS
    return json.loads((OUTPUTS / "shotcheck_naive_train.json").read_text())["metrics"]["val"]["scale5"]["macro_f1"]


def gate(train_fn=train, out_path: str = "/content/shotcheck_gate.pt", strict: bool = True, **overrides) -> dict:
    """One epoch on GATE_FRAMES train frames must beat the naive row by GATE_MARGIN on val macro-F1.

    If it does not, the data pipeline or the training loop is broken (labels shuffled, frames not
    loading, normalization off), and the full sweep would waste the session. strict=False only logs
    (the CPU smoke run, where a tiny untrained model cannot be expected to pass).
    """
    naive = naive_val_macro_f1()
    cfg = TrainConfig(**{"freeze": "partial", "epochs": 1, "max_train": GATE_FRAMES, **overrides})
    r = train_fn(cfg, out_path=out_path, log=False)
    passed = r["best_val_macro_f1"] > naive + GATE_MARGIN
    print(f"gate: 1 epoch on {GATE_FRAMES} frames -> val macro-F1 {r['best_val_macro_f1']:.4f} "
          f"(naive {naive:.4f}, needs > {naive + GATE_MARGIN:.4f}) {'PASS' if passed else 'FAIL'}")
    if strict and not passed:
        raise RuntimeError("GATE FAILED: the ResNet barely beats random guessing. Debug before the sweep.")
    return {"val_macro_f1": r["best_val_macro_f1"], "naive": naive, "passed": passed}


def select_from_logs(grid=GRID) -> dict:
    """Pick the final mode from the per-mode training logs (data/outputs/shotcheck_deep_learning_train_{mode}.json).

    Used by the resumable Colab driver, where each mode is its own step and may have run in an
    earlier session.
    """
    import json
    from src.almighty.runlog import OUTPUTS
    results = {}
    for mode, _ in grid:
        p = OUTPUTS / f"shotcheck_deep_learning_train_{mode}.json"
        if p.exists():
            rec = json.loads(p.read_text())
            results[mode] = {"best_val_macro_f1": rec["metrics"]["best_val_macro_f1"], "params": rec.get("params"),
                             "checkpoint_sha256": rec.get("checkpoint_sha256")}
    if not results:
        raise FileNotFoundError("no shotcheck training logs found; train at least one mode first")
    return _write_selection(results, grid)


def _write_selection(results: dict, grid) -> dict:
    best = select(results)
    table = {m: {"lr": dict(grid).get(m), **r} for m, r in results.items()}
    save_results("shotcheck_dl_selection", stage="shotcheck", model=f"resnet50_{best}", split="val",
                 n={"modes": len(results)}, metrics={"selected": best, "by_mode": table},
                 code_files=["scripts/shotcheck/optimize.py", "scripts/shotcheck/train_deep_learning.py"],
                 extra={"selected_checkpoint": str(checkpoint_path(best))})
    print(f"selected on val: resnet50_{best} (val macro-F1 {results[best]['best_val_macro_f1']:.4f})")
    return {"selected": best, "by_mode": table}


def select(results: dict[str, dict]) -> str:
    """Freeze mode with the best val macro-F1 (ties go to the fewer trainable parameters, listed first)."""
    order = [mode for mode, _ in GRID if mode in results] + [m for m in results if m not in dict(GRID)]
    return max(order, key=lambda m: (results[m]["best_val_macro_f1"], -order.index(m)))


def run(grid=GRID, train_fn=train, **overrides) -> dict:
    results = {}
    for mode, lr in grid:
        print(f"\n=== ResNet-50 {mode}, lr {lr} ===")
        r = train_fn(TrainConfig(freeze=mode, lr=lr, **overrides))
        results[mode] = {"best_val_macro_f1": r["best_val_macro_f1"], "params": r.get("params"),
                         "checkpoint_sha256": r.get("checkpoint_sha256")}
    return _write_selection(results, grid)


# --- focused experiment (Shreya, 2026-12-10) -------------------------------------------------
# Why did full fine-tuning peak after one epoch? Each step is chosen on val, never on test:
#   1. AdamW with discriminative LRs (head 1e-3, backbone swept), warmup + cosine over 5 epochs
#   2. the best backbone LR again, with one random frame per shot each epoch
#   3. SGD + momentum + one-cycle (the course's comparison against Adam) on the better data setting
#   4. the overall winner with a second seed, to see how much of any gain is run-to-run noise
EXP_HEAD_LR = 1e-3
EXP_EPOCHS = 5
EXP_BACKBONE_LRS = [1e-5, 3e-5, 1e-4]
# One frame per shot makes an epoch ~1/6 as long (2,315 of 13,596 frames), so 15 short epochs give
# ~2.5 full-data epochs of optimizer steps; patience counts short epochs, so it is raised to 4.
EXP_SHOT_EPOCHS, EXP_SHOT_PATIENCE = 15, 4
# SGD takes far larger steps than Adam needs (Adam normalizes each step to ~lr); two max LRs, head 10x.
EXP_SGD_BACKBONE_LRS = [3e-3, 1e-2]
EXP_SGD_HEAD_MULT = 10
EXP_STEPS = ([f"exp_adamw_bb{lr:g}" for lr in EXP_BACKBONE_LRS] + ["exp_shot1"]
             + [f"exp_sgd_bb{lr:g}" for lr in EXP_SGD_BACKBONE_LRS] + ["exp_seed1", "exp_select"])
EXP_FIELDS = ("optimizer", "lr", "head_lr", "schedule", "epochs", "frames_per_shot", "seed")


def _exp_cfg(overrides: dict, **fields) -> TrainConfig:
    return TrainConfig(**{"freeze": "full", **fields, **overrides})


def _data_fields(shot: bool) -> dict:
    if shot:
        return {"frames_per_shot": 1, "epochs": EXP_SHOT_EPOCHS, "patience": EXP_SHOT_PATIENCE}
    return {"epochs": EXP_EPOCHS}


def run_experiment(run_step, overrides: dict | None = None) -> tuple[dict, str]:
    """run_step(step_name, TrainConfig) -> {"best_val_macro_f1": ...}; the driver makes each call a
    resumable step. Returns ({step: record}, winning step) with the winner picked on val."""
    o = dict(overrides or {})
    results, configs = {}, {}

    def go(name: str, cfg: TrainConfig) -> float:
        r = run_step(name, cfg)
        configs[name] = cfg
        results[name] = {"run_name": cfg.run_name, "best_val_macro_f1": r["best_val_macro_f1"],
                         "epochs_run": r.get("epochs_run"), **{k: getattr(cfg, k) for k in EXP_FIELDS}}
        return r["best_val_macro_f1"]

    adamw = {lr: go(f"exp_adamw_bb{lr:g}", _exp_cfg(o, lr=lr, head_lr=EXP_HEAD_LR, schedule="warmup_cosine",
                                                     tag=f"dlr_bb{lr:g}", **_data_fields(False)))
             for lr in EXP_BACKBONE_LRS}
    best_lr = max(EXP_BACKBONE_LRS, key=lambda lr: (adamw[lr], -EXP_BACKBONE_LRS.index(lr)))
    shot_f1 = go("exp_shot1", _exp_cfg(o, lr=best_lr, head_lr=EXP_HEAD_LR, schedule="warmup_cosine",
                                       tag=f"dlr_bb{best_lr:g}_shot1", **_data_fields(True)))
    shot = shot_f1 > adamw[best_lr]
    for lr in EXP_SGD_BACKBONE_LRS:
        go(f"exp_sgd_bb{lr:g}", _exp_cfg(o, optimizer="sgd", lr=lr, head_lr=lr * EXP_SGD_HEAD_MULT,
                                         schedule="one_cycle", tag=f"sgd_bb{lr:g}" + ("_shot1" if shot else ""),
                                         **_data_fields(shot)))
    winner = max(results, key=lambda n: (results[n]["best_val_macro_f1"], -list(results).index(n)))
    w = configs[winner]
    go("exp_seed1", replace(w, seed=1, tag=f"{w.tag}_seed1"))
    return results, winner


def write_experiment(results: dict, winner: str) -> dict:
    """data/outputs/shotcheck_dl_experiment.json: every run, the winner, the seed spread, and whether
    the winner beats the model selected before the experiment (the app keeps that one until Shreya says)."""
    import json
    from src.almighty.runlog import OUTPUTS
    previous = json.loads((OUTPUTS / "shotcheck_dl_selection.json").read_text())["metrics"]
    prev_best = previous["by_mode"][previous["selected"]]["best_val_macro_f1"]
    w = results[winner]["best_val_macro_f1"]
    metrics = {"by_run": results, "winner": winner, "winner_run_name": results[winner]["run_name"],
               "winner_val_macro_f1": w,
               "seed1_val_macro_f1": results.get("exp_seed1", {}).get("best_val_macro_f1"),
               "seed_spread": round(abs(w - results["exp_seed1"]["best_val_macro_f1"]), 4) if "exp_seed1" in results else None,
               "previous_selection": f"resnet50_{previous['selected']}", "previous_val_macro_f1": prev_best,
               "beats_previous_on_val": w > prev_best}
    save_results("shotcheck_dl_experiment", stage="shotcheck", model=f"resnet50_{results[winner]['run_name']}",
                 split="val", n={"runs": len(results)}, metrics=metrics,
                 code_files=["scripts/shotcheck/optimize.py", "scripts/shotcheck/train_deep_learning.py"])
    print(f"experiment winner on val: {results[winner]['run_name']} {w:.4f} "
          f"(before: resnet50_{previous['selected']} {prev_best:.4f}; second seed {metrics['seed1_val_macro_f1']})")
    return {k: metrics[k] for k in ("winner_run_name", "winner_val_macro_f1", "seed1_val_macro_f1",
                                    "previous_val_macro_f1", "beats_previous_on_val")}
