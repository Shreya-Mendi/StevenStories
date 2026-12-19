"""
Breakdown stage: gate, learning-rate sweep, then one full run with the winner, selected on val.

  1. Mini-fit gate (20 films, no prediction): training loss must fall below GATE_RATIO of its start,
     otherwise stop before spending the session (the spend rule from her July 2026 loss bug).
  2. Sweep on a SUBSET_FILMS-film subset, one epoch each. The course: learning rate is the most
     important hyperparameter; transfer depth (partial vs full fine-tuning) next.
  3. The config with the best val boundary F1 (within 1 unit, on EVAL_FILMS val films) trains on all
     train films, the boundary threshold is tuned on val, and test is predicted once.
Caveat: settings picked on a subset may not be optimal for the full set; the full run's own val
score is logged next to the sweep. Selection goes to data/outputs/breakdown_dl_selection.json.
"""

import json
from pathlib import Path

from src.almighty.runlog import OUTPUTS, save_results

SUBSET_FILMS = 300
EVAL_FILMS = 40
GATE_RATIO = 0.8
GRID = [("partial", 1e-5), ("partial", 3e-5), ("partial", 5e-5), ("full", 2e-5)]


def run_name(freeze: str, lr: float) -> str:
    return f"dl_sweep_{freeze}_lr{lr:g}"


def training_log(name: str) -> dict:
    return json.loads((OUTPUTS / f"breakdown_{name}_training.json").read_text())


def gate(main_fn, extra=(), strict: bool = True) -> dict:
    """Loss must fall below GATE_RATIO of its start on 20 films. strict=False only logs (CPU smoke run)."""
    main_fn(["--max-train-films", "20", "--eval-every", "50", "--eval-films", "10",
             "--run-name", "dl_minifit", "--predict", "0", *extra])
    hist = training_log("dl_minifit")["history"]
    k = max(1, min(20, len(hist) // 4))
    first = sum(h["loss"] for h in hist[:k]) / k
    last = sum(h["loss"] for h in hist[-k:]) / k
    passed = last < GATE_RATIO * first
    print(f"mini-fit loss {first:.3f} -> {last:.3f} {'PASS' if passed else 'FAIL'}")
    if strict and not passed:
        raise RuntimeError("GATE FAILED: loss did not fall. Stop here and debug before the sweep.")
    return {"first": first, "last": last, "passed": passed}


def select(scores: dict[tuple, float]) -> tuple:
    """(freeze, lr) with the best val F1; ties go to the earlier grid entry (partial, lower LR)."""
    order = list(scores)
    return max(order, key=lambda k: (scores[k], -order.index(k)))


def run(grid=GRID, main_fn=None, subset_films: int = SUBSET_FILMS, extra=()) -> dict:
    """extra: flags added to every training call, e.g. ['--batch-size', '8'] after an out-of-memory error."""
    if main_fn is None:
        from scripts.breakdown.train_deep_learning import main as main_fn
    extra = list(extra)
    gate_result = gate(main_fn, extra)
    scores = {}
    for freeze, lr in grid:
        name = run_name(freeze, lr)
        print(f"\n=== sweep {name} on {subset_films} films ===")
        main_fn(sweep_args(freeze, lr, subset_films, extra))
        scores[(freeze, lr)] = training_log(name)["best_val_f1_within_1_subset"]
        print(f"{name}: val F1@1 {scores[(freeze, lr)]:.4f}")
    freeze, lr = select(scores)
    print(f"\n=== full run: {freeze}, lr {lr} ===")
    main_fn(full_run_args(freeze, lr, extra))
    return write_selection(scores, gate_result, subset_films)


def full_run_args(freeze: str, lr: float, extra=()) -> list[str]:
    return ["--freeze", freeze, "--lr", str(lr), "--epochs", "1", "--eval-every", "2000",
            "--eval-films", str(EVAL_FILMS), "--run-name", "deep_learning", *extra]


def sweep_args(freeze: str, lr: float, subset_films: int = SUBSET_FILMS, extra=()) -> list[str]:
    return ["--freeze", freeze, "--lr", str(lr), "--max-train-films", str(subset_films), "--epochs", "1",
            "--eval-every", "200", "--eval-films", str(EVAL_FILMS), "--run-name", run_name(freeze, lr), "--predict", "0",
            *extra]


def write_selection(scores: dict[tuple, float], gate_result: dict | None, subset_films: int = SUBSET_FILMS) -> dict:
    """Record the sweep, the winner and the full run's val score (data/outputs/breakdown_dl_selection.json)."""
    freeze, lr = select(scores)
    final = training_log("deep_learning")
    table = {run_name(f, l): s for (f, l), s in scores.items()}
    save_results("breakdown_dl_selection", stage="breakdown", model="deep_learning", split="val",
                 n={"sweep_runs": len(scores), "subset_films": subset_films, "eval_films": EVAL_FILMS},
                 metrics={"gate": gate_result, "sweep_val_f1_within_1": table,
                          "selected": {"freeze": freeze, "lr": lr},
                          "full_run_val_f1_within_1": final.get("val_f1_within_1"),
                          "full_run_threshold": final.get("threshold")},
                 code_files=["scripts/breakdown/optimize.py", "scripts/breakdown/train_deep_learning.py"])
    return {"selected": (freeze, lr), "sweep": table, "full_run_val_f1_within_1": final.get("val_f1_within_1")}
