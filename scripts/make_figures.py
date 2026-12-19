"""
Tables for the README and the paper, generated from data/outputs/*.json and never typed by hand.

PAEwall's README drifted from its regenerated result files; here a table can only come from a result
JSON, and every table states the n it was scored on and the code hash of each row.

  python scripts/make_figures.py   ->  paper/tables/{breakdown_test,shotcheck_test,shotcheck_shotbench}.md
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "data" / "outputs"
TABLES = ROOT / "paper" / "tables"

BREAKDOWN_ROWS = [("naive", "Naive: cue words"), ("naive_structure", "Naive: action after dialogue"),
                  ("classical", "Classical: TF-IDF + LogReg + cohesion"),
                  ("classical_text_only", "Classical, text-only ablation"),
                  ("deep_learning", "Deep learning: ModernBERT multitask")]
SHOTCHECK_ROWS = [("naive", "Naive: class-prior random"), ("classical", "Classical: HOG + HSV + LinearSVC"),
                  ("resnet50_features", "ResNet-50, frozen backbone"), ("resnet50_partial", "ResNet-50, partial fine-tune"),
                  ("resnet50_full", "ResNet-50, full fine-tune"),
                  ("vlm_qwen3vl", "Reference: Qwen3-VL-8B zero-shot"), ("vlm_shotvl", "Reference: ShotVL-7B")]


def _load(name: str) -> dict | None:
    p = OUTPUTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _fmt(x) -> str:
    return "" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)


def breakdown_table(split: str = "test") -> str | None:
    rows = []
    for key, label in BREAKDOWN_ROWS:
        r = _load(f"breakdown_{key}_{split}")
        if r is None:
            continue
        m = r["metrics"]
        rows.append([label, m["boundary"]["exact"]["f1"], m["boundary"]["within_1"]["f1"], m["int_ext"]["macro_f1"],
                     m["time_of_day"]["macro_f1"], m["shot"]["macro_f1"], r["code_sha256"][:8]])
        n = r["n"]
    if not rows:
        return None
    head = (f"Breakdown, {split} split: {n['films']} films, {n['units']:,} units, {n['scenes']:,} scenes, "
            f"{n['shot_labeled_units']:,} shot-labeled units. Boundary F1 exact and within 1 unit; labels are macro-F1.\n\n")
    cols = ["Model", "Boundary F1", "Boundary F1 (+-1)", "INT/EXT", "DAY/NIGHT", "Shot", "Code"]
    return head + _md(cols, rows)


def shotcheck_table(split: str) -> str | None:
    rows, n = [], None
    for key, label in SHOTCHECK_ROWS:
        r = _load(f"shotcheck_{key}_{split}")
        if r is None:
            continue
        m5, m3 = r["metrics"]["scale5"], r["metrics"]["scale3"]
        rows.append([label, m5["macro_f1"], m5["accuracy"], m3["macro_f1"], (r.get("params") or {}).get("total"),
                     r.get("ms_per_image"), r["code_sha256"][:8]])
        n = r["n"]
    if not rows:
        return None
    what = {"test": "held-out trailer films", "shotbench": "ShotBench expert-labeled frames"}.get(split, split)
    head = f"Shotcheck, {split} split ({what}): {n['frames']} frames. 5-class and 3-class (close / medium / wide).\n\n"
    cols = ["Model", "Macro-F1 (5)", "Accuracy (5)", "Macro-F1 (3)", "Params", "ms / image", "Code"]
    return head + _md(cols, rows)


def _md(cols: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(_fmt(x) for x in row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def main() -> list[Path]:
    TABLES.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in [("breakdown_test", breakdown_table("test")), ("shotcheck_test", shotcheck_table("test")),
                       ("shotcheck_shotbench", shotcheck_table("shotbench"))]:
        if text:
            path = TABLES / f"{name}.md"
            path.write_text(text)
            written.append(path)
            print(f"{path.relative_to(ROOT)}\n{text}")
    return written


if __name__ == "__main__":
    main()
