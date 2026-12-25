"""
Tables for the README and the paper, generated from data/outputs/*.json and never typed by hand.

PAEwall's README drifted from its regenerated result files; here a table can only come from a result
JSON, and every table states the n it was scored on and the code hash of each row.

  python scripts/make_figures.py   ->  paper/tables/{breakdown_test,shotcheck_test,shotcheck_shotbench}.md
                                       paper/tables/story_<slug>_{calls,scenes}.md   (story_<slug>_run.json)
                                       paper/tables/reference_index.md               (reference_index.json)
                                       paper/tables/reference_queries.md             (reference_*_queries.json)
  python scripts/make_figures.py --site   ->  the above, plus site/results.json and site/media/samples/
                                              (scripts/research_page.py, the research page's numbers)
A table whose JSON is not there yet is skipped, never filled in.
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


# --- story stages (P3): cost and checks per run ----------------------------------------------------

STEP_LABELS = (("pitch", "Premises"), ("questions", "Questions"), ("story_card", "Story card"), ("write", "Script"),
               ("shots", "Shot plan"))


def _step(step: str) -> str:
    return next((label for prefix, label in STEP_LABELS if step.startswith(prefix)), step)


def story_runs() -> list[str]:
    """Slugs with a story run JSON, in name order."""
    return sorted(p.stem[len("story_"):-len("_run")] for p in OUTPUTS.glob("story_*_run.json"))


def story_calls_table(slug: str) -> str | None:
    r = _load(f"story_{slug}_run")
    if r is None or not r.get("calls"):
        return None
    groups: dict[str, list] = {}
    for c in r["calls"]:
        groups.setdefault(_step(c["step"]), []).append(c)
    rows = [[label, len(cs), sum(c["input_tokens"] for c in cs), sum(c["output_tokens"] for c in cs),
             _dollars(cs), f"{sum(c['seconds'] for c in cs):.1f}", ", ".join(sorted({c["effort"] for c in cs}))]
            for label, cs in groups.items()]
    m = r["metrics"]
    rows.append(["Total", m["calls"], sum(x[2] for x in rows), sum(x[3] for x in rows), f"${m['dollars']:.4f}",
                 f"{m['seconds_in_calls']:.1f}", ""])
    head = (f"Story run `{slug}`: {r['n']['calls']} Claude calls ({r['model']}), {r['n']['scenes']} scene(s), "
            f"{r['n']['shots']} shots. Dollars from the ledger's price table; seconds are wall time per call. "
            f"Code {r['code_sha256'][:8]}.\n\n")
    return head + _md(["Step", "Calls", "Input tokens", "Output tokens", "Dollars", "Seconds", "Effort"], rows)


def _dollars(calls: list[dict]) -> str:
    if any(c["dollars"] is None for c in calls):
        return "unpriced"
    return f"${sum(c['dollars'] for c in calls):.4f}"


def story_scenes_table(slug: str) -> str | None:
    r = _load(f"story_{slug}_run")
    if r is None or not r["metrics"].get("scenes"):
        return None
    rows = [[s["scene_id"], s["valid"], s["repaired"], s["speakers_covered"], s["heading_match"], s["length_match"],
             s["words"], s["copy_rate_examples"], s["copy_rate_corpus"]] for s in r["metrics"]["scenes"]]
    shots = r["metrics"].get("shots")
    tail = ""
    if shots:
        sizes = ", ".join(f"{k} {v}" for k, v in shots["scales"].items())
        tail = (f"\nShots: {shots['count']}, {shots['seconds_on_screen']} s on screen, "
                f"{shots['durations_adjusted']} durations lengthened to fit their lines; sizes {sizes}.\n")
    head = (f"Story run `{slug}`, written scenes: Fountain format check, card fidelity and copy rate (share of "
            f"8-word runs found verbatim in the 3 example scenes shown, and in the acclaimed train corpus).\n\n")
    cols = ["Scene", "Valid Fountain", "Repaired", "Speakers covered", "Heading match", "Length match", "Words",
            "Copy rate (examples)", "Copy rate (corpus)"]
    return head + _md(cols, rows) + tail


# --- reference index (P4) ---------------------------------------------------------------------------

def reference_index_table() -> str | None:
    r = _load("reference_index")
    if r is None:
        return None
    per = r["metrics"]["per_class"]
    rows = [[c, v["n"], v["any_box"], *(v["people"].get(k, 0) for k in ("0", "1", "2", "3")), v["median_top_box_h"]]
            for c, v in per.items()]
    n = r["n"]
    split = ", ".join(f"{k} {v}" for k, v in n.get("by_split", {}).items())
    head = (f"Reference index: {n['frames']:,} middle frames from {n['films']} films ({split}). People are main "
            f"people (box at least half as tall as the tallest); 3 means 3 or more. Code {r['code_sha256'][:8]}.\n\n")
    cols = ["Size", "Frames", "Any person box", "0 people", "1", "2", "3+", "Median top box height"]
    return head + _md(cols, rows)


def reference_queries_table() -> str | None:
    rows = []
    for p in sorted(OUTPUTS.glob("reference_*_queries.json")):
        r = json.loads(p.read_text())
        m = r["metrics"]
        slug = p.stem[len("reference_"):-len("_queries")]
        rows.append([slug, m["shots"], m["fallback"]["exact"], m["fallback"]["near"], m["fallback"]["any"],
                     m["median_top1_clip"], f"{m['median_candidates']:g}", m["top1_frames_reused"], m["top1_films"],
                     r["code_sha256"][:8]])
    if not rows:
        return None
    head = ("Reference retrieval per story: people-count match level of the chosen frame (exact, off by one, "
            "size only), median CLIP cosine of the top frame to the beat, median candidate pool.\n\n")
    cols = ["Story", "Shots", "Exact", "Near", "Size only", "Median top-1 CLIP", "Median candidates",
            "Top-1 reused", "Top-1 films", "Code"]
    return head + _md(cols, rows)


def _md(cols: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(_fmt(x) for x in row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def main() -> list[Path]:
    TABLES.mkdir(parents=True, exist_ok=True)
    written = []
    tables = [("breakdown_test", breakdown_table("test")), ("shotcheck_test", shotcheck_table("test")),
              ("shotcheck_shotbench", shotcheck_table("shotbench")),
              ("reference_index", reference_index_table()), ("reference_queries", reference_queries_table())]
    for slug in story_runs():
        tables += [(f"story_{slug}_calls", story_calls_table(slug)), (f"story_{slug}_scenes", story_scenes_table(slug))]
    for name, text in tables:
        if text:
            path = TABLES / f"{name}.md"
            path.write_text(text)
            written.append(path)
            print(f"{path.relative_to(ROOT)}\n{text}")
    return written


if __name__ == "__main__":
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="Tables from data/outputs/*.json, then the README, paper and slides that use them.")
    ap.add_argument("--site", action="store_true",
                    help="also rebuild the research page's numbers and sample frames (scripts/research_page.py)")
    args = ap.parse_args()
    main()
    sys.path.insert(0, str(ROOT))
    if args.site:
        from scripts import research_page
        for p in research_page.build():
            print(p.relative_to(ROOT))
    from scripts import write_up  # last: it reads the numbers the page build just wrote
    for p in write_up.main():
        print(p.relative_to(ROOT))
