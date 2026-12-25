"""
The README, the paper and the slides, filled from the result files. No metric is ever typed.

    python scripts/make_figures.py          renders everything (or: python -m scripts.write_up)
    python -m scripts.write_up --pdf        and compiles the paper and the slides (needs LaTeX)

The text lives in docs/writeup/. Wherever it needs a number it names one:

    <<breakdown.test.deep_learning.boundary_exact|f3>>      a path in site/results.json (scripts/research_page.py)
    <<@shotcheck_classical_tuning:metrics.best_C|raw>>      a path in data/outputs/<name>.json
    <<table:breakdown>>                                     a table built below

An unknown path stops the build. `typed_metrics` finds numbers that look like results but were typed, and
tests/test_write_up.py fails on them and on a rendered file that no longer matches its source. PAEwall's README
drifted from its result files and a made-up recall spread through its docs; this is the guard against both.
"""

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "docs" / "writeup"
DOCUMENTS = {"README.md": "README.md", "paper/almighty_steven.tex": "paper.tex", "slides/slides.tex": "slides.tex"}
SLOT = re.compile(r"<<([^<>|\n]+?)(?:\|(\w+))?>>")


# --- numbers ---------------------------------------------------------------------------------------

def _millions(x: float) -> str:
    return f"{x / 1e9:.1f}B" if x >= 1e9 else f"{x / 1e6:.1f}M" if x >= 1e6 else f"{x / 1e3:.1f}K" if x >= 1e4 else f"{x:,}"


FORMATS = {
    "raw": str, "int": lambda x: f"{round(x):,}", "f1": lambda x: f"{x:.1f}", "f2": lambda x: f"{x:.2f}",
    "f3": lambda x: f"{x:.3f}", "signed3": lambda x: f"{x:+.3f}", "pct0": lambda x: f"{100 * x:.0f}%",
    "pct1": lambda x: f"{100 * x:.1f}%", "usd2": lambda x: f"${x:,.2f}", "si": _millions,
    "sci": lambda x: re.sub(r"(?:\.0)?e([+-])0*", r"e\1", f"{x:.1e}"), "giga": lambda x: f"{x / 1e9:.1f}",
}


class Results:
    """Reads a dotted path from site/results.json, or from one result file with @name:path."""

    def __init__(self, page: dict | None = None):
        self.page = page or json.loads((ROOT / "site" / "results.json").read_text())
        self.files: dict[str, dict] = {}

    def __getitem__(self, path: str):
        if path.startswith("@"):
            name, _, path = path[1:].partition(":")
            if name not in self.files:
                self.files[name] = json.loads((ROOT / "data" / "outputs" / f"{name}.json").read_text())
            node = self.files[name]
        else:
            node = self.page
        whole = path
        while path:
            if isinstance(node, list):
                key, _, path = path.partition(".")
                node = node[int(key)]
                continue
            # a key can hold a dot itself ("lr0.00027"), so match whole keys, longest first
            key = next((k for k in sorted(node, key=len, reverse=True) if path == k or path.startswith(k + ".")), None)
            if key is None:
                raise KeyError(f"no result at {whole!r} (stuck at {path!r})")
            node, path = node[key], path[len(key) + 1:]
        return node


# --- tables ----------------------------------------------------------------------------------------

@dataclass
class Table:
    cols: list[str]
    rows: list[list]
    align: str                                   # one of l, r, or a number (a share of the line width) per column
    fmt: list[str | None] = field(default_factory=list)
    best: tuple[int, ...] = ()                   # columns whose highest value is bold
    skip_best: tuple[int, ...] = ()              # rows left out of that comparison (reference models)

    def cells(self, bold) -> list[list[str]]:
        fmt = self.fmt or [None] * len(self.cols)
        out = [["" if v is None else FORMATS[f](v) if f else str(v) for v, f in zip(row, fmt)] for row in self.rows]
        for c in self.best:
            scored = [(self.rows[i][c], i) for i in range(len(self.rows)) if i not in self.skip_best]
            top = max(v for v, _ in scored)
            for v, i in scored:
                if v == top:
                    out[i][c] = bold(out[i][c])
        return out


MODEL_NAMES = {"naive": "Naive", "classical": "Classical", "deep": "Deep", "reference": "Reference"}


def _models(block: dict) -> list[tuple[str, str, str]]:
    return [(m["key"], MODEL_NAMES[m["tier"]], m["label"]) for m in block["models"]]


def breakdown_table(r: Results) -> Table:
    b = r["breakdown"]
    rows = [[tier, name, *(b["test"][k][c] for c in ("boundary_exact", "boundary_within_1", "int_ext", "time_of_day", "shot"))]
            for k, tier, name in _models(b)]
    return Table(["Tier", "Model", "Scene break F1", "Within 1 line", "INT/EXT", "Day/night", "Shot size"], rows,
                 "llrrrrr", [None, None] + ["f3"] * 5, best=(2, 3, 4, 5, 6))


def shotcheck_table(r: Results) -> Table:
    s = r["shotcheck"]
    rows = [[tier, name, s["test"][k]["macro_f1_5"], s["test"][k]["accuracy_5"], s["test"][k]["macro_f1_3"],
             s["shotbench"][k]["macro_f1_5"], s["shotbench"][k]["macro_f1_3"], s["test"][k]["params"],
             s["test"][k]["ms_per_image"]] for k, tier, name in _models(s)]
    refs = tuple(i for i, m in enumerate(s["models"]) if m["tier"] == "reference")
    return Table(["Tier", "Model", "Test F1 (5)", "Test acc.", "Test F1 (3)", "SB F1 (5)", "SB F1 (3)", "Params",
                  "ms / frame"], rows, "llrrrrrrr", [None, None] + ["f3"] * 5 + ["si", "f1"],
                 best=(2, 3, 4, 5, 6), skip_best=refs)


def anime_table(r: Results) -> Table:
    a = r["anime"]
    rows = [[tier, name, *(a["test"][k][c] for c in ("macro_f1_5", "accuracy_5", "macro_f1_3", "accuracy_3"))]
            for k, tier, name in _models(a)]
    return Table(["Tier", "Model", "F1 (5)", "Accuracy (5)", "F1 (3)", "Accuracy (3)"], rows, "llrrrr",
                 [None, None] + ["f3"] * 4, best=(2, 3, 4, 5))


def experiment_table(r: Results) -> Table:
    e = r["anime.experiment"]
    rows = [[a["train_frames"], a["val_macro_f1"], b["val_macro_f1"], a["val_macro_f1"] - b["val_macro_f1"]]
            for a, b in zip(e["live_action_start"], e["imagenet_start"], strict=True)]
    return Table(["Anime training frames", "Live-action start", "ImageNet start", "Gap"], rows, "rrrr",
                 ["int", "f3", "f3", "signed3"])


def data_table(r: Results) -> Table:
    d, s, a = r["breakdown.data"], r["shotcheck.data"], r["anime.data"]

    def split(block, key):
        return " / ".join(f"{block[x][key]:,}" for x in ("train", "val", "test"))
    frames = " / ".join(f"{a['frames'][x]:,}" for x in ("train", "val", "test"))
    return Table(["Dataset", "Used for", "Train / val / test", "Terms"], [
        ["MovieSum screenplays", "breakdown, and examples for the writer", f"{split(d, 'films')} films", "CC BY-NC 4.0"],
        ["trailerShotScale frames", "shotcheck, and the reference index", f"{split(s, 'frames')} frames",
         "none stated, research only"],
        ["ShotBench", "second live-action test set", f"{s['shotbench']['frames']:,} frames, test only", "Apache-2.0"],
        ["Anime frames from Sakugabooru2025", "anime shotcheck", f"{frames} frames before labeling",
         "owned by the studios, private"],
    ], "llll")


def tuning_table(r: Results) -> Table:
    b, s, a = r["breakdown.selection"], r["shotcheck.selection"], r["@shotcheck_anime_lr:metrics.by_lr"]
    c = r["@shotcheck_classical_tuning:metrics"]
    sci, f3 = FORMATS["sci"], FORMATS["f3"]

    def runs(pairs):
        return "; ".join(f"{name}: {f3(v)}" for name, v in pairs)
    sweep = [(f"{x['run'].split('_')[0]} {sci(float(x['run'].split('lr')[1]))}", x["val_f1_within_1"]) for x in b["sweep"]]
    modes = [(f"{'frozen' if m == 'features' else m} {sci(v['lr'])}", v["val_macro_f1"]) for m, v in s.items()]
    lrs = sorted(((float(k), v["best_val_macro_f1"]) for k, v in a.items()))
    return Table(["Model", "Swept on val", "Val score of each run", "Picked"], [
        ["Breakdown, ModernBERT", f"layers frozen and learning rate, on {b['subset_films']} films", runs(sweep),
         f"{b['selected']['freeze']}, {sci(b['selected']['lr'])}"],
        ["Shotcheck, HOG + LinearSVC", "regularization C", runs((f"{t['C']:g}", t["val_macro_f1"]) for t in c["tuning"]),
         f"C = {c['best_C']:g}"],
        ["Shotcheck, ResNet-50", "layers frozen, each at its own learning rate", runs(modes),
         f"full, {sci(s['full']['lr'])}"],
        ["Anime, ResNet-50", "learning rate, full fine-tuning", runs((sci(k), v) for k, v in lrs),
         sci(max(lrs, key=lambda x: x[1])[0])],
    ], "llll")


# The breakdown errors in a few words; the results file names them by label ("INT read as EXT").
BREAKDOWN_CAUSES = {"missed break": "a cut in the middle of a conversation",
                    "false break": "the label is wrong, a sentence was read as a heading",
                    "INT read as EXT": "a scene that names no place", "NIGHT read as DAY": "a scene that names no time",
                    "wide read as close": "one line that holds two shots"}


def _stage_errors(r: Results):
    for e in r["shotcheck.errors.written_up"]:
        yield "Live-action", e["label"], e["pred"], e["kind"], e
    for e in r["anime.errors.written_up"]:
        yield "Anime", e["label"], e["pred"], e["cause"].split(":")[0].lower(), e
    for e in r["breakdown.errors.written_up"]:
        yield "Breakdown", e["gold"], e["pred"], BREAKDOWN_CAUSES[e["kind"]], e


def errors_table(r: Results) -> Table:
    rows = [[stage, label, pred, why[0].upper() + why[1:]] for stage, label, pred, why, _ in _stage_errors(r)]
    return Table(["Stage", "Label", "Predicted", "What went wrong"], rows, "llll")


def calls_table(r: Results) -> Table:
    from scripts.make_figures import _step
    calls = r["@story_round-one_run:calls"]
    groups: dict[str, list] = {}
    for c in calls:
        groups.setdefault(_step(c["step"]), []).append(c)
    rows = [[label, len(cs), sum(c["dollars"] for c in cs), sum(c["seconds"] for c in cs)]
            for label, cs in [*groups.items(), ("Total", calls)]]
    return Table(["Step", "Claude calls", "Cost", "Seconds"], rows, "lrrr", [None, "int", "usd2", "f1"])


def breakdown_short_table(r: Results) -> Table:
    """One row per tier, for a slide."""
    b = r["breakdown.test"]
    rows = [[name, *(b[k][c] for c in ("boundary_exact", "int_ext", "time_of_day"))] for k, name in (
        ("naive_structure", "Rule: action after dialogue"), ("classical", "TF-IDF + logistic regression"),
        ("deep_learning", "ModernBERT, fine-tuned"))]
    return Table(["", "Scene breaks", "INT/EXT", "Day/night"], rows, "lrrr", [None] + ["f3"] * 3, best=(1, 2, 3))


def shotcheck_short_table(r: Results) -> Table:
    s = r["shotcheck"]
    rows = [[name, s["test"][k]["macro_f1_5"], s["shotbench"][k]["macro_f1_5"], s["shotbench"][k]["macro_f1_3"]] for k, name in (
        ("naive", "Random by class share"), ("classical", "HOG + linear SVM"), ("resnet50_full", "ResNet-50, fine-tuned"),
        ("vlm_shotvl", "ShotVL-7B, for scale"))]
    return Table(["", "Test, 5", "ShotBench, 5", "ShotBench, 3"], rows, "lrrr", [None] + ["f3"] * 3, best=(1, 2, 3),
                 skip_best=(3,))


TABLES = {"breakdown_short": breakdown_short_table, "shotcheck_short": shotcheck_short_table, "breakdown": breakdown_table, "shotcheck": shotcheck_table, "anime": anime_table, "experiment": experiment_table,
          "data": data_table, "tuning": tuning_table, "errors": errors_table, "calls": calls_table}


# --- the two formats -------------------------------------------------------------------------------

TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
       "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex(text: str) -> str:
    text = "".join(TEX.get(c, c) for c in text)
    return re.sub(r'"([^"]*)"', r"``\1''", text)


def markdown_table(t: Table) -> str:
    rule = ["---:" if a == "r" else "---" for a in t.align]
    rows = [t.cols, rule, *t.cells(lambda s: f"**{s}**")]
    return "\n".join("| " + " | ".join(c.replace("|", "\\|") for c in row) + " |" for row in rows)


def tex_table(t: Table, spec: str | None = None) -> str:
    cells = [[tex(c) if not c.startswith("\0") else r"\textbf{" + tex(c[1:]) + "}" for c in row]
             for row in t.cells(lambda s: "\0" + s)]
    lines = [" & ".join(r"\textbf{" + tex(c) + "}" if c else "" for c in t.cols), *(" & ".join(row) for row in cells)]
    return "\n".join([r"\begin{tabular}{" + (spec or t.align) + "}", r"\toprule", lines[0] + r" \\", r"\midrule",
                      ("\n" + r"\addlinespace" + "\n" if spec else "\n").join(x + r" \\" for x in lines[1:]),
                      r"\bottomrule", r"\end{tabular}"])


def tex_errors(r: Results, stage: str) -> str:
    """The five of one stage in full: what it said, why, and the fix."""
    out = [r"\begin{enumerate}[leftmargin=*]"]
    for s, label, pred, why, e in _stage_errors(r):
        if s == stage:
            fix = "Fix, measured." if e.get("tested") else "Fix."
            what = why[0].upper() + why[1:]
            cause = e["cause"].split(": ", 1)[1] if stage == "Anime" else e["cause"]
            cause = cause[0].upper() + cause[1:]
            out.append(rf"\item \textbf{{{tex(what)}}} (label {tex(label)}, predicted {tex(pred)}). {tex(cause)} "
                       rf"\emph{{{fix}}} {tex(e['mitigation'])}")
    return "\n".join([*out, r"\end{enumerate}"])


def fill(source: str, kind: str, results: Results) -> str:
    def value(m: re.Match) -> str:
        path, fmt = m.group(1).strip(), m.group(2)
        if path.startswith("table:"):
            name, _, spec = path[6:].partition(":")
            t = TABLES[name](results)
            return markdown_table(t) if kind == "md" else tex_table(t, spec or None)
        if path.startswith("errors:"):
            return tex_errors(results, path[7:])
        text = FORMATS[fmt or "raw"](results[path])
        return text if kind == "md" else tex(text)
    return SLOT.sub(value, source)


NOTE = "Generated from docs/writeup/{} by scripts/make_figures.py. Edit that file, not this one."


def render(target: str, results: Results | None = None) -> str:
    source = DOCUMENTS[target]
    kind = "md" if source.endswith(".md") else "tex"
    note = NOTE.format(source)
    return (f"<!-- {note} -->\n" if kind == "md" else f"% {note}\n") + \
        fill((SOURCES / source).read_text(), kind, results or Results())


# --- typed numbers ---------------------------------------------------------------------------------

LOOKS_LIKE_A_RESULT = re.compile(r"(?<![\w.\-/])(?:\d*\.\d{2,}|\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?\\?%)(?![\w.]*(?:\\|em\b|in\b|pt\b))")


def typed_metrics(source: str) -> list[str]:
    """Numbers in the text that look like results: 2+ decimals, thousands, or a percent. Slots, code and links do not count."""
    text = SLOT.sub(" ", source)
    text = re.sub(r"```.*?```|`[^`\n]*`|https?://\S+|\\(?:includegraphics|url|href|cite\w*)(?:\[[^\]]*\])?\{[^}]*\}|(?m:(?:^|\s)%.*$)",
                  " ", text, flags=re.S)
    text = re.sub(r"\d*\.\d+\\(?:line|text|column)width", " ", text)
    return LOOKS_LIKE_A_RESULT.findall(text)


def main() -> list[Path]:
    from scripts import paper_figures
    results = Results()
    written = paper_figures.build(results)
    for target, source in DOCUMENTS.items():
        if (SOURCES / source).exists():
            path = ROOT / target
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render(target, results))
            written.append(path)
    return written


def compile_pdf(target: str) -> Path:
    """LaTeX to PDF. Raises with the first LaTeX error, and on any citation or reference that points nowhere."""
    source = ROOT / target
    latex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", source.name]
    steps = [latex, ["bibtex", source.stem], latex, latex] if r"\bibliography{" in source.read_text() else [latex, latex]
    for step in steps:
        done = subprocess.run(step, cwd=source.parent, capture_output=True, text=True, errors="replace")
        if done.returncode:
            raise RuntimeError(f"{' '.join(step)} failed:\n" + "\n".join(done.stdout.splitlines()[-15:]))
    if lost := re.findall(r"LaTeX Warning: (?:Citation|Reference) .*undefined.*", done.stdout):
        raise RuntimeError("\n".join(lost))
    return source.with_suffix(".pdf")


if __name__ == "__main__":
    import sys
    built = main()
    if "--pdf" in sys.argv:
        built += [compile_pdf(t) for t in DOCUMENTS if t.endswith(".tex") and (ROOT / t).exists()]
    for p in built:
        print(p.relative_to(ROOT))
