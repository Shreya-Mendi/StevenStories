"""
The two charts of the paper and the slides, drawn from site/results.json as vector PDFs (static, light background).

    python scripts/make_figures.py     -> {paper,slides}/figures/{confusion,anime_start}.pdf

Colors are the validated default palette of the chart guide used on this project: blue and orange for the two
starts (both named at the end of their line), one blue ramp for the confusion matrix.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FONTS = {"paper": {"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix"},
         "slides": {"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]}}
BLUE, ORANGE, INK, QUIET, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
RAMP = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be"]


def _style(where: str):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({**FONTS[where], "font.size": 9, "text.color": INK, "axes.labelcolor": QUIET, "xtick.color": QUIET,
                                "ytick.color": QUIET, "axes.edgecolor": GRID, "pdf.fonttype": 42})
    import matplotlib.pyplot as plt
    return plt


def _save(fig, where: str, name: str) -> Path:
    path = ROOT / where / "figures" / f"{name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", transparent=True, pad_inches=0.02, metadata={"CreationDate": None})  # same input, same file
    return path


def confusion(results, where: str) -> Path:
    """Where the live-action grader's errors fall: counts, shaded by the share of the true size's frames."""
    from matplotlib.colors import LinearSegmentedColormap
    plt = _style(where)
    names, m = results["shotcheck.full_test.labels"], results["shotcheck.full_test.confusion"]
    share = [[v / sum(row) for v in row] for row in m]
    fig, ax = plt.subplots(figsize=(2.7, 2.5))
    ax.imshow(share, cmap=LinearSegmentedColormap.from_list("blue", RAMP), vmin=0, vmax=1)
    for i, row in enumerate(m):
        for j, v in enumerate(row):
            ax.text(j, i, v, ha="center", va="center", color="white" if share[i][j] > 0.55 else INK if v else QUIET)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xticks([x + 0.5 for x in range(len(names) - 1)], minor=True)
    ax.set_yticks([x + 0.5 for x in range(len(names) - 1)], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Predicted size")
    ax.set_ylabel("Labeled size")
    path = _save(fig, where, "confusion")
    plt.close(fig)
    return path


def anime_start(results, where: str) -> Path:
    """The focused experiment: val macro-F1 by the number of anime training frames, from two starts."""
    plt = _style(where)
    e = results["anime.experiment"]
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for key, color, name, dy, va in (("live_action_start", BLUE, "Live-action start", 7, "bottom"), ("imagenet_start", ORANGE, "ImageNet start", -13, "top")):
        x, y = [r["train_frames"] for r in e[key]], [r["val_macro_f1"] for r in e[key]]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate(name, (x[-1], y[-1]), (0, dy), textcoords="offset points", ha="right", va=va, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:,}" for v in x])
    ax.minorticks_off()
    ax.set_xlabel("Anime training frames")
    ax.set_ylabel("Val macro-F1, 5 sizes")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    path = _save(fig, where, "anime_start")
    plt.close(fig)
    return path


def build(results) -> list[Path]:
    return [draw(results, where) for where in FONTS for draw in (confusion, anime_start)]
