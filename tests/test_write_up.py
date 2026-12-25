"""The README, paper and slides can only show numbers that come from result files, and only current ones."""

import re

import pytest

from scripts import write_up as w

BUILT = [t for t, s in w.DOCUMENTS.items() if (w.SOURCES / s).exists()]
NOT_RESULTS = {"3.13", r"95\%"}   # a Python version, and the width of a bootstrap range


@pytest.fixture(scope="module")
def results():
    return w.Results()


@pytest.mark.parametrize("target", BUILT)
def test_the_rendered_file_matches_its_source(target, results):
    assert (w.ROOT / target).read_text() == w.render(target, results), f"{target} is stale: run python scripts/make_figures.py"


@pytest.mark.parametrize("target", BUILT)
def test_no_result_is_typed_and_no_slot_is_left(target, results):
    typed = [x for x in w.typed_metrics((w.SOURCES / w.DOCUMENTS[target]).read_text()) if x not in NOT_RESULTS]
    assert not typed, f"typed numbers in {w.DOCUMENTS[target]}: {typed}"
    assert "<<" not in w.render(target, results)


@pytest.mark.parametrize("target", BUILT)
def test_her_writing_rules(target, results):
    text = w.render(target, results)
    assert "\u2014" not in text and "---" not in re.sub(r"\|[ :|-]+\|", "", text), "no em dashes"


def test_typed_metrics_catches_results_and_lets_slots_code_and_links_through():
    assert w.typed_metrics("F1 is 0.886 on 14,608 frames, up 12%") == ["0.886", "14,608", "12%"]
    assert w.typed_metrics(r"up 12\% here") == [r"12\%"]
    assert w.typed_metrics("<<a.b|f3>> `0.886` https://x.org/0.886 HunyuanVideo-1.5 port 8611 kappa of 0.7") == []
    assert w.typed_metrics(r"\includegraphics[width=0.92\linewidth]{a} p{0.24\linewidth}") == []


def test_an_unknown_number_stops_the_build(results):
    with pytest.raises(KeyError):
        w.fill("<<breakdown.test.deep_learning.made_up|f3>>", "md", results)


def test_paths_reach_lists_and_keys_with_dots():
    r = w.Results({"runs": {"lr0.001": [{"f1": 0.5}]}})
    assert r["runs.lr0.001.0.f1"] == 0.5


def test_formats():
    f = w.FORMATS
    assert (f["sci"](2.7e-4), f["sci"](1e-3), f["sci"](9e-5)) == ("2.7e-4", "1e-3", "9e-5")
    assert (f["si"](23518277), f["si"](8767123696), f["si"](12241), f["si"](5)) == ("23.5M", "8.8B", "12.2K", "5")
    assert (f["signed3"](0.0027), f["signed3"](-0.0069)) == ("+0.003", "-0.007")


def test_best_value_is_bold_and_reference_rows_do_not_compete(results):
    t = w.Table(["Model", "F1"], [["ours", 0.8], ["reference", 0.9]], "lr", [None, "f3"], best=(1,), skip_best=(1,))
    assert "**0.800**" in w.markdown_table(t) and "**0.900**" not in w.markdown_table(t)
    assert r"\textbf{0.800}" in w.tex_table(t)


def test_tex_escapes():
    assert w.tex('50% of "a_b" & $3') == r"50\% of ``a\_b'' \& \$3"


def test_readme_links_point_at_files_that_exist():
    text = (w.ROOT / "README.md").read_text()
    missing = [x for x in re.findall(r"\]\((?!https?:|#)([^)#]+)", text) if not (w.ROOT / x).exists()]
    assert not missing


def test_claims_made_in_words_still_match_the_numbers(results):
    """Two headlines once said more than the data did. If a rerun moves these, the wording has to change with them."""
    b = results["breakdown.test"]
    assert b["classical_text_only"]["boundary_exact"] > 0.75 * b["classical"]["boundary_exact"]  # "words do most of the work"
    start, adabn, tuned = (results["anime.test"][k]["macro_f1_5"] for k in (
        "zeroshot_resnet50_full", "zeroshot_adabn_resnet50_full", results["anime.selected"]))
    assert 0.4 < (adabn - start) / (tuned - start) < 0.6  # "half of the anime gain needs no labels"
