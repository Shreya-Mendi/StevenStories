"""The written-up mispredictions: each is a real error of the selected model, and every number in
its cause text comes from the slices in the same results file (the text is filled from them)."""

import json
import re
from pathlib import Path

import pytest

OUT = Path(__file__).resolve().parents[1] / "data" / "outputs"


def _load(name):
    path = OUT / f"{name}.json"
    if not path.exists():
        pytest.skip(f"{path.name} not built")
    return json.loads(path.read_text())


def _no_em_dash(text):
    assert "\u2014" not in text


def test_breakdown_errors_are_errors_with_one_per_head():
    rec = _load("breakdown_errors")
    picks = rec["metrics"]["mispredictions"]
    assert len(picks) == 5
    assert {p["head"] for p in picks} == {"boundary", "int_ext", "time_of_day", "shot"}
    for p in picks:
        assert p["gold"] != p["pred"]
        _no_em_dash(p["cause"] + p["mitigation"])
        assert "{" not in p["cause"] + p["mitigation"]


def test_breakdown_cause_numbers_match_slices():
    rec = _load("breakdown_errors")
    sl, picks = rec["metrics"]["slices"], rec["metrics"]["mispredictions"]
    b = sl["boundary"]
    assert f"{b['dialogue_to_dialogue_found']} of {b['dialogue_to_dialogue_breaks']:,}" in picks[0]["cause"]
    assert f"{b['false_breaks_next_to_found_break']:,} of the {b['false_breaks']:,}" in picks[1]["cause"]
    assert f"{sl['shot']['cue_mid_line']['errors']} of the {sl['shot']['errors']}" in picks[4]["cause"]


def test_shotcheck_errors_are_errors_and_numbers_match():
    rec = _load("shotcheck_errors")
    sl, picks = rec["metrics"]["slices"], rec["metrics"]["mispredictions"]
    assert sl["rerun_matches_saved_labels"] == 1.0
    assert len(picks) == 5 and len({p["kind"] for p in picks}) == 5
    for p in picks:
        assert p["label"] != p["pred"]
        _no_em_dash(p["cause"] + p["mitigation"])
    assert f"{sl['ecs_cs_errors']} of the {sl['errors']} errors" in picks[1]["cause"]
    assert f"{sl['errors'] - sl['errors_at_3_sizes']} of the {sl['errors']}" in picks[1]["mitigation"]
    assert f"{sl['abstain']['errors_held']} of the {sl['errors']}" in picks[0]["mitigation"]
    assert picks[0]["held_by_abstain"]
    ws = sl["wide_shortcut"]
    assert re.search(rf"n={ws['LS_with_person']['n']}\b", picks[3]["cause"])
    assert f"On {sl['qwen_agrees_with_resnet']} of the {sl['errors']}" in picks[4]["cause"]
