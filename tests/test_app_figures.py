"""make_figures.py tables for the story run and the reference index: every number comes from a JSON."""

import json
import shutil
from pathlib import Path

import pytest

from scripts import make_figures as M

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    out = tmp_path / "outputs"
    out.mkdir()
    monkeypatch.setattr(M, "OUTPUTS", out)
    monkeypatch.setattr(M, "TABLES", tmp_path / "tables")
    monkeypatch.setattr(M, "ROOT", tmp_path)
    return out


def test_story_tables_come_from_the_run_json(outputs):
    shutil.copy(ROOT / "data/outputs/story_round-one_run.json", outputs)
    run = json.loads((outputs / "story_round-one_run.json").read_text())
    calls = M.story_calls_table("round-one")
    pitch = next(c for c in run["calls"] if c["step"] == "pitch")
    assert f"| Premises | 1 | {pitch['input_tokens']} | {pitch['output_tokens']} | ${pitch['dollars']:.4f} |" in calls
    assert f"| Total | {run['metrics']['calls']} |" in calls and f"${run['metrics']['dollars']:.4f}" in calls
    assert run["code_sha256"][:8] in calls
    scenes = M.story_scenes_table("round-one")
    s = run["metrics"]["scenes"][0]
    assert f"| {s['scene_id']} | {s['valid']} | {s['repaired']} |" in scenes and f"| {s['words']} |" in scenes
    assert f"Shots: {run['metrics']['shots']['count']}," in scenes
    written = [p.name for p in M.main()]
    assert written == ["story_round-one_calls.md", "story_round-one_scenes.md"]


def test_unpriced_calls_are_not_summed_into_a_made_up_dollar_figure(outputs):
    run = json.loads((ROOT / "data/outputs/story_round-one_run.json").read_text())
    run["calls"][0]["dollars"] = None
    (outputs / "story_x_run.json").write_text(json.dumps(run))
    assert "| Premises | 1 |" in M.story_calls_table("x") and "unpriced" in M.story_calls_table("x")


def test_reference_tables_and_missing_jsons_are_skipped(outputs):
    assert M.reference_index_table() is None and M.reference_queries_table() is None and M.story_runs() == []
    per = {c: {"n": 10 * (i + 1), "any_box": 0.5, "people": {"0": 1, "1": 2, "2": 3, "3": 4}, "median_top_box_h": 0.25}
           for i, c in enumerate(("ECS", "CS", "MS", "FS", "LS"))}
    (outputs / "reference_index.json").write_text(json.dumps({
        "n": {"frames": 2345, "films": 99, "by_split": {"train": 2000, "val": 345}},
        "metrics": {"per_class": per}, "code_sha256": "abcdef1234"}))
    (outputs / "reference_round-one_queries.json").write_text(json.dumps({
        "metrics": {"shots": 12, "fallback": {"exact": 9, "near": 2, "any": 1}, "median_top1_clip": 0.2512,
                    "median_candidates": 412.0, "top1_frames_reused": 0, "top1_films": 11}, "code_sha256": "1234abcd99"}))
    index = M.reference_index_table()
    assert "2,345 middle frames from 99 films (train 2000, val 345)" in index
    assert "| LS | 50 | 0.500 | 1 | 2 | 3 | 4 | 0.250 |" in index
    queries = M.reference_queries_table()
    assert "| round-one | 12 | 9 | 2 | 1 | 0.251 | 412 | 0 | 11 | 1234abcd |" in queries
    assert {p.name for p in M.main()} == {"reference_index.md", "reference_queries.md"}
