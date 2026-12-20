"""The animate Colab driver end to end on CPU (about 15 s): probe -> pick -> bake-off -> evaluate ->
winners -> tiers -> tiers table -> mispredictions, on 2 shots with fake video models, placeholder
keyframes, a fake detector and a fake embedder. Then a second run on a "fresh machine" (local outputs
deleted) must restore everything from the store and skip every step. No weights, no network.
"""

import json

import pytest

from scripts.animate.colab_animate import smoke
from scripts.animate.models import LINEUP


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return smoke(tmp_path_factory.mktemp("animate_smoke"), n_shots=2)


def test_every_step_finishes_once_and_the_second_run_skips_them_all(run):
    steps = {m[:-5] for m in run["done_markers"]}
    expected = {"look", "pick", "winners", "tiers_table", "mispredictions", "tiers_live_action",
                "tiers_anime"} | {f"probe_{m}" for m in LINEUP}
    assert expected <= steps
    assert sum(s.startswith("bakeoff_") for s in steps) == 2 * 2  # 2 picked models x 2 modes, 1 part each
    second = run["second_run"]
    assert ": start" not in second and "=== animate stage finished" in second
    assert all(f"{s}: done in an earlier session, skipped" in second for s in steps)


def test_probe_falls_back_and_picks_the_two_fastest(run):
    probe = json.loads((run["outputs"] / "animate_timing_probe.json").read_text())
    tried = {r["model"]: [p["outcome"] for p in r["plans_tried"]] for r in probe["records"]}
    assert tried["wan21-vace-14b"] == ["oom", "ok"]  # the fake runs out of memory under model offload
    assert probe["pick"]["picked"] == ["ltx25-22b-distilled", "hunyuan15-i2v-480p-distilled"]
    assert all(r["keyframe_source"] == "stills" for r in probe["records"])


def test_tiers_have_the_same_n_and_five_or_fewer_mispredictions(run):
    tiers = json.loads((run["outputs"] / "animate_tiers.json").read_text())
    for style, rows in tiers["metrics"].items():
        assert set(rows) == {"ken_burns", "flow_interp", "deep_learning"}
        assert {r["n_clips"] for r in rows.values()} == {2}, style
    mis = json.loads((run["outputs"] / "animate_mispredictions.json").read_text())
    assert 1 <= len(mis["items"]) <= 5
    assert all(i["cause"] == "" and i["strip"] for i in mis["items"])


def test_the_store_holds_results_and_clips_but_no_weights(run):
    art = run["store"] / "animate" / "artifacts"
    files = [p for p in art.rglob("*") if p.is_file()]
    assert any(p.suffix == ".mp4" for p in files)
    assert any(p.name == "animate_timing_probe.json" for p in files)
    assert not any(p.suffix in {".safetensors", ".bin", ".onnx", ".pt"} for p in files)
    assert not any("weights" in p.parts for p in files)
