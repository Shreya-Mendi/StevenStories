"""Timing probe, keyframe contract, identity, the evaluator's new parts and H.264 clips, on CPU fakes.

Expected values were written from the definitions before the code ran. No weights, no network.
"""

import json

import numpy as np
import pytest
from PIL import Image

from scripts.animate import bakeoff, evaluate_bakeoff as ev, identity, keyframes as kf
from scripts.animate import timing_probe as tp
from scripts.animate.camera_grader import DEFAULT_THRESHOLDS, textured_image
from scripts.animate.clips import clip_codec, ffmpeg_path, read_clip, write_clip
from scripts.animate.fakes import FakeVideoGenerator, fake_embed, fake_loader, fake_person_boxes
from scripts.animate.ken_burns import ken_burns_frames
from src.almighty import runlog

SHOT = bakeoff.Shot("S02_01", "dolly_right", "A man walks the harbor.", characters=("ARTHUR",),
                    scale="LS", people_in_frame=1)


@pytest.fixture(scope="module")
def still():
    return Image.fromarray(textured_image(np.random.default_rng(7), 240, 416, "noise"))


# --- timing probe ---------------------------------------------------------------------------------

def test_probe_falls_back_to_the_next_memory_plan_on_oom(tmp_path, still):
    load = fake_loader(seconds={})
    rec = tp.probe_model("wan21-vace-14b", SHOT, still, tmp_path, load=load, codec="mp4v",
                         log=lambda *_: None)
    assert [p["outcome"] for p in rec["plans_tried"]] == ["oom", "ok"]
    assert rec["fits"] and rec["memory_plan"] == "sequential"
    assert rec["num_frames"] == 49 and rec["fps"] == 16 and rec["planned_frames"] == 49
    assert rec["clip_seconds"] == round(49 / 16, 3)
    assert rec["seconds_per_video_second"] == round(rec["seconds_per_clip"] / (49 / 16), 2)
    assert (tmp_path / "wan21-vace-14b" / "live_action" / "S02_01.mp4").exists()


def test_probe_records_a_model_that_never_fits(tmp_path, still):
    load = fake_loader(oom={"hunyuan15-i2v-480p-distilled": ("model", "sequential")}, seconds={})
    rec = tp.probe_model("hunyuan15-i2v-480p-distilled", SHOT, still, tmp_path, load=load,
                         log=lambda *_: None)
    assert not rec["fits"] and [p["outcome"] for p in rec["plans_tried"]] == ["oom", "oom"]


def test_probe_stops_on_an_error_that_is_not_memory(tmp_path, still):
    def load(model_key, plan):
        raise ValueError("gated repo")

    rec = tp.probe_model("wan21-vace-14b", SHOT, still, tmp_path, load=load, log=lambda *_: None)
    assert not rec["fits"] and len(rec["plans_tried"]) == 1 and "gated repo" in rec["error"]


def test_pick_takes_the_two_fastest_that_fit_per_video_second():
    recs = [
        {"model": "ltx25-22b-distilled", "fits": True, "seconds_per_video_second": 30.0,
         "fits_40gb_card": True},
        {"model": "wan21-vace-14b", "fits": True, "seconds_per_video_second": 12.0,
         "fits_40gb_card": False, "peak_reserved_gb": 61.0},
        {"model": "hunyuan15-i2v-480p-distilled", "fits": True, "seconds_per_video_second": 20.0,
         "fits_40gb_card": True},
    ]
    p = tp.pick_models(recs)
    assert p["picked"] == ["hunyuan15-i2v-480p-distilled", "ltx25-22b-distilled"]
    assert "exceeds a 40 GB card" in p["reasons"]["wan21-vace-14b"]
    recs[2]["fits"] = False
    assert tp.pick_models(recs)["picked"] == ["ltx25-22b-distilled"]


def test_projection_scales_with_frames_and_modes():
    recs = [{"model": "wan21-vace-14b", "seconds_per_clip": 49.0, "num_frames": 49}]
    shots = [bakeoff.Shot("a", "static", ""), bakeoff.Shot("b", "static", "", duration_s=5.0)]
    proj = tp.project_minutes(recs, ["wan21-vace-14b"], shots, n_modes=2)
    # 1 s per frame: (49 + 81) frames x 2 modes = 260 s
    assert proj["wan21-vace-14b"] == {"clips": 4, "minutes": round(260 / 60, 1),
                                      "seconds_per_clip_probe": 49.0}


def test_is_oom_reads_the_message():
    assert tp.is_oom(RuntimeError("CUDA out of memory. Tried to allocate"))
    assert not tp.is_oom(ValueError("shape mismatch"))


# --- keyframes ------------------------------------------------------------------------------------

def test_keyframe_contract_and_placeholders(tmp_path):
    shots = [{"id": "S01", "scale": "MS", "characters": ["A", "B"], "people_in_frame": 2},
             {"id": "S02", "scale": "ECS", "characters": []}]
    Image.new("RGB", (64, 36)).save((tmp_path / "anime").mkdir(parents=True) or tmp_path / "anime" / "S01.jpg")
    assert kf.check_keyframes(tmp_path, ["S01", "S02"]) == {
        "live_action": {"found": 0, "missing": ["S01", "S02"]},
        "anime": {"found": 1, "missing": ["S02"]}}
    made = kf.placeholder_keyframes(shots, tmp_path, size=(208, 120))
    assert len(made) == 3  # the existing anime/S01.jpg is kept
    assert kf.keyframe_path(tmp_path, "anime", "S01").suffix == ".jpg"
    img = np.asarray(Image.open(kf.keyframe_path(tmp_path, "live_action", "S01")))
    assert img.shape == (120, 208, 3)


# --- identity -------------------------------------------------------------------------------------

def test_sample_indices_and_main_box():
    assert identity.sample_indices(73, 8) == [0, 10, 21, 31, 41, 51, 62, 72]
    assert identity.sample_indices(5, 8) == [0, 1, 2, 3, 4]
    boxes = np.array([[0, 0, 10, 10], [0, 0, 100, 50]])
    assert identity.main_box(boxes, (100, 200, 3)).tolist() == [0, 0, 100, 50]
    assert identity.main_box(np.array([[0, 0, 5, 5]]), (100, 200, 3)) is None
    assert identity.main_box(np.zeros((0, 4)), (100, 200, 3)) is None


def test_identity_scores_math():
    e = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    s = identity.identity_scores(e)
    assert s["identity_to_keyframe"] == pytest.approx(50.0)  # (100 + 0) / 2
    assert s["identity_min"] == pytest.approx(0.0)
    assert s["identity_pairwise"] == pytest.approx(100.0 / 3)


def test_clip_identity_needs_a_person_in_the_first_frame():
    frames = np.zeros((10, 60, 100, 3), np.uint8)
    calls = []

    def none_first(f):  # the detector finds nobody in the first sampled frame only
        calls.append(1)
        return np.zeros((0, 4)) if len(calls) == 1 else fake_person_boxes(f)

    r = identity.clip_identity(frames, none_first, fake_embed)
    assert r["identity_to_keyframe"] is None
    ok = identity.clip_identity(frames, fake_person_boxes, fake_embed)
    assert ok["identity_to_keyframe"] == pytest.approx(100.0) and ok["n_with_person"] == 8


# --- evaluator ------------------------------------------------------------------------------------

def test_resample_to_fps_puts_clips_on_one_time_grid():
    f24 = np.arange(73)[:, None, None, None] * np.ones((1, 2, 2, 3), np.uint8)
    idx = ev.resample_to_fps(f24, 24)[:, 0, 0, 0].tolist()
    assert idx[:4] == [0, 3, 6, 9] and len(idx) == 25
    f16 = np.arange(49)[:, None, None, None] * np.ones((1, 2, 2, 3), np.uint8)
    assert ev.resample_to_fps(f16, 16)[:, 0, 0, 0].tolist()[:4] == [0, 2, 4, 6]


def _clips(tmp_path, model, styles=("live_action",), moves=("dolly_in", "static")):
    shots = [bakeoff.Shot(f"s{i}", m, "x", characters=("A",)) for i, m in enumerate(moves)]
    stills = tmp_path / "stills"
    rng = np.random.default_rng(1)
    for st in styles:
        (stills / st).mkdir(parents=True, exist_ok=True)
        for s in shots:
            Image.fromarray(textured_image(rng, 150, 260, "noise")).save(stills / st / f"{s.shot_id}.png")
    gen = bakeoff.KenBurnsGenerator(fps=12, num_frames=25, size=(192, 112))
    bakeoff.run_bakeoff(model, shots, stills, tmp_path / "clips", styles=styles,
                        load_generator=lambda k, m: gen, log=lambda *_: None)
    return shots, stills


def test_evaluate_model_adds_identity_8fps_consistency_and_speed(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "OUTPUTS", tmp_path / "out")
    _clips(tmp_path, "ken_burns")
    ident = lambda fr: identity.clip_identity(fr, fake_person_boxes, fake_embed)  # noqa: E731
    r = ev.evaluate_model("ken_burns", tmp_path / "clips", thresholds=DEFAULT_THRESHOLDS,
                          identity_fn=ident, only={("live_action", "s0"), ("live_action", "s1")})
    m = r["metrics"]["overall"]
    assert m["n_clips"] == 2 and m["n_identity"] == 2 and m["camera_accuracy"] == 1.0
    assert m["identity_to_keyframe"] > 50 and m["temporal_consistency_ssim_8fps"] is not None
    assert m["seconds_per_video_second"] is not None
    saved = json.loads((tmp_path / "out" / "animate_bakeoff_ken_burns.json").read_text())
    assert saved["config"]["identity"] is True


def test_pick_winners_orders_by_camera_then_identity_then_speed():
    res = {
        "a": {"metrics": {"anime": {"camera_accuracy": 0.6, "identity_to_keyframe": 90,
                                    "seconds_per_video_second": 10, "n_clips": 10}}},
        "b": {"metrics": {"anime": {"camera_accuracy": 0.6, "identity_to_keyframe": 95,
                                    "seconds_per_video_second": 50, "n_clips": 10}}},
        "c": {"metrics": {"anime": {"camera_accuracy": 0.5, "identity_to_keyframe": 99,
                                    "seconds_per_video_second": 1, "n_clips": 10}}},
    }
    w = ev.pick_winners(res, styles=["anime"])
    assert w["anime"]["winner"] == "b"
    assert [r["model"] for r in w["anime"]["ranking"]] == ["b", "a", "c"]


def test_tiers_table_needs_every_tier_on_the_same_clips(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "OUTPUTS", tmp_path / "out")
    _clips(tmp_path, "ken_burns")
    _clips(tmp_path, "flow_interp")
    _clips(tmp_path, "wan21-vace-14b")
    winners = {"live_action": {"winner": "wan21-vace-14b"}}
    t = ev.tiers_table(winners, tmp_path / "clips", thresholds=DEFAULT_THRESHOLDS)
    assert set(t["table"]["live_action"]) == {"ken_burns", "flow_interp", "deep_learning"}
    assert {v["n_clips"] for v in t["table"]["live_action"].values()} == {2}
    (tmp_path / "clips" / "flow_interp" / "live_action" / "s1.json").unlink()
    with pytest.raises(ValueError):
        ev.tiers_table(winners, tmp_path / "clips", thresholds=DEFAULT_THRESHOLDS, save=False)


def test_mispredictions_put_camera_misses_first():
    rows = [
        {"model": "m", "style": "anime", "shot_id": "b", "move": "static", "requested": "static",
         "predicted": "static", "correct": True, "ssim": 0.9, "ssim_8fps": 0.9, "identity_to_keyframe": 60},
        {"model": "m", "style": "anime", "shot_id": "a", "move": "dolly_in", "requested": "in",
         "predicted": "static", "correct": False, "ssim": 0.99, "ssim_8fps": 0.99,
         "identity_to_keyframe": 95},
        {"model": "m", "style": "anime", "shot_id": "c", "move": "static", "requested": "static",
         "predicted": "static", "correct": True, "ssim": 0.8, "ssim_8fps": 0.8, "identity_to_keyframe": 90},
    ]
    items = ev.mispredictions(rows, k=2)
    assert [i["shot_id"] for i in items] == ["a", "b"]
    assert "under the grader's thresholds" in items[0]["suggested_cause"]
    assert items[0]["cause"] == "" and items[0]["mitigation"] == ""


# --- bake-off runner with frame plans ------------------------------------------------------------

def test_run_bakeoff_passes_each_models_frame_plan(tmp_path, still):
    (tmp_path / "kf" / "anime").mkdir(parents=True)
    still.save(tmp_path / "kf" / "anime" / "S02_01.png")
    shot = bakeoff.Shot("S02_01", "dolly_right", "x", duration_s=4.0, characters=("A",))
    gen = FakeVideoGenerator("wan21-vace-14b", "sequential")
    bakeoff.run_bakeoff("wan21-vace-14b", [shot], tmp_path / "kf", tmp_path / "clips", styles=["anime"],
                        load_generator=lambda k, m: gen, log=lambda *_: None, codec="h264")
    rec = json.loads((tmp_path / "clips" / "wan21-vace-14b" / "anime" / "S02_01.json").read_text())
    assert rec["planned_frames"] == rec["num_frames"] == 65 and rec["fps"] == 16
    assert rec["clip_seconds"] >= 4.0 and rec["characters"] == ["A"]
    assert rec["memory_plan"] == "sequential" and rec["codec"] == clip_codec("h264")


@pytest.mark.skipif(ffmpeg_path() is None, reason="no ffmpeg")
def test_h264_clip_round_trips(tmp_path):
    frames = ken_burns_frames(textured_image(np.random.default_rng(2), 200, 360, "noise"), "dolly_in",
                              fps=24, seconds=1.0, size=(208, 120))
    p = write_clip(frames, tmp_path / "c.mp4", 24, codec="h264")
    back, fps = read_clip(p)
    assert back.shape == frames.shape and fps == pytest.approx(24, abs=0.01)
    assert np.abs(back.astype(int) - frames.astype(int)).mean() < 6
    assert not (tmp_path / "c.partial.mp4").exists()
