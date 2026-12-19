"""Tests for the animate stage. Expected values were written before the code was first run.

Everything here runs on CPU with synthetic textured images. Tests that load real model weights
(CLIP) download them, so they run only on Colab with ALMIGHTY_MODEL_TESTS=1 set, never just
because torch happens to be importable.
"""

import json
import os

import cv2
import numpy as np
import pytest
from PIL import Image

from scripts.animate import bakeoff, camera_grader, evaluate_bakeoff
from scripts.animate.camera_grader import (
    DEFAULT_THRESHOLDS, classify, clip_motion, clip_temporal_consistency, synthetic_clips,
    temporal_consistency, textured_image, tune_thresholds,
)
from scripts.animate.camera_moves import (
    GRADED_CLASS, GRADED_CLASSES, LTX2_CAMERA_LORA, MOVES, CAMERA_PROMPT, normalize_move,
)
from scripts.animate.clips import read_clip, to_uint8_frames, write_clip
from scripts.animate.flow_interp import interpolate, keyframe_clip
from scripts.animate.ken_burns import ken_burns_frames
from scripts.animate.models import VIDEO_MODELS, camera_control_for, fit_image
from src.almighty import runlog


@pytest.fixture(scope="module")
def texture():
    return textured_image(np.random.default_rng(123), 216, 384, "noise")


def _content_shift(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    """Where the center patch of a ended up in b: (dx, dy) in pixels, by template matching."""
    ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    h, w = ga.shape
    ph, pw = h // 3, w // 3
    y0, x0 = (h - ph) // 2, (w - pw) // 2
    res = cv2.matchTemplate(gb, ga[y0:y0 + ph, x0:x0 + pw], cv2.TM_CCOEFF_NORMED)
    _, _, _, (bx, by) = cv2.minMaxLoc(res)
    return bx - x0, by - y0


# --- camera vocabulary ----------------------------------------------------------------------

def test_every_move_has_a_graded_class_and_a_prompt():
    assert set(GRADED_CLASS) == set(MOVES) == set(CAMERA_PROMPT)
    assert set(GRADED_CLASS.values()) == set(GRADED_CLASSES)
    assert GRADED_CLASS["pan_left"] == GRADED_CLASS["dolly_left"] == "left"
    assert GRADED_CLASS["tilt_up"] == GRADED_CLASS["jib_up"] == "up"


def test_normalize_move_accepts_shot_list_spellings():
    assert normalize_move("Dolly In") == "dolly_in"
    assert normalize_move("push-in") == "dolly_in"
    assert normalize_move("pan left") == "pan_left"
    assert normalize_move("crane up") == "jib_up"
    assert normalize_move("locked off") == "static"
    with pytest.raises(ValueError):
        normalize_move("barrel roll")


def test_ltx2_has_seven_camera_loras_and_pan_tilt_fall_back_to_prompt():
    loras = {m: l for m, l in LTX2_CAMERA_LORA.items() if l is not None}
    assert set(loras) == {"static", "dolly_in", "dolly_out", "dolly_left", "dolly_right", "jib_up",
                          "jib_down"}
    assert loras["dolly_in"].repo_id == "Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-In"
    assert loras["jib_down"].weight_name == "ltx-2-19b-lora-camera-control-jib-down.safetensors"
    ltx = VIDEO_MODELS["ltx2-19b"]
    assert camera_control_for(ltx, "dolly_in")["mode"] == "lora"
    for move in ("pan_left", "pan_right", "tilt_up", "tilt_down"):
        assert camera_control_for(ltx, move)["mode"] == "prompt"
    for key in ("wan22-ti2v-5b", "hunyuan15-i2v-480p-distilled"):
        assert all(camera_control_for(VIDEO_MODELS[key], m)["mode"] == "prompt" for m in MOVES)


def test_shared_clip_settings_fit_every_frame_rule():
    for spec in VIDEO_MODELS.values():
        assert (spec.num_frames - 1) % 4 == 0
        if spec.key == "ltx2-19b":
            assert (spec.num_frames - 1) % 8 == 0 and spec.width % 32 == 0 and spec.height % 32 == 0
        assert spec.unverified, "every entry must say what is not yet checked"


def test_fit_image_center_crops_to_target_size():
    im = Image.fromarray(np.zeros((300, 1000, 3), np.uint8))
    assert fit_image(im, (832, 480)).size == (832, 480)
    im = Image.fromarray(np.zeros((1000, 300, 3), np.uint8))
    assert fit_image(im, (832, 480)).size == (832, 480)


# --- Ken Burns ------------------------------------------------------------------------------

def test_ken_burns_frame_count_size_and_determinism(texture):
    a = ken_burns_frames(texture, "dolly_in", fps=12, seconds=2.0, size=(160, 96))
    b = ken_burns_frames(texture, "dolly_in", fps=12, seconds=2.0, size=(160, 96))
    assert a.shape == (24, 96, 160, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert ken_burns_frames(texture, "pan_left", fps=24, seconds=3.0, size=(832, 480)).shape == (
        72, 480, 832, 3)


def test_ken_burns_static_has_no_motion(texture):
    f = ken_burns_frames(texture, "static", fps=12, seconds=1.0, size=(160, 96))
    assert all(np.array_equal(f[0], x) for x in f)


@pytest.mark.parametrize("move,sign", [
    ("dolly_left", (1, 0)), ("pan_right", (-1, 0)), ("jib_up", (0, 1)), ("tilt_down", (0, -1)),
])
def test_ken_burns_follows_the_sign_convention(texture, move, sign):
    f = ken_burns_frames(texture, move, fps=12, seconds=1.0, size=(256, 144), travel=0.2)
    dx, dy = _content_shift(f[0], f[-1])
    assert np.sign(dx) == sign[0] and np.sign(dy) == sign[1]
    assert max(abs(dx), abs(dy)) >= 0.15 * (256 if sign[0] else 144)


def test_ken_burns_dolly_in_magnifies_the_center(texture):
    f = ken_burns_frames(texture, "dolly_in", fps=12, seconds=1.0, size=(256, 144), zoom=1.3)
    # The first frame's center 1/1.3 crop, scaled back up, should match the last frame.
    h, w = f.shape[1:3]
    ch, cw = round(h / 1.3), round(w / 1.3)
    first_center = f[0][(h - ch) // 2:(h - ch) // 2 + ch, (w - cw) // 2:(w - cw) // 2 + cw]
    up = cv2.resize(first_center, (w, h), interpolation=cv2.INTER_LINEAR)
    err = np.abs(up.astype(float) - f[-1].astype(float)).mean()
    assert err < 6.0


def test_clip_round_trips_through_mp4(tmp_path, texture):
    f = ken_burns_frames(texture, "dolly_out", fps=12, seconds=1.0, size=(160, 96))
    path = write_clip(f, tmp_path / "c.mp4", fps=12)
    back, fps = read_clip(path)
    assert back.shape == f.shape and fps == pytest.approx(12, abs=0.01)
    assert np.abs(back.astype(float) - f.astype(float)).mean() < 8.0


def test_to_uint8_frames_handles_float_and_batch_axis():
    x = np.full((1, 3, 8, 10, 3), 0.5, np.float32)
    out = to_uint8_frames(x)
    assert out.shape == (3, 8, 10, 3) and out.dtype == np.uint8 and out[0, 0, 0, 0] == 128


# --- the camera grader --------------------------------------------------------------------------

def test_grader_recovers_moves_on_heldout_synthetic_clips():
    train = synthetic_clips(4, seed=0, size=(192, 108), fps=12, seconds=2.0)
    test = synthetic_clips(4, seed=1, size=(224, 126), fps=12, seconds=2.5)
    thresholds, train_acc, _ = tune_thresholds([clip_motion(c.frames).summary() for c in train],
                                               [c.label for c in train])
    predicted = [classify(clip_motion(c.frames), thresholds) for c in test]
    acc = np.mean([p == c.label for p, c in zip(predicted, test)])
    assert train_acc >= 0.95
    assert acc >= 0.90, list(zip([c.label for c in test], predicted))


def test_grader_detects_static_and_each_move_with_default_thresholds(texture):
    rng = np.random.default_rng(7)
    still = ken_burns_frames(texture, "static", fps=24, seconds=2.0, size=(256, 144))
    noisy = np.clip(still + rng.normal(0, 2.0, still.shape), 0, 255).astype(np.uint8)
    assert classify(clip_motion(noisy), DEFAULT_THRESHOLDS) == "static"
    for move in ("dolly_in", "dolly_out", "dolly_left", "pan_right", "jib_up", "tilt_down"):
        f = ken_burns_frames(texture, move, fps=24, seconds=2.0, size=(256, 144))
        assert classify(clip_motion(f), DEFAULT_THRESHOLDS) == GRADED_CLASS[move], move


def test_temporal_consistency_is_higher_for_static_than_noise(texture):
    static = ken_burns_frames(texture, "static", fps=12, seconds=1.0, size=(160, 96))
    noise = np.random.default_rng(0).integers(0, 256, static.shape, dtype=np.uint8)
    s, n = temporal_consistency(static), temporal_consistency(noise)
    assert s > 0.99 and n < 0.2 and s > n


def test_clip_consistency_math_with_a_fake_embedder():
    same = np.zeros((5, 4, 4, 3), np.uint8)
    assert clip_temporal_consistency(same, embed=lambda f: np.ones((len(f), 8))) == pytest.approx(1.0)
    alternating = lambda f: np.array([[1.0, 0.0] if i % 2 == 0 else [0.0, 1.0] for i in range(len(f))])
    assert clip_temporal_consistency(same, embed=alternating) == pytest.approx(0.0)


needs_model_weights = pytest.mark.skipif(
    os.environ.get("ALMIGHTY_MODEL_TESTS") != "1",
    reason="downloads model weights; set ALMIGHTY_MODEL_TESTS=1 on Colab to run")


@needs_model_weights
def test_clip_consistency_with_real_clip(texture):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    f = ken_burns_frames(texture, "static", fps=12, seconds=0.5, size=(160, 96))
    assert clip_temporal_consistency(f) > 0.99


# --- flow interpolation -------------------------------------------------------------------------

def test_flow_interp_midpoint_is_half_the_shift():
    big = textured_image(np.random.default_rng(5), 160, 200, "noise")
    w = 160
    a = np.ascontiguousarray(big[:, 8:8 + w])
    b = np.ascontiguousarray(big[:, 0:w])  # b(x) = a(x - 8): content shifted right by 8 px
    mid = interpolate(a, b, [0.5])[0]

    def shift(x, y):
        gx = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)[16:-16, 16:-16].astype(np.float64)
        gy = cv2.cvtColor(y, cv2.COLOR_RGB2GRAY)[16:-16, 16:-16].astype(np.float64)
        return cv2.phaseCorrelate(gx, gy)[0]

    ab, am = shift(a, b), shift(a, mid)
    assert abs(abs(ab[0]) - 8) < 0.5 and abs(ab[1]) < 0.5
    assert abs(am[0] - ab[0] / 2) < 0.5 and abs(am[1]) < 0.5


def test_flow_interp_handles_a_large_keyframe_gap():
    # Regression: plain Farneback returned ~0 flow for a 125 px gap, turning the clip into a
    # cross-fade. With global alignment first, the midpoint of a 60 px shift sits at ~30 px.
    big = textured_image(np.random.default_rng(11), 240, 480, "noise")
    w = 400
    a = np.ascontiguousarray(big[:, 60:60 + w])
    b = np.ascontiguousarray(big[:, 0:w])
    mid = interpolate(a, b, [0.5])[0]
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)[16:-16, 80:-80].astype(np.float64)
    gm = cv2.cvtColor(mid, cv2.COLOR_RGB2GRAY)[16:-16, 80:-80].astype(np.float64)
    (dx, dy), _ = cv2.phaseCorrelate(ga, gm)
    assert abs(abs(dx) - 30) < 1.0 and abs(dy) < 1.0


def test_flow_interp_keyframe_clip_shape_and_endpoints(texture):
    f = keyframe_clip(texture, "dolly_right", fps=12, seconds=1.0, size=(160, 96))
    kb = ken_burns_frames(texture, "dolly_right", fps=12, seconds=1.0, size=(160, 96))
    assert f.shape == kb.shape
    assert np.array_equal(f[0], kb[0]) and np.array_equal(f[-1], kb[-1])


# --- bake-off runner and evaluation ---------------------------------------------------------------

class FakeGenerator:
    """Stands in for a diffusers pipeline: Ken Burns geometry, counts its calls."""

    def __init__(self):
        self.calls = 0
        self.fps = 12

    def camera_control(self, move):
        return {"mode": "fake", "lora_repo": None, "lora_weight": None}

    def generate(self, image, prompt, move, seed):
        self.calls += 1
        return ken_burns_frames(image, move, fps=12, seconds=1.0, size=(128, 72))


def _write_fixture(tmp_path, moves):
    shots = [{"shot_id": f"s{i}", "camera_move": m, "description": f"Shot {i}."}
             for i, m in enumerate(moves)]
    (tmp_path / "shots.json").write_text(json.dumps({"shots": shots}))
    rng = np.random.default_rng(0)
    for style in bakeoff.STYLES:
        (tmp_path / "stills" / style).mkdir(parents=True)
        for s in shots:
            Image.fromarray(textured_image(rng, 180, 320, "noise")).save(
                tmp_path / "stills" / style / f"{s['shot_id']}.png")
    return tmp_path / "shots.json", tmp_path / "stills"


def test_bakeoff_is_resumable_with_a_fake_pipeline(tmp_path):
    shots_path, stills = _write_fixture(tmp_path, ["dolly_in", "pan_left", "static"])
    shots = bakeoff.load_shots(shots_path)
    loads, gens = [], []

    def loader(model_key, moves):
        loads.append(set(moves))
        gens.append(FakeGenerator())
        return gens[-1]

    out = tmp_path / "clips"
    run = lambda: bakeoff.run_bakeoff("ltx2-19b", shots, stills, out, load_generator=loader,  # noqa: E731
                                      log=lambda *_: None)
    first = run()
    assert first == {"generated": 6, "skipped": 0, "missing_still": 0}
    assert len(loads) == 1 and loads[0] == {"dolly_in", "pan_left", "static"}

    second = run()
    assert second == {"generated": 0, "skipped": 6, "missing_still": 0}
    assert len(loads) == 1, "the model must not be loaded when nothing is left to do"

    mp4, meta = bakeoff.clip_paths(out, "ltx2-19b", "anime", "s1")
    mp4.unlink()
    third = run()
    assert third == {"generated": 1, "skipped": 5, "missing_still": 0}
    assert gens[-1].calls == 1

    rec = json.loads(meta.read_text())
    assert rec["seed"] == bakeoff.clip_seed("s1", 0)
    assert rec["move"] == "pan_left" and rec["graded_class"] == "left"
    assert rec["num_frames"] == 12 and rec["seconds"] >= 0
    assert "pans left" in rec["prompt"] and "Anime" in rec["prompt"]


def test_load_shots_keeps_only_the_named_subset(tmp_path):
    path = tmp_path / "shots.json"
    path.write_text(json.dumps({
        "shots": [{"id": "a", "camera_move": "static", "beat": "x"},
                  {"id": "b", "camera_move": "Dolly In", "beat": "y"},
                  {"id": "c", "camera_move": "tilt up", "beat": "z"}],
        "video_subset": ["a", "c"]}))
    shots = bakeoff.load_shots(path, "video_subset")
    assert [(s.shot_id, s.move, s.text) for s in shots] == [("a", "static", "x"), ("c", "tilt_up", "z")]
    assert len(bakeoff.load_shots(path)) == 3
    with pytest.raises(ValueError):
        bakeoff.load_shots(path, "no_such_list")


def test_select_shots_covers_every_class_first():
    shots = [bakeoff.Shot(f"s{i}", m, "") for i, m in enumerate(
        ["dolly_in"] * 5 + ["pan_left", "static", "tilt_up"])]
    picked = bakeoff.select_shots(shots, 4)
    assert {GRADED_CLASS[s.move] for s in picked} == {"in", "left", "static", "up"}


def test_evaluate_model_scores_ken_burns_clips(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "OUTPUTS", tmp_path / "outputs")
    moves = ["static", "dolly_in", "dolly_out", "dolly_left", "dolly_right", "jib_up", "tilt_down"]
    shots_path, stills = _write_fixture(tmp_path, moves)
    clips = tmp_path / "clips"
    small = bakeoff.KenBurnsGenerator(fps=12, num_frames=25, size=(192, 112))
    bakeoff.run_bakeoff("ken_burns", bakeoff.load_shots(shots_path), stills, clips,
                        load_generator=lambda k, m: small, log=lambda *_: None)
    res = evaluate_bakeoff.evaluate_model("ken_burns", clips, thresholds=DEFAULT_THRESHOLDS)
    overall = res["metrics"]["overall"]
    assert overall["n_clips"] == 14
    assert overall["camera_accuracy"] == 1.0
    assert set(res["metrics"]) == {"live_action", "anime", "overall"}
    saved = json.loads((tmp_path / "outputs" / "animate_bakeoff_ken_burns.json").read_text())
    assert saved["stage"] == "animate" and saved["n"]["clips"] == 14
    assert saved["config"]["thresholds_source"] == "passed in"
    assert len(saved["code_sha256"]) == 64


def test_load_thresholds_reads_the_instrument_check(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "OUTPUTS", tmp_path)
    assert camera_grader.load_thresholds()[0] == DEFAULT_THRESHOLDS
    (tmp_path / "animate_grader_check.json").write_text(
        json.dumps({"config": {"thresholds": {"translate": 0.03, "zoom": 0.04}}}))
    t, source = camera_grader.load_thresholds()
    assert (t.translate, t.zoom) == (0.03, 0.04) and source.endswith("animate_grader_check.json")


def test_diffusers_generator_builds_call_args():
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from scripts.animate.models import DiffusersVideoGenerator

    gen = DiffusersVideoGenerator(VIDEO_MODELS["ltx2-19b"], pipe=None)
    args = gen.call_args(Image.new("RGB", (1024, 576)), "a prompt", seed=3)
    assert args["image"].size == (832, 480) and args["num_frames"] == 73
    assert args["frame_rate"] == 24.0 and isinstance(args["generator"], torch.Generator)
