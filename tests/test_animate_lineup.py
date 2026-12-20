"""The 2026-12-10 video lineup, clip lengths, the model file list and the reduced bake-off shots.

CPU only, no network, no weights: the Hugging Face API is replaced by a fake file list.
"""

import numpy as np
import pytest
from PIL import Image

from scripts.animate import bakeoff, model_files
from scripts.animate.camera_moves import GRADED_CLASS, GRADED_CLASSES, MOVES
from scripts.animate.clip_length import clip_seconds, frames_for, plan_for, snap_frames
from scripts.animate.models import (
    LINEUP, MEMORY_PLANS, VIDEO_MODELS, DiffusersVideoGenerator, accepts_num_frames,
    camera_control_for, vace_first_frame_inputs,
)
from src.almighty.runlog import ROOT

EVAL = ROOT / "data/examples/eval_shots.json"


# --- lineup ---------------------------------------------------------------------------------------

def test_lineup_is_the_december_three():
    assert LINEUP == ("ltx25-22b-distilled", "wan21-vace-14b", "hunyuan15-i2v-480p-distilled")
    assert VIDEO_MODELS["ltx25-22b-distilled"].repo_id == "Lightricks/LTX-2.5-Diffusers"
    assert VIDEO_MODELS["wan21-vace-14b"].pipeline_class == "WanVACEPipeline"
    assert VIDEO_MODELS["hunyuan15-i2v-480p-distilled"].pipeline_class == "HunyuanVideo15ImageToVideoPipeline"
    for key in LINEUP:
        spec = VIDEO_MODELS[key]
        assert spec.lineup == "2026-12-10" and spec.folders and spec.unverified and spec.fit_40gb
        assert set(spec.memory_plans) <= set(MEMORY_PLANS)
    for key in ("ltx2-19b", "wan22-ti2v-5b"):
        assert key not in LINEUP and "retired" in VIDEO_MODELS[key].lineup


def test_lineup_takes_the_move_by_prompt_only():
    for key in LINEUP:
        assert all(camera_control_for(VIDEO_MODELS[key], m)["mode"] == "prompt" for m in MOVES)


def test_default_frames_are_the_minimum_clip_under_each_frame_rule():
    for key in LINEUP:
        spec = VIDEO_MODELS[key]
        assert spec.num_frames == plan_for(spec, None)["num_frames"]
        assert (spec.num_frames - 1) % spec.frame_multiple == 0
        assert spec.num_frames / spec.fps >= 3.0
    ltx = VIDEO_MODELS["ltx25-22b-distilled"]
    assert ltx.frame_multiple == 8 and ltx.width % 32 == 0 and ltx.height % 32 == 0
    assert VIDEO_MODELS["wan21-vace-14b"].fps == 16


# --- clip length ----------------------------------------------------------------------------------

def test_clip_length_rounds_up_to_the_frame_rule_and_caps():
    assert clip_seconds(None) == 3.0 and clip_seconds(2.0) == 3.0 and clip_seconds(5.5) == 5.5
    assert snap_frames(72, 8) == 73 and snap_frames(73, 8) == 73 and snap_frames(74, 8) == 81
    assert frames_for(3.0, 24, 8) == {"num_frames": 73, "seconds": 3.042, "capped": False}
    assert frames_for(3.0, 16, 4)["num_frames"] == 49
    assert frames_for(5.0, 24, 4)["num_frames"] == 121
    long = frames_for(12.0, 16, 4, max_frames=81)
    assert long == {"num_frames": 81, "seconds": 5.062, "capped": True}


def test_story_durations_give_longer_clips():
    wan = VIDEO_MODELS["wan21-vace-14b"]
    assert plan_for(wan, 4.0)["num_frames"] == 65  # 64 frames at 16 fps -> 4 * 16 + 1
    assert plan_for(wan, 4.0)["seconds"] >= 4.0


# --- model files ----------------------------------------------------------------------------------

FILES = {
    "model_index.json": 1,
    "transformer/config.json": 1,
    "transformer/diffusion_pytorch_model.safetensors.index.json": 1,
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors": 10,
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors": 10,
    "transformer/diffusion_pytorch_model-00001-of-00004.safetensors": 6,
    "transformer/diffusion_pytorch_model-00002-of-00004.safetensors": 6,
    "transformer/diffusion_pytorch_model-00003-of-00004.safetensors": 6,
    "transformer/diffusion_pytorch_model-00004-of-00004.safetensors": 6,
    "vae/config.json": 1,
    "vae/diffusion_pytorch_model.safetensors": 3,
    "prompt_enhancer/model.safetensors": 100,
}


def test_needed_files_follow_the_shard_index():
    index = {"weight_map": {"a": "diffusion_pytorch_model-00001-of-00002.safetensors",
                            "b": "diffusion_pytorch_model-00002-of-00002.safetensors"}}
    need = model_files.needed_files("x/y", ["transformer", "vae"], files=FILES,
                                    read_json=lambda r, p: index)
    assert need["unresolved"] == {}
    assert "transformer/diffusion_pytorch_model-00001-of-00004.safetensors" not in need["files"]
    assert "prompt_enhancer/model.safetensors" not in need["files"]
    assert need["bytes"] == 1 + 1 + 10 + 10 + 1 + 3


def test_unreadable_index_lists_every_shard_set_and_counts_the_largest():
    need = model_files.needed_files("x/y", ["transformer"], files=FILES, read_json=lambda r, p: None)
    sets = need["unresolved"]["transformer"]
    assert {k: v["bytes"] for k, v in sets.items()} == {
        "diffusion_pytorch_model-of-00002": 20, "diffusion_pytorch_model-of-00004": 24}
    assert need["bytes"] == 1 + 1 + 24


def test_needed_files_fail_loudly():
    with pytest.raises(FileNotFoundError):
        model_files.needed_files("x/y", ["text_encoder"], files=FILES, read_json=lambda r, p: None)
    bad = {"weight_map": {"a": "missing.safetensors"}}
    with pytest.raises(FileNotFoundError):
        model_files.needed_files("x/y", ["transformer"], files=FILES, read_json=lambda r, p: bad)


def test_folder_sizes_group_by_top_folder():
    assert model_files.folder_sizes({"a/b": 2e9, "a/c": 1e9, "d": 5e8}) == {"(root)": 0.5, "a": 3.0}


# --- the reduced bake-off shots -------------------------------------------------------------------

def test_reduced_bakeoff_shots_are_fixed_and_balanced():
    shots = bakeoff.load_shots(EVAL, "video_subset")
    picked = bakeoff.pick_reduced_shots(shots, 10)
    assert [s.shot_id for s in picked] == ["S01_04", "S02_01", "S02_02", "S02_03", "S03_04", "S04_02",
                                           "S04_04", "S07_01", "S07_02", "S07_03"]
    scales = [s.scale for s in picked]
    assert sorted(set(scales)) == ["CS", "ECS", "FS", "LS", "MS"]
    assert all(scales.count(c) == 2 for c in set(scales))
    assert {GRADED_CLASS[s.move] for s in picked} == set(GRADED_CLASSES)
    assert sum(bool(s.characters) for s in picked) == 8
    assert bakeoff.probe_shot(picked).shot_id == "S02_01"
    assert bakeoff.pick_reduced_shots(shots, 10) == picked  # deterministic


def test_reduced_pick_returns_everything_when_n_is_large():
    shots = bakeoff.load_shots(EVAL, "video_subset")
    assert bakeoff.pick_reduced_shots(shots, 50) == shots


# --- call building (torch on CPU; no diffusers, no weights) ---------------------------------------

def test_vace_first_frame_inputs_keep_only_the_keyframe():
    still = Image.new("RGB", (832, 480), (200, 10, 10))
    frames, mask = vace_first_frame_inputs(still, (832, 480), 49)
    assert len(frames) == len(mask) == 49
    assert np.asarray(frames[0])[0, 0].tolist() == [200, 10, 10]
    assert np.asarray(frames[5])[0, 0].tolist() == [128, 128, 128]
    assert np.asarray(mask[0]).max() == 0 and np.asarray(mask[1]).min() == 255


def test_call_args_for_wan_vace_and_hunyuan():
    torch = pytest.importorskip("torch")
    still = Image.new("RGB", (1024, 576))
    wan = DiffusersVideoGenerator(VIDEO_MODELS["wan21-vace-14b"], pipe=None)
    a = wan.call_args(still, "a prompt", seed=3, num_frames=65)
    assert "image" not in a and len(a["video"]) == len(a["mask"]) == 65
    assert (a["width"], a["height"], a["num_frames"]) == (832, 480, 65)
    assert a["num_inference_steps"] == 30 and a["guidance_scale"] == 5.0
    assert isinstance(a["generator"], torch.Generator)
    hy = DiffusersVideoGenerator(VIDEO_MODELS["hunyuan15-i2v-480p-distilled"], pipe=None)
    b = hy.call_args(still, "a prompt", seed=3)
    assert b["image"].size == (832, 480) and "width" not in b and "guidance_scale" not in b
    assert b["num_frames"] == 73 and b["num_inference_steps"] == 12


def test_call_args_for_ltx25_use_the_distilled_schedule():
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    ltx = DiffusersVideoGenerator(VIDEO_MODELS["ltx25-22b-distilled"], pipe=None)
    a = ltx.call_args(Image.new("RGB", (1024, 576)), "a prompt", seed=3, num_frames=121)
    assert len(a["sigmas"]) == 8 and "num_inference_steps" not in a
    assert a["guidance_scale"] == 1.0 and a["frame_rate"] == 24.0 and a["image"].size == (960, 544)


def test_accepts_num_frames_tells_old_and_new_generators_apart():
    class Old:
        def generate(self, image, prompt, move, seed):
            pass

    assert accepts_num_frames(bakeoff.KenBurnsGenerator()) and not accepts_num_frames(Old())
