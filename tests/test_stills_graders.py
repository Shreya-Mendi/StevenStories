"""Stills graders: shot-size head checks and coarse probabilities, the pose-agreement definition,
the app's framing words, person crops and the stand-ins the smoke run uses.

Expected values are computed by hand before running. The two real shotcheck checkpoints are loaded
only if they exist locally (no download); otherwise that test skips.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.stills import graders as G

ROOT = Path(__file__).resolve().parents[1]


# --- shot size -------------------------------------------------------------------------------

def _ckpt(rows: int, bias: int | None = None, classes=("ECS", "CS", "MS", "FS", "LS")):
    torch = pytest.importorskip("torch")
    return {"state_dict": {"fc.weight": torch.zeros(rows, 2048), "fc.bias": torch.zeros(bias or rows)},
            "classes": list(classes)}


def test_checkpoint_head_must_match_its_classes():
    assert G.checkpoint_head(_ckpt(5)) == 5
    with pytest.raises(ValueError):
        G.checkpoint_head(_ckpt(2))                       # the UAV bug: 2-class head, 5 classes listed
    with pytest.raises(ValueError):
        G.checkpoint_head(_ckpt(5, bias=6))
    with pytest.raises(ValueError):
        G.checkpoint_head(_ckpt(3, classes=("close", "medium", "wide")))


def test_coarse_probabilities_are_sums_not_a_relabel():
    p5 = np.array([[0.30, 0.25, 0.35, 0.05, 0.05]])     # top 5-class label MS, but close holds 0.55
    assert G.coarse_probs(p5).tolist()[0] == pytest.approx([0.55, 0.35, 0.10])
    (anime,) = G.grade_from_probs(p5, "anime")
    assert anime["pred5"] == "MS" and anime["pred"] == "close" and anime["runner_up"] == "medium"
    assert anime["confidence"] == pytest.approx(0.55)
    (live,) = G.grade_from_probs(p5, "live_action")
    assert live["pred"] == "MS" and live["confidence"] == pytest.approx(0.35)
    assert G.shot_size_match("CS", anime, "anime") and not G.shot_size_match("CS", live, "live_action")


def test_framing_words_say_direction_and_uncertainty_in_plain_words():
    sure_wide = {"pred": "FS", "runner_up": "LS", "confidence": 0.8}
    assert G.framing_check("MS", sure_wide, "live_action") == {
        "verdict": "wider", "text": "looks wider than planned: reads as a full shot, the plan says medium shot",
        "planned": "MS", "seen": "FS"}
    assert G.framing_check("FS", sure_wide, "live_action")["text"] == "matches the planned full shot"
    tight = G.framing_check("LS", sure_wide, "live_action")
    assert tight["verdict"] == "tighter" and tight["text"].startswith("looks tighter than planned")
    unsure = G.framing_check("CS", {"pred": "medium", "runner_up": "close", "confidence": 0.45}, "anime")
    assert unsure["verdict"] == "unsure"
    assert unsure["text"] == "hard to call: it sits between a close shot and a medium shot; the plan says close shot"
    for g in (sure_wide, {"pred": "LS", "runner_up": "FS", "confidence": 0.3}):
        assert not any(ch.isdigit() for ch in G.framing_check("MS", g, "live_action")["text"])   # no raw scores


@pytest.mark.parametrize("mode", ["live_action", "anime"])
def test_real_shot_size_checkpoints_load_with_matching_heads(mode, tmp_path):
    if not (ROOT / G.SHOT_SIZE_CHECKPOINTS[mode]).exists():
        pytest.skip(f"{G.SHOT_SIZE_CHECKPOINTS[mode]} not on this machine")
    grader = G.ShotSizeGrader(mode, device="cpu")
    assert grader.n_classes == 5 and grader.net.fc.out_features == 5 and len(grader.sha256) == 64
    path = tmp_path / "still.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (96, 168, 3), dtype=np.uint8)).save(path)
    (g,) = grader([path])
    assert g["pred"] in G.GRADED_CLASSES[mode] and 0 < g["confidence"] <= 1 and sum(g["probs5"]) == pytest.approx(1, abs=1e-3)


# --- pose agreement --------------------------------------------------------------------------

def rec(xy, score=0.9, box=(0.4, 0.1, 0.6, 0.9)):
    kp = np.zeros((134, 3))
    kp[:18, :2] = xy
    kp[:18, 2] = score
    return {"box": list(box), "keypoints": kp.tolist()}


BODY = np.c_[np.full(18, 0.5), np.linspace(0.15, 0.85, 18)]


def test_pck_is_one_for_the_same_pose_and_drops_past_the_tolerance():
    out = G.pose_agreement([rec(BODY)], [rec(BODY)], 1000, 500)
    assert out["pck"] == 1.0 and out["targets"] == 18 and out["matched"] == 1 and out["extra_people"] == 0
    # box 0.2 x 0.8 -> 200 x 400 px; tolerance 0.2 x 400 = 80 px. Shift 70 px: in. Shift 90 px: out.
    assert G.pose_agreement([rec(BODY)], [rec(BODY + [0.07, 0])], 1000, 500)["pck"] == 1.0
    assert G.pose_agreement([rec(BODY)], [rec(BODY + [0.09, 0])], 1000, 500)["pck"] == 0.0


def test_pck_matches_people_one_to_one_and_counts_unmatched_as_misses():
    left, right = BODY - [0.3, 0], BODY + [0.3, 0]
    ref = [rec(left, box=(0.1, 0.1, 0.3, 0.9)), rec(right, box=(0.7, 0.1, 0.9, 0.9))]
    swapped = G.pose_agreement(ref, [rec(right), rec(left)], 1000, 500)
    assert swapped["pck"] == 1.0 and swapped["matched"] == 2           # order of people does not matter
    one = G.pose_agreement(ref, [rec(left)], 1000, 500)
    assert one["pck"] == 0.5 and one["matched"] == 1                   # the second person was not drawn
    extra = G.pose_agreement(ref[:1], [rec(left), rec(right)], 1000, 500)
    assert extra["pck"] == 1.0 and extra["extra_people"] == 1          # an invented character


def test_pck_counts_only_points_drawn_and_is_none_without_any():
    half = rec(BODY)
    kp = np.array(half["keypoints"])
    kp[9:18, 2] = 0.0                                                  # 9 points were not drawn
    half["keypoints"] = kp.tolist()
    out = G.pose_agreement([half], [rec(BODY)], 1000, 500)
    assert out["targets"] == 9 and out["pck"] == 1.0
    empty = G.pose_agreement([], [rec(BODY)], 1000, 500)
    assert empty["pck"] is None and empty["targets"] == 0
    assert G.pose_agreement([rec(BODY)], [], 1000, 500)["pck"] == 0.0


def test_person_crop_takes_the_largest_box_padded():
    rgb = np.zeros((100, 200, 3), np.uint8)
    small = {"box": [0.0, 0.0, 0.1, 0.1]}
    big = {"box": [0.25, 0.2, 0.75, 0.8]}
    crop = G.person_crop(rgb, [small, big])
    assert crop.shape == (72, 120, 3)                                  # 0.6 x 1.2 tall, 0.5 x 1.2 wide
    assert G.person_crop(rgb, []) is None


# --- stand-ins ---------------------------------------------------------------------------------

def test_stand_ins_are_deterministic_and_steerable(tmp_path):
    dark, light = tmp_path / "dark.png", tmp_path / "light.png"
    Image.new("RGB", (32, 18), (10, 10, 10)).save(dark)
    Image.new("RGB", (32, 18), (250, 250, 250)).save(light)
    g = G.StandInShotSize("live_action")([dark, light])
    assert [x["pred"] for x in g] == ["ECS", "LS"]
    e = G.StandInEmbedder()
    assert np.allclose(e.images([dark]), e.images([dark])) and e.texts(["a"]).shape == (1, 64)
    assert np.allclose(np.linalg.norm(e.texts(["a", "b"]), axis=1), 1.0)
    bundle = G.Graders(stand_in=True)
    assert bundle.people(np.zeros((4, 4, 3))) == [] and bundle.shot_size("anime").mode == "anime"
    assert bundle.describe()["clip"] is None                           # nothing loaded until asked
