"""Control images from a reference frame: aspect mapping, pose cleaning, depth placement, 'both'.

Hand-computed expectations are written first; nothing here downloads anything.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts.stills import structure
from scripts.stills.shot_list import load_story

ROOT = Path(__file__).resolve().parents[1]
W, H = 1344, 768                                       # 1.75:1


def person(xs, ys, score=0.9, main=True, box=None):
    """A person with 18 body points at (xs[i], ys[i]); the other 116 points are unseen."""
    kp = np.zeros((134, 3))
    kp[:18, 0], kp[:18, 1], kp[:18, 2] = xs, ys, score
    box = box or [float(np.min(xs)), float(np.min(ys)), float(np.max(xs)), float(np.max(ys))]
    return {"box": box, "main": main, "keypoints": kp.tolist()}


# --- where the reference lands in the output frame -------------------------------------------

def test_wider_reference_is_cropped_at_the_sides_around_the_people():
    w = structure.frame_window(2000, 800, W, H)           # 2.5:1, keeps the full height
    assert w.mode == "crop" and w.span == pytest.approx(1.75 / 2.5) and w.x0 == pytest.approx((1 - 0.7) / 2)
    left = structure.frame_window(2000, 800, W, H, center_x=0.1)
    assert left.x0 == 0.0                                # clamped: the window never leaves the picture
    assert structure.frame_window(2000, 800, W, H, center_x=0.8).x0 == pytest.approx(0.3)   # clamped right
    right = structure.frame_window(2000, 800, W, H, center_x=0.6)
    assert right.x0 == pytest.approx(0.6 - 0.35)
    # a point at the window's left edge maps to 0, its right edge to 1
    mapped = right.to_output(np.array([[right.x0, 0.5], [right.x0 + right.span, 0.2]]))
    assert mapped.ravel().tolist() == pytest.approx([0.0, 0.5, 1.0, 0.2])


def test_narrower_reference_is_padded_never_stretched_or_cut():
    w = structure.frame_window(1342, 1000, W, H)          # 1.342:1, the narrowest in the index
    assert w.mode == "pad" and w.span == pytest.approx(1.342 / 1.75) and w.x0 == pytest.approx((1 - w.span) / 2)
    assert w.to_output(np.array([[0.0, 0.3], [1.0, 0.3]]))[:, 0] == pytest.approx([w.x0, w.x0 + w.span])
    assert structure.frame_window(1344, 768, W, H).mode == "none"


def test_main_center_uses_main_people_only():
    ppl = [person([0.1] * 18, [0.5] * 18, box=[0.0, 0.1, 0.2, 0.9]),
           person([0.9] * 18, [0.5] * 18, box=[0.8, 0.1, 1.0, 0.9]),
           person([0.5] * 18, [0.5] * 18, main=False, box=[0.45, 0.4, 0.55, 0.6])]
    assert structure.main_center_x(ppl) == pytest.approx(0.5)
    assert structure.main_center_x([ppl[2]]) is None


# --- pose cleaning ----------------------------------------------------------------------------

def test_clean_drops_out_of_frame_points_extras_and_close_up_lower_body():
    xs = np.full(18, 0.5)
    ys = np.linspace(0.1, 0.9, 18)
    ys[10] = 0.995                                      # right ankle inside the 2% bottom margin
    xs[4] = 1.05                                        # right wrist beyond the frame
    ppl = [person(xs, ys), person(xs, ys, main=False)]
    none = structure.Window("none", 0.0, 1.0)
    kept, stats = structure.clean_people(ppl, "FS", none)
    assert stats["main_people"] == 1 and stats["people_drawn"] == 1 and stats["dropped_out_of_frame"] == 2
    kp = np.array(kept[0]["keypoints"])
    assert kp[4, 2] == 0 and kp[10, 2] == 0 and kp[0, 2] == pytest.approx(0.9)
    # a close-up cannot show hips, knees or ankles: DWPose inventions are dropped
    kept, stats = structure.clean_people(ppl, "CS", none)
    kp = np.array(kept[0]["keypoints"])
    assert all(kp[i, 2] == 0 for i in (8, 9, 11, 12, 13)) and kp[1, 2] > 0
    assert stats["dropped_close_up_lower_body"] == 5    # 8, 9, 11, 12, 13 (10 already out of frame)


def test_a_sliver_at_the_frame_edge_is_not_drawn():
    xs = np.full(18, 0.99)
    xs[[3, 4]] = 0.9                                    # only an elbow and a wrist inside the frame
    kept, stats = structure.clean_people([person(xs, np.linspace(0.2, 0.8, 18))], "MS",
                                         structure.Window("none", 0.0, 1.0))
    assert kept == [] and stats["dropped_people"] == 1


def test_pose_image_draws_on_black_at_output_size():
    kept, _ = structure.clean_people([person(np.linspace(0.4, 0.6, 18), np.linspace(0.2, 0.8, 18))], "FS",
                                     structure.Window("none", 0.0, 1.0))
    img = structure.pose_image(kept)
    assert img.shape == (H, W, 3) and img.dtype == np.uint8
    assert img.max() > 0 and img[:, :W // 4].max() == 0  # nothing drawn far from the person
    assert structure.pose_image([]).max() == 0


# --- depth and 'both' -------------------------------------------------------------------------

def test_depth_is_cropped_or_edge_padded_to_the_output_frame():
    ramp = np.tile(np.linspace(0, 255, 768).astype(np.uint8), (320, 1))     # 2.4:1, bright to the right
    crop = structure.frame_window(768 * 10, 3200, W, H)                     # same 2.4:1 aspect
    out = structure.depth_to_output(ramp, crop)
    assert out.shape == (H, W) and 100 < out[:, W // 2].mean() < 155        # centered window
    narrow = np.full((500, 600), 77, np.uint8)
    narrow[:, -1] = 200
    pad = structure.frame_window(600, 500, W, H)
    out = structure.depth_to_output(narrow, pad)
    assert out.shape == (H, W) and out[:, 0].mean() == 77 and out[:, -1].mean() == 200   # edges repeated


def test_both_is_native_for_xinsir_and_a_composite_for_fun_controlnets():
    pose = np.zeros((4, 6, 3), np.uint8)
    pose[1, 2] = (255, 0, 0)
    depth = np.full((4, 6), 50, np.uint8)
    native = structure.control_images("both", pose, depth, "native")
    assert [n for n, _ in native] == ["pose", "depth"]
    (name, img), = structure.control_images("both", pose, depth, "composite")
    a = np.asarray(img)
    assert name == "both" and tuple(a[1, 2]) == (255, 0, 0) and tuple(a[0, 0]) == (50, 50, 50)
    assert [n for n, _ in structure.control_images("depth", pose, depth, "composite")] == ["depth"]
    with pytest.raises(ValueError):
        structure.control_images("canny", pose, depth, "native")


# --- a whole build from a synthetic index ----------------------------------------------------

def test_build_writes_maps_and_records_for_every_shot(tmp_path):
    story = load_story(structure.EVAL_STORY)
    story = {**story, "shots": [s for s in story["shots"] if s["id"] in ("S01_01", "S04_04")]}
    ref = tmp_path / "reference"
    (ref / "depth").mkdir(parents=True)
    pd.DataFrame([{"ref_id": "a", "width": 2000, "height": 800}, {"ref_id": "b", "width": 1344, "height": 768}]) \
        .to_parquet(ref / "index.parquet")
    with open(ref / "poses.jsonl", "w") as f:
        f.write(json.dumps({"ref_id": "a", "people": []}) + "\n")
        f.write(json.dumps({"ref_id": "b", "people": [person(np.linspace(0.4, 0.6, 18), np.linspace(0.1, 0.9, 18))]}) + "\n")
    for r in "ab":
        Image.fromarray(np.full((320, 768), 99, np.uint8)).save(ref / "depth" / f"{r}.png")
    recs = structure.build("eval", story, {"S01_01": "a", "S04_04": "b"}, reference_dir=ref, out_dir=tmp_path / "out")
    assert recs["S01_01"]["pose_empty"] and recs["S01_01"]["window"]["mode"] == "crop"
    assert recs["S04_04"]["people_drawn"] == 1 and recs["S04_04"]["dropped_close_up_lower_body"] > 0   # a CS
    pose, depth = structure.load_maps("eval", "S04_04", tmp_path / "out")
    assert pose.shape == (H, W, 3) and depth.shape == (H, W)
    assert structure.load_records("eval", tmp_path / "out") == json.loads(json.dumps(recs))
    assert structure.summarize(recs)["pose_empty"] == 1


def test_references_for_reads_retrieval_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(structure, "OUTPUTS", tmp_path)
    monkeypatch.setattr(structure, "STORIES", tmp_path / "stories")
    (tmp_path / "reference_eval_queries.json").write_text(json.dumps(
        {"shots": [{"shot_id": "S01_01", "refs": [{"ref_id": "x"}, {"ref_id": "y"}]}]}))
    assert structure.references_for("eval") == {"S01_01": "x"}
    (tmp_path / "stories" / "tale").mkdir(parents=True)
    (tmp_path / "stories" / "tale" / "references.json").write_text(json.dumps({"S01_01": {"ref_id": "z", "top5": []}}))
    assert structure.references_for("tale") == {"S01_01": "z"}
    with pytest.raises(FileNotFoundError):
        structure.references_for("nothing")


def test_bundled_control_images_are_structure_only():
    """On the Mac after `--slug eval`, and on Colab from the code zip; skipped before they are built."""
    path = structure.STRUCTURE_DIR / "eval" / "structure.json"
    if not path.exists():
        pytest.skip("control images not built yet")
    recs = structure.load_records("eval")
    assert len(recs) == len(load_story(structure.EVAL_STORY)["shots"])
    files = {p.name for p in path.parent.iterdir()}
    for sid in recs:
        assert {f"{sid}_pose.png", f"{sid}_depth.png"} <= files
    assert files - {"structure.json"} == {f"{sid}_{k}.png" for sid in recs for k in ("pose", "depth")}
    depth = np.asarray(Image.open(path.parent / f"{next(iter(recs))}_depth.png"))
    assert depth.ndim == 2                              # one gray channel: a depth map, not a frame
