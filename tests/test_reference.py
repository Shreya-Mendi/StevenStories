"""Reference frame index and retrieval on synthetic arrays: no model weights, no images on disk."""

import numpy as np
import pandas as pd
import pytest

from scripts.reference import contact_sheet as C
from scripts.reference import find_reference as R
from scripts.reference import frames as F
from scripts.reference import people as P


# --- frames -----------------------------------------------------------------------------------

def frames_table():
    rows = [("train", "tt1", 1, f, "CS") for f in range(6)] + [("train", "tt1", 2, f, "LS") for f in (0, 1, 2)]
    rows += [("val", "tt2", 7, 0, "MS")]
    return pd.DataFrame([{"split": s, "film": fm, "shot": sh, "frame": f, "path": f"{fm}_{sh}_{f}.jpg",
                          "label5": l, "label3": "close"} for s, fm, sh, f, l in rows])


def test_index_takes_the_middle_frame_and_refuses_test_frames():
    idx = F.index_shots(frames_table())
    assert idx.set_index("ref_id").frame.to_dict() == {"tt1_0001": 3, "tt1_0002": 1, "tt2_0007": 0}
    bad = frames_table().assign(split="test")
    with pytest.raises(ValueError):
        F.index_shots(bad)


def test_bars_are_symmetric_and_ignore_dark_content_on_one_side():
    g = np.full((270, 480), 100, np.uint8)
    g[:33], g[-33:] = 0, 0                     # a 2.39:1 letterbox
    assert F.symmetric_bars(g) == pytest.approx((33 / 270, 0.0))
    g[33:60] = 5                               # a dark sky under the top bar only
    assert F.symmetric_bars(g)[0] == pytest.approx(33 / 270)
    assert F.symmetric_bars(np.zeros((270, 480), np.uint8)) == (1.0, 1.0)


def test_crop_is_capped_at_the_film_median():
    frames = frames_table()
    measured = {p: (0.12, 0.0) for p in frames.path}
    measured["tt1_1_3.jpg"] = (0.40, 0.0)     # a night frame that looks like a huge bar
    measured["tt1_2_1.jpg"] = (0.05, 0.0)     # a frame with smaller bars keeps its own
    idx = F.crop_fractions(F.index_shots(frames), frames, bars=measured.__getitem__).set_index("ref_id")
    assert idx.crop_tb.to_dict() == pytest.approx({"tt1_0001": 0.12, "tt1_0002": 0.05, "tt2_0007": 0.12})
    assert F.crop_box(1920, 1080, 0.12, 0.0) == (0, 130, 1920, 950)


# --- people -----------------------------------------------------------------------------------

def yolox_outputs():
    out = np.zeros((1, 8400, 85), np.float32)
    cell = 20 * 80 + 10                        # stride 8 grid, x 10, y 20
    out[0, cell, :4] = [0.5, 0.5, np.log(100 / 8), np.log(200 / 8)]
    out[0, cell, 4], out[0, cell, 5] = 0.9, 0.9
    out[0, cell + 1, :4] = [0.0, 0.5, np.log(100 / 8), np.log(200 / 8)]   # near-duplicate, lower score
    out[0, cell + 1, 4], out[0, cell + 1, 5] = 0.9, 0.8
    dog = 30 * 80 + 40
    out[0, dog, :4] = [0.5, 0.5, np.log(64 / 8), np.log(64 / 8)]
    out[0, dog, 4], out[0, dog, 5 + 16] = 0.9, 0.9                       # COCO class 16 is dog
    return out


def test_detector_decodes_the_grid_keeps_people_and_suppresses_duplicates():
    boxes, scores = P.det_postprocess(yolox_outputs(), ratio=0.5)
    assert len(boxes) == 1 and scores[0] == pytest.approx(0.81)
    assert boxes[0] == pytest.approx(np.array([34, 64, 134, 264]) / 0.5)


def test_detector_input_is_padded_bgr_chw():
    rgb = np.zeros((360, 640, 3), np.uint8)
    rgb[..., 0] = 200                          # pure red
    x, r = P.det_preprocess(rgb)
    assert x.shape == (1, 3, 640, 640) and r == 1.0
    assert x[0, 2, 0, 0] == 200 and x[0, 0, 0, 0] == 0   # red lands in the last channel (BGR)
    assert x[0, 0, 500, 0] == 114                       # padding below the image


def test_simcc_decode_takes_argmax_over_two_and_the_weaker_peak():
    sx, sy = np.zeros((1, 2, 576)), np.zeros((1, 2, 768))
    sx[0, 0, 100], sy[0, 0, 50] = 0.9, 0.6
    kp, sc = P.simcc_decode(sx, sy)
    assert kp[0, 0] == pytest.approx([50, 25]) and sc[0, 0] == pytest.approx(0.6)
    assert (kp[0, 1] == -0.5).all() and sc[0, 1] == 0      # no peak: marked missing


def test_pose_crop_centers_the_box_at_the_model_input():
    center, scale, warp = P.pose_affine(np.array([100, 50, 200, 450], np.float32))
    mapped = warp @ np.array([center[0], center[1], 1.0])
    assert mapped == pytest.approx([144, 192])
    assert scale[1] == pytest.approx(400 * 1.25) and scale[0] / scale[1] == pytest.approx(288 / 384)


def test_openpose_order_inserts_the_neck_between_the_shoulders():
    kp = np.zeros((1, 133, 2))
    kp[0, 5], kp[0, 6], kp[0, 0] = [10, 20], [30, 20], [20, 5]       # left and right shoulder, nose
    sc = np.full((1, 133), 0.9)
    out, s = P.to_openpose(kp, sc)
    assert out.shape == (1, 134, 2)
    assert out[0, 1] == pytest.approx([20, 20]) and out[0, 0] == pytest.approx([20, 5])
    assert out[0, 2] == pytest.approx([30, 20])          # OpenPose 2 is the right shoulder (COCO 6)


def person(h, top=0.0):
    return P.Person(np.array([0, top, 10, top + h]), 0.9, np.zeros((134, 2)), np.zeros(134))


def test_main_people_drop_background_figures():
    assert P.main_people([person(98), person(36), person(31), person(29)]) == [True, False, False, False]
    assert P.main_people([person(98), person(96)]) == [True, True]
    assert P.main_people([]) == []


def test_pose_image_draws_limbs_on_black():
    p = P.Person(np.array([0, 0, 100, 100]), 0.9, np.zeros((134, 2)), np.zeros(134))
    p.keypoints[1], p.keypoints[2] = [50, 30], [30, 30]   # neck, right shoulder
    p.scores[[1, 2]] = 0.9
    img = P.draw_pose([p], 100, 120)
    assert img.shape == (100, 120, 3) and img.sum() > 0 and img[90:, :].sum() == 0


# --- retrieval --------------------------------------------------------------------------------

CAST = {"JUNO": {"name": "Juno Park", "title": "", "tag_noun": "the girl in the red raincoat"},
        "MARA": {"name": "Mara Okafor", "title": "Inspector", "tag_noun": "the inspector in the yellow coat"}}


def test_names_become_tag_nouns_once():
    q = R.query_text("Juno Park hands Inspector Okafor the key while Mara stares at Juno's coat.", CAST)
    assert q == ("the girl in the red raincoat hands the inspector in the yellow coat the key while "
                 "the inspector in the yellow coat stares at the girl in the red raincoat's coat.")
    assert R.query_text("A quiet park at night.", CAST) == "A quiet park at night."
    assert R.query_text("Inspector Mara Okafor arrives.", CAST) == "the inspector in the yellow coat arrives."


def test_people_come_from_the_planner_or_the_cast():
    assert R.planned_people({"people_in_frame": 0, "characters": ["AMI"]}) == 0
    assert R.planned_people({"characters": ["A", "B"]}) == 2
    assert [R.bucket(n, "ECS") for n in (0, 1, 2, 5)] == [0, 0, 2, 3]
    assert [R.bucket(n, "MS") for n in (0, 1, 2, 5)] == [0, 1, 2, 3]


def index_table():
    rows = [("a", "MS", 1), ("b", "MS", 2), ("c", "MS", 2), ("d", "ECS", 0), ("e", "LS", 4)]
    return pd.DataFrame([{"ref_id": r, "film": f"tt{r}", "label5": l, "people": n} for r, l, n in rows])


def test_candidates_fall_back_from_exact_to_near_to_any():
    idx = index_table()
    pool, level = R.candidates(idx, "MS", 2)
    assert level == "exact" and list(pool.ref_id) == ["b", "c"]
    assert R.candidates(idx, "MS", 3)[1] == "near"
    assert R.candidates(idx, "LS", 0)[1] == "any"
    assert R.candidates(idx, "ECS", 1) [1] == "exact"     # 0 and 1 are one bucket at ECS


def test_rank_orders_by_cosine_and_summary_counts_reuse():
    idx = index_table()
    emb = np.eye(5, dtype=np.float32)
    text = np.array([0, 0.2, 0.9, 0, 0], np.float32)
    shot = {"id": "S01_01", "scale": "MS", "people_in_frame": 2, "beat": "b", "characters": []}
    r = R.rank(idx, emb, shot, text, "b")
    assert [x["ref_id"] for x in r["refs"]] == ["c", "b"] and r["fallback"] == "exact" and r["size_pool"] == 3
    s = R.summarize([r, {**r, "shot_id": "S01_02"}])
    assert s["top1_frames_reused"] == 1 and s["fallback"]["exact"] == 2


def test_contact_sheet_picks_per_scale_in_story_order():
    res = [{"shot_id": i, "scale": s} for i, s in enumerate(["MS", "ECS", "MS", "MS", "LS"])]
    assert [r["shot_id"] for r in C.pick(res, 2)] == [1, 0, 2, 4]
    from PIL import Image
    assert C.fit(Image.new("RGB", (1920, 800))).size == C.PANEL


def test_a_frame_goes_to_one_shot_only():
    idx = index_table()
    emb = np.eye(5, dtype=np.float32)
    shots = [{"id": f"S01_0{i}", "scale": "MS", "people_in_frame": 2, "beat": "b", "characters": []} for i in (1, 2, 3)]
    story = {"shots": shots, "characters": {}}
    text = np.array([0, 0.2, 0.9, 0, 0], np.float32)
    res = R.find_all(story, idx, emb, lambda qs: np.stack([text] * len(qs)))
    assert [r["refs"][0]["ref_id"] for r in res] == ["c", "b", "c"]      # pool of two: the third must reuse
    assert [r["skipped_used"] for r in res] == [0, 1, 0]


def test_frames_too_dark_for_structure_stay_out_unless_nothing_else_matches():
    idx = index_table().assign(mean_gray=[80, 9, 80, 9, 80])
    assert "b" not in set(R.candidates(idx, "MS", 2)[0].ref_id)
    only = idx[idx.label5 == "ECS"]
    assert set(R.candidates(idx.assign(mean_gray=9), only.label5.iloc[0], 0)[0].ref_id) == set(only.ref_id)


def test_a_close_up_of_a_person_needs_a_reference_with_a_face():
    from scripts.reference import find_reference as fr
    from scripts.stills.shot_list import ROOT, load_story
    story = load_story(ROOT / "stories" / "round-one" / "story.json")
    point = lambda s: [0.5, 0.5, s]
    person = lambda s: {"main": True, "keypoints": [point(s)] * 18}
    assert fr.face_score([person(0.9), {**person(1.0), "main": False}]) == 0.9 and fr.face_score([]) == 0.0
    need = {s["id"]: fr.needs_face(s, story["characters"]) for s in story["shots"]}
    assert [k for k, v in need.items() if v] == ["S01_03", "S01_12"]              # his two close-ups, not the doll's or the scissors
    index = pd.DataFrame({"ref_id": ["hand", "face"], "film": ["a", "b"], "label5": ["CS", "CS"], "people": [1, 1], "face": [0.1, 0.9]})
    shot = {"id": "x", "scale": "CS", "people_in_frame": 1, "beat": "", "characters": []}
    emb, text = np.array([[1.0, 0.0], [0.5, 0.5]]), np.array([1.0, 0.0])
    top = lambda face: fr.rank(index, emb, shot, text, "", face=face)["refs"][0]["ref_id"]
    assert (top(False), top(True)) == ("hand", "face")
    assert len(fr.candidates(index.assign(face=0.0), "CS", 1, face=True)[0]) == 2       # nobody has a face: keep the pool
