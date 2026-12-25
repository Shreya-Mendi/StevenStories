"""Scoring the film's clips: which clips are scored, against which plan, and how the counts add up."""

import json
from pathlib import Path

import numpy as np

from scripts.animate.clips import write_clip
from scripts.animate.ken_burns import ken_burns_frames
from scripts.film import score_clips


def test_only_shots_with_a_clip_are_scored_each_against_its_own_storys_plan(tmp_path):
    for slug, scale in (("a", "LS"), ("b", "ECS")):
        (tmp_path / slug / "clips").mkdir(parents=True)
        (tmp_path / slug / "story.json").write_text(json.dumps(
            {"shots": [{"id": "X", "scale": scale, "camera_move": "static"}, {"id": "Y", "scale": scale, "camera_move": "dolly_in"}]}))
    (tmp_path / "a" / "clips" / "X.mp4").write_bytes(b"0")
    (tmp_path / "b" / "clips" / "Y.mp4").write_bytes(b"0")
    cut = {"story": "a", "pickups": "b", "shots": [{"id": "X"}, {"id": "Y", "from": "pickups"}, {"id": "X", "from": "pickups"}]}
    assert [(r["shot_id"], r["scale"], r["move"]) for r in score_clips.clips_in(cut, tmp_path)] == [("X", "LS", "static"), ("Y", "ECS", "dolly_in")]


def test_a_push_in_is_read_from_the_clip_and_the_middle_frame_is_the_size_score(tmp_path):
    rng = np.random.default_rng(0)
    img = np.kron(rng.integers(0, 255, (24, 40, 3), np.uint8), np.ones((20, 20, 1), np.uint8))
    write_clip(ken_burns_frames(img, "dolly_in", fps=24, seconds=2.0), tmp_path / "X.mp4", 24)
    row = score_clips.camera({"shot_id": "X", "path": str(tmp_path / "X.mp4"), "scale": "MS", "move": "dolly_in"}, str(tmp_path))
    assert row["move_ok"] and row["move_seen"] == "in" and row["zoom"] > 0.05 and row["frames"] == 48
    assert [Path(p).name for p in row["stills"]] == ["X_first.png", "X_middle.png", "X_last.png"]
    done = score_clips.add_sizes([row], lambda paths: [{"pred": p, "confidence": 0.9} for p in ("wide", "medium", "close")])
    assert done[0]["size_ok"] and (done[0]["size_first"], done[0]["size_last"]) == ("wide", "close") and "stills" not in done[0]


def test_the_counts():
    row = lambda asked, ok, size_ok, last="close": {"move_asked": asked, "move_ok": ok, "size_ok": size_ok,        # noqa: E731
                                                    "size_first": "close", "size_seen": "close", "size_last": last}
    s = score_clips.summary([row("in", True, True), row("static", False, True), row("static", True, False, "wide")])
    assert s == {"clips": 3, "camera_ok": 2, "size_ok": 2, "both_ok": 1, "moves_asked": 1, "moves_ok": 1, "static_asked": 2,
                 "static_ok": 1, "size_steady": 2}
