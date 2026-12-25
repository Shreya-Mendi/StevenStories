"""The finished film: how lines sound in the room and on the phone, the title over a shot, and the cut list."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.film import edit, final_cut, room_sound, voice
from scripts.film import title as title_over

ROOT = Path(__file__).resolve().parents[1]
SR = 48000
CUT = json.loads(final_cut.CUT_LIST.read_text())


def _voice_like(seconds=1.0, seed=0):
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * 150 * k * t + k) / k for k in range(1, 40)) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))
    return 0.1 * x / np.sqrt(np.mean(x ** 2))


def _share(x, low, high):
    p, f = np.abs(np.fft.rfft(x)) ** 2, np.fft.rfftfreq(len(x), 1 / SR)
    return p[(f >= low) & (f < high)].sum() / p.sum()


def test_the_room_adds_a_quiet_tail_and_leaves_the_voice_alone():
    x = _voice_like()
    y = room_sound.in_room(x)
    tail = y.copy()
    tail[: len(x)] -= x
    assert 10 * np.log10(np.sum(tail ** 2) / np.sum(x ** 2)) == pytest.approx(room_sound.ROOM_WET_DB, abs=0.1)
    assert np.allclose(y[: int(0.008 * SR)], x[: int(0.008 * SR)]) and 0.3 < (len(y) - len(x)) / SR < 0.7
    assert not np.any(room_sound.in_room(np.zeros(1000)))


def test_the_phone_keeps_only_the_telephone_band_at_the_same_loudness():
    x = _voice_like()
    y = room_sound.on_phone(x)
    assert _share(x, *room_sound.PHONE_BAND) < 0.9 < 0.97 < _share(y, *room_sound.PHONE_BAND)
    assert np.sqrt(np.mean(y ** 2)) == pytest.approx(np.sqrt(np.mean(x ** 2)), rel=0.01)


def test_the_ring_is_one_second_on_two_off_and_the_snip_is_short():
    ring = room_sound.ringing(3.5)
    assert np.abs(ring[int(1.1 * SR): int(2.9 * SR)]).max() == 0 and np.abs(ring[int(3.1 * SR):]).max() > 0
    cut = room_sound.snip()
    loud = np.flatnonzero(np.abs(cut) > 0.1 * np.abs(cut).max())
    assert (loud[-1] - loud[0]) / SR < 0.15 and _share(cut, 2000, 24000) > 0.9


def test_the_rain_holds_each_shots_level_across_the_cuts_and_ends_with_its_last_shot():
    spans = {"A": (1.0, 5.0), "B": (5.0, 9.0), "C": (9.0, 13.0)}
    x = room_sound.under(room_sound.rain(14.0), spans, {"A": -40, "B": -34}, lead_s=0.9)
    level = lambda a, b: 20 * np.log10(np.sqrt(np.mean(x[int(a * SR): int(b * SR)] ** 2)))        # noqa: E731
    assert level(1.5, 4.5) == pytest.approx(-40, abs=1.5) and level(5.5, 8.5) == pytest.approx(-34, abs=1.5)
    assert not np.any(x[: int(0.05 * SR)]) and level(0.5, 1.0) > -46          # heard in the black before the picture
    steps = [level(4.5 + k / 10, 4.6 + k / 10) for k in range(10)]
    assert min(steps) > -43.5                                               # no hole at the cut
    assert not np.any(x[int(9.85 * SR):]) and _share(room_sound.air(5.0), 0, 2000) > 0.9
    assert _share(room_sound.rain(5.0), 300, 9000) > 0.9


def test_the_cut_list_stops_the_rain_when_the_window_opens_and_keeps_only_the_chosen_effects(tmp_path):
    rows = {r["id"]: r for r in CUT["shots"]}
    ids = list(rows)
    opens = ids.index("S01_10")
    assert all("rain_db" in rows[i] and "air_db" not in rows[i] for i in ids[:opens])
    assert all("air_db" in rows[i] and "rain_db" not in rows[i] for i in ids[opens:])
    for sid in ("S01_01", "S01_06"):                                        # shot 6 came back with babble in it
        (tmp_path / "round-one" / "effects").mkdir(parents=True, exist_ok=True)
        (tmp_path / "round-one" / "effects" / f"{sid}.wav").write_bytes(b"x")
    assert list(final_cut.effects(CUT, tmp_path)) == ["S01_01"]


def test_the_title_shows_only_in_its_window_and_the_thread_is_drawn_left_to_right():
    size, fps = (320, 180), 10
    t = title_over.Title("The Last Row", size)
    grey = np.full((180, 320, 3), 90, np.uint8)
    out = list(title_over.titled([grey] * 50, t, fps, 0.5, 3.5))
    changed = [bool(np.any(f != grey)) for f in out]
    assert not any(changed[:6]) and all(changed[8:38]) and not any(changed[41:])
    red = lambda f: np.flatnonzero(((f[..., 0].astype(int) - f[..., 1]) > 60).any(0))        # noqa: E731
    early, late = red(out[13]), red(out[28])
    assert early.max() < late.max() - 40 and abs(early.min() - late.min()) <= 3


def test_a_film_without_cards_starts_and_ends_on_black_and_plays_its_spot_sounds(tmp_path):
    story = {"title": "T", "characters": {}, "shots": [{"id": "A", "duration_s": 1.0, "camera_move": "static"}]}
    cfg = edit.FilmConfig(fps=10, size=(64, 36), cards=False, open_s=0.6, close_s=1.0, card_dissolve_s=0.2, fade_out_s=0.5,
                          title_over="A", title_at_s=0.1, title_hold_s=0.5)
    tick = np.full(4800, 0.4)
    rep = edit.make_film(story, {"A": np.full((36, 64, 3), 200, np.uint8)}, tmp_path / "f.mp4", tmp_path / "w", cfg,
                         card_renderer=lambda *a, **k: pytest.fail("drew a card"),
                         spots=[{"shot_id": "A", "at_s": 0.5, "audio": tick}])
    frames = list(edit.video_frames(tmp_path / "f.mp4", rep["total_frames"], (64, 36), 10))
    assert frames[0].max() < 20 and frames[-1].max() < 20 and frames[7].mean() > 120
    assert [s["overlap_in_frames"] for s in rep["segments"]] == [0, 2, 5]
    mix = voice.decode(tmp_path / "w" / "mix.wav")
    at = int((rep["shots"][0]["start_s"] + 0.5) * SR)
    assert np.abs(mix[at + 1000: at + 3000]).mean() > 0.25


def test_the_music_dips_as_far_as_the_cut_list_says():
    cfg = edit.FilmConfig(duck_db=4.5, mood="upbeat")
    line = voice.SpokenLine(_voice_like(2.0), 2.0, 2.0, "x", "x", Path("x"))
    cue = type("C", (), {"start_s": 1.5})()
    _, levels = edit.build_mix([cue], [line], 6.0, 0.5, 5.5, cfg)
    assert levels["duck_depth_db_setting"] == 4.5 and levels["duck_achieved_db"] == pytest.approx(-4.5, abs=0.4)


def test_the_cut_list_says_who_kenji_is_and_puts_every_line_inside_its_shot():
    story = final_cut.merged_story({**CUT, "voices": True})
    ids = [s["id"] for s in story["shots"]]
    assert ids == ["S01_00"] + [f"S01_{n:02d}" for n in range(1, 12)] + ["S01_11B", "S01_12"]
    said = [(s["id"], ln["speaker"], ln["text"]) for s in story["shots"] for ln in s["lines"]]
    assert said[0] == ("S01_00", "TETSUO", "You left this behind, Kenji.") and len(said) == 9
    assert ("S01_11B", "KENJI", "Dad?") in said and not any(i == "S01_11" for i, *_ in said)
    base = json.loads((ROOT / "stories/round-one/story.json").read_text())
    assert next(s for s in story["shots"] if s["id"] == "S01_09")["beat"] != next(s for s in base["shots"] if s["id"] == "S01_09")["beat"]
    assert "—" not in final_cut.CUT_LIST.read_text()
    title = CUT["title"]
    row = next(r for r in CUT["shots"] if r["id"] == title["over"])
    assert title["at"] + title["hold"] <= row["line"]["at"]                    # nobody speaks over the title


def test_every_line_plays_the_recording_that_was_picked():
    if not (ROOT / "stories/round-one/voices/S01_00_TETSUO.wav").exists():
        pytest.skip("the recordings are not in git")
    takes = final_cut.recordings("round-one")
    assert sorted(takes) == sorted(r["id"] for r in CUT["shots"] if r.get("line"))
    for r in CUT["shots"]:
        if r.get("line"):
            length = voice.prepare_line(voice.LineAudio(takes[r["id"]], "x", "x")).spoken_s
            shot = next(s for s in final_cut.merged_story(CUT)["shots"] if s["id"] == r["id"])
            assert r["line"]["at"] + length <= shot["duration_s"]


def test_shot_nine_plays_the_retouched_second_clip_and_the_snip_waits_for_the_line():
    row = next(r for r in CUT["shots"] if r["id"] == "S01_09")
    assert row["take"] == "S01_09_one_cut"
    line = ROOT / "stories/round-one/voices/S01_09_TETSUO.wav"
    if line.exists():
        spoken = voice.prepare_line(voice.LineAudio(line, "x", "x")).spoken_s
        assert row["line"]["at"] + spoken <= row["snip_at"] + 0.05


def test_the_loose_bit_of_thread_goes_and_the_thread_and_the_blade_stay():
    import importlib.util
    spec = importlib.util.spec_from_file_location("one_cut", ROOT / "stories/round-one-pickups/chosen/one_cut.py")
    one_cut = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(one_cut)
    import cv2
    clean = np.full((480, 816, 3), (8, 18, 26), np.uint8)
    cv2.line(clean, (300, 160), (800, 380), (190, 195, 200), 24)                # the blade
    cv2.line(clean, (640 - 86, 480), (640 - 47, 262), (210, 30, 45), 9)         # the thread
    picture = clean.copy()
    cv2.line(picture, (500, 262), (572, 255), (210, 30, 45), 7)                 # the loose bit, on the blade
    line = one_cut.track(picture, np.array([-0.18, 645.0]), near=30)
    mask = one_cut.loose_bit(picture, line)
    fixed = one_cut.fill(picture, mask)
    assert mask.any() and not one_cut.red(fixed)[:300, :560].any()
    assert np.array_equal(fixed[~mask], picture[~mask])                         # nothing else is touched
    assert np.abs(fixed[mask].astype(int) - clean[mask]).mean() < 8             # and the blade carries on


def test_a_film_without_voices_keeps_its_lines_written_and_plays_none():
    assert CUT["voices"] is False and sum("line" in r for r in CUT["shots"]) == 9       # Shreya cut the voices, 2026-12-25
    assert not any(s["lines"] for s in final_cut.merged_story(CUT)["shots"])
    spoken = final_cut.merged_story({**CUT, "voices": True})["shots"]
    assert [s["lines"][0]["text"] for s in spoken if s["lines"]] == [r["line"]["text"] for r in CUT["shots"] if r.get("line")]
    assert [s["duration_s"] for s in spoken] == [s["duration_s"] for s in final_cut.merged_story(CUT)["shots"]]


def test_a_changed_recording_is_refused(tmp_path):
    d = tmp_path / "s" / "voices"
    d.mkdir(parents=True)
    (d / "a.wav").write_bytes(b"one")
    (d / "voices.json").write_text(json.dumps({"lines": {"A": {"file": "a.wav", "sha256": "0" * 64}}}))
    with pytest.raises(ValueError, match="not the recording"):
        final_cut.recordings("s", tmp_path)
