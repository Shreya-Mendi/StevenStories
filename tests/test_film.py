"""Tests for the film stage (voice, music, edit). CPU only, no network: edge-tts is replaced by a fake
module, `say` by a fake synth, and every clip and still is synthetic. The reel test drives the local
Playwright Chromium and is skipped where it is not installed."""

import json
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.animate.clips import write_clip
from scripts.film import animatic, edit, music, reel, timeline, voice
from src.almighty.runlog import OUTPUTS

FPS = 24


def tone_wav(path: Path, seconds: float, *, pad_s: float = 0.0, sr: int = 24000, freq: float = 220.0) -> Path:
    """A tone of `seconds` with `pad_s` of silence on both sides, as a 16-bit mono WAV."""
    t = np.arange(int(seconds * sr)) / sr
    x = np.concatenate([np.zeros(int(pad_s * sr)), 0.5 * np.sin(2 * np.pi * freq * t), np.zeros(int(pad_s * sr))])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())
    return path


# --- timeline --------------------------------------------------------------------------------

def test_layout_counts_frames_and_overlaps_dissolves():
    segs = timeline.layout([("open", "card", 2.0, 0), ("A", "shot", 3.0, 0), ("B", "shot", 2.5, 0.5),
                            ("close", "card", 2.0, 0.5)], FPS)
    assert [s.frames for s in segs] == [48, 72, 60, 48]
    assert [s.overlap_in for s in segs] == [0, 0, 12, 12]
    assert [s.start for s in segs] == [0, 48, 108, 156]
    assert timeline.total_frames(segs) == 48 + 72 + 60 + 48 - 24


def test_dissolve_is_capped_at_half_of_either_picture():
    segs = timeline.layout([("A", "shot", 2.0, 0), ("B", "shot", 0.4, 1.0)], FPS)
    assert segs[1].frames == 10 and segs[1].overlap_in == 5


def test_lines_get_lead_in_never_overlap_and_overruns_are_reported():
    shots = [{"id": "A", "lines": [{"speaker": "X", "text": "one"}]},
             {"id": "B", "lines": [{"speaker": "Y", "text": "two"}, {"speaker": "X", "text": "three"}]}]
    segs = timeline.layout([("A", "shot", 2.0, 0), ("B", "shot", 4.0, 0)], FPS)
    spoken = {("A", 0): 2.5, ("B", 0): 1.0, ("B", 1): 0.5}
    cues = timeline.schedule_lines(segs, shots, spoken, FPS)
    a, b0, b1 = cues
    assert a.start_s == pytest.approx(0.3) and a.overrun_s == pytest.approx(0.8)
    assert b0.start_s == pytest.approx(2.8 + timeline.MIN_GAP_S)       # pushed back by the spill, not overlapping
    assert b0.delay_s == pytest.approx(2.95 - 2.3)
    assert b1.start_s == pytest.approx(b0.end_s + timeline.LINE_GAP_S)
    assert b1.overrun_s == 0
    rows = timeline.overrun_report(cues)
    assert [r["shot_id"] for r in rows] == ["A"] and rows[0]["overrun_s"] == pytest.approx(0.8)


# --- voice -------------------------------------------------------------------------------------

def test_speech_bounds_trim_the_padding(tmp_path):
    sr = 24000
    x = voice.decode(tone_wav(tmp_path / "t.wav", 1.0, pad_s=0.5, sr=sr), sr)
    x = x + np.random.default_rng(0).normal(0, 1e-4, len(x))           # a -80 dB noise floor
    i0, i1 = voice.speech_bounds(x, sr)
    assert i0 / sr == pytest.approx(0.5 - voice.GUARD_S, abs=0.011)
    assert i1 / sr == pytest.approx(1.5 + voice.GUARD_S, abs=0.011)


def test_level_sets_active_rms_and_limits_only_the_peaks():
    sr = 48000
    x = 0.01 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    y = voice.level(x, rms_db=-20, peak_db=-3, sr=sr)
    assert voice.db(voice.active_rms(y, sr)) == pytest.approx(-20, abs=0.05)
    gap = np.concatenate([x, np.zeros(sr), x])                             # a pause does not count
    assert voice.db(voice.active_rms(gap, sr)) == pytest.approx(voice.db(voice.active_rms(x, sr)), abs=0.01)
    spiky = 0.1 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    spiky[::9600] = 1.0                                                     # five clicks
    z = voice.level(spiky, rms_db=-20, peak_db=-3, sr=sr)
    assert np.max(np.abs(z)) <= 10 ** (-3 / 20) + 1e-9
    assert voice.db(voice.active_rms(z, sr)) == pytest.approx(-20, abs=0.3)   # the clicks did not pull the line down


class FakeCommunicate:
    calls: list = []
    fail = False

    def __init__(self, text, voice="", rate="+0%", pitch="+0Hz", **kw):
        FakeCommunicate.calls.append((text, voice))
        self.text = text

    async def save(self, path):
        if FakeCommunicate.fail:
            raise ConnectionError("offline")
        tone_wav(Path(path), 0.1 * len(self.text.split()) + 0.3, pad_s=0.1)


@pytest.fixture
def fake_edge(monkeypatch):
    FakeCommunicate.calls, FakeCommunicate.fail = [], False
    monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=FakeCommunicate))
    return FakeCommunicate


def test_edge_voice_is_used_cached_and_retired_names_resolve(tmp_path, fake_edge):
    a = voice.synthesize_line("Waste of a good scarf.", "en-GB-RyanNeural", tmp_path)
    assert a.engine == "edge-tts" and a.voice == "en-GB-OliverNeural"
    assert fake_edge.calls == [("Waste of a good scarf.", "en-GB-OliverNeural")]
    b = voice.synthesize_line("Waste of a good scarf.", "en-GB-RyanNeural", tmp_path)
    assert b.path == a.path and len(fake_edge.calls) == 1                # cached, no second request
    line = voice.prepare_line(a)
    assert line.spoken_s == pytest.approx(0.1 * 5 + 0.3 + 2 * voice.GUARD_S, abs=0.03)
    assert line.file_s > line.spoken_s


def test_a_line_can_wait_for_its_moment_in_the_shot():
    shots = [{"id": "A", "lines": [{"speaker": "X", "text": "one"}]}, {"id": "B", "lines": [{"speaker": "Y", "text": "two"}]},
             {"id": "C"}]
    segs = timeline.layout([("A", "shot", 2.0, 0), ("B", "shot", 4.0, 0), ("C", "shot", 1.0, 0)], FPS)
    times = edit.line_times("B=1.5", {"shots": shots})
    a, b = timeline.schedule_lines(segs, shots, {("A", 0): 0.5, ("B", 0): 1.0}, FPS, line_at=times)
    assert a.start_s == timeline.LEAD_IN_S and b.start_s == 3.5 and b.delay_s == 0 and b.overrun_s == 0
    assert edit.line_times("", {"shots": shots}) == {}
    with pytest.raises(ValueError, match="no spoken line"):
        edit.line_times("C=1", {"shots": shots})



def test_say_fallback_when_edge_fails_or_offline(tmp_path, fake_edge, monkeypatch):
    said = []
    monkeypatch.setattr(voice, "say_synthesize", lambda text, v, out: (said.append(v), tone_wav(out, 0.5)))
    fake_edge.fail = True
    a = voice.synthesize_line("Papa.", "en-US-AnaNeural", tmp_path, gender="female")
    assert a.engine == "say" and a.voice == "Flo (English (US))" and said == ["Flo (English (US))"]
    fake_edge.calls.clear()
    b = voice.synthesize_line("Dad?", "en-US-EricNeural", tmp_path, offline=True)
    assert b.engine == "say" and fake_edge.calls == []                    # offline never touches the service
    assert not list(tmp_path.glob("*.partial.*"))


def test_say_voice_matches_age_gender_and_accent():
    assert voice.say_voice_for("en-US-RogerNeural") == "Grandpa (English (US))"
    assert voice.say_voice_for("en-US-AnaNeural") == "Flo (English (US))"
    assert voice.say_voice_for("en-GB-HollieNeural") == "Shelley (English (UK))"
    assert voice.say_voice_for("en-GB-OliverNeural") == "Daniel"
    assert voice.say_voice_for("xx-Unknown", gender="female") == "Samantha"


def test_parse_voice_list():
    text = ("Name                 Gender    ContentCategories      VoicePersonalities\n"
            "-------------------  --------  ---------------------  ------------------\n"
            "en-US-AnaNeural      Female    Cartoon, Conversation  Cute\n"
            "en-GB-OliverNeural   Male      General                Friendly, Positive\n")
    assert voice.parse_voice_list(text) == [{"name": "en-US-AnaNeural", "gender": "Female"},
                                            {"name": "en-GB-OliverNeural", "gender": "Male"}]


def test_every_interview_voice_is_live():
    """Against the committed snapshot of `edge-tts --list-voices` (data/outputs/film_voice_check.json)."""
    from scripts.story.interview import VOICES
    check = json.loads((OUTPUTS / "film_voice_check.json").read_text())
    live = set(check["live_english"])
    assert set(VOICES) <= live
    assert not set(voice.RETIRED_VOICES) & live
    assert set(voice.RETIRED_VOICES.values()) <= live


# --- music ----------------------------------------------------------------------------------------

def test_score_is_exact_length_normalized_and_deterministic():
    sr = 16000
    a = music.score(3.0, sr=sr, hooks=[0.5])
    assert len(a) == 3 * sr and np.max(np.abs(a)) == pytest.approx(1.0)
    assert np.array_equal(a, music.score(3.0, sr=sr, hooks=[0.5]))
    assert not np.array_equal(a, music.score(3.0, sr=sr, hooks=[0.5], seed=6))   # percussion noise follows the seed
    with pytest.raises(ValueError):
        music.score(1.0, mood="sad trombone")


def test_silent_section_is_silent_after_the_tails_ring_out():
    sr = 16000
    x = music.score(4.0, sr=sr, sections=[(0.0, 1.0, 1.0, True), (1.0, 4.0, 0.0, False)])
    assert np.max(np.abs(x[int(2.3 * sr):])) < 1e-6
    assert np.max(np.abs(x[: sr])) > 0.5


@pytest.mark.parametrize("bpm", [104, 80])
def test_tempo_sets_the_beat(bpm):
    sr = 16000
    x = music.score(10.0, bpm=bpm, sr=sr)
    env = voice.frame_rms(x, sr)                                          # 10 ms hops
    env = env - env.mean()
    ac = np.correlate(env, env, "full")[len(env) - 1:]
    lo, hi = 45, 100                                                      # lags 0.45 to 1.0 s
    lag = (lo + int(np.argmax(ac[lo:hi]))) * 0.01
    assert lag == pytest.approx(60 / bpm, abs=0.02)


def test_hook_length_follows_the_tempo():
    assert music.hook_seconds("upbeat") == pytest.approx(7 * 60 / 104)
    assert music.hook_seconds("upbeat", bpm=60) == pytest.approx(7.0)


def test_duck_gain_dips_early_holds_and_recovers():
    sr = 8000
    v = np.zeros(5 * sr)
    v[sr: 2 * sr] = 0.1 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr)
    g_db = 20 * np.log10(music.duck_gain(v, sr))
    at = lambda s: g_db[int(s * sr)]
    assert at(0.2) == pytest.approx(0.0, abs=0.01)
    assert at(1.0) < -music.DUCK_DB + 1.0                                 # already down at the first syllable
    assert at(1.5) == pytest.approx(-music.DUCK_DB, abs=0.05)
    assert at(2.0 + music.HOLD_S - 0.02) < -music.DUCK_DB + 0.2           # held through a short pause
    assert at(4.8) > -0.05                                                # released


# --- reel -------------------------------------------------------------------------------------------

def test_reel_template_has_the_hooks_and_no_em_dash():
    html = reel.REEL_HTML.read_text()
    assert "window.setup" in html and "window.render" in html
    assert "\u2014" not in html
    with pytest.raises(ValueError):
        reel.card_params("middle", title="x", seconds=1)


def test_render_card_tiny(tmp_path):
    pytest.importorskip("playwright.sync_api")
    params = reel.card_params("open", title="Tiny", kicker="TEST", sub="card", seconds=0.25)
    try:
        out = reel.render_card(params, tmp_path, fps=8, size=(192, 108))
    except Exception as e:                                                # no Chromium installed here
        pytest.skip(f"Playwright Chromium unavailable: {e}")
    streams = edit.probe(out)["streams"]
    assert streams[0]["codec_name"] == "h264" and int(streams[0]["nb_frames"]) == 2
    assert (streams[0]["width"], streams[0]["height"]) == (192, 108)
    mtime = out.stat().st_mtime
    assert reel.render_card(params, tmp_path, fps=8, size=(192, 108)) == out and out.stat().st_mtime == mtime


# --- edit ----------------------------------------------------------------------------------------------

def test_conform_plan():
    assert edit.conform_plan(5.0, 5.0) == ("exact", 1.0)
    assert edit.conform_plan(5.0, 4.0) == ("trim", 0.8)
    assert edit.conform_plan(4.0, 4.8) == ("retime", pytest.approx(1.2))
    assert edit.conform_plan(3.0, 5.0) == ("hold", pytest.approx(2.0))


def ramp_clip(path: Path, n: int, fps: float, size=(64, 48)) -> Path:
    frames = np.stack([np.full((size[1], size[0], 3), int(255 * i / max(1, n - 1)), np.uint8) for i in range(n)])
    return write_clip(frames, path, fps)


def test_video_frames_trim_hold_and_retime(tmp_path):
    clip = ramp_clip(tmp_path / "c.mp4", 12, 12)                          # 1.0 s, dark to bright
    trim = list(edit.video_frames(clip, 12, (32, 24), FPS, edit.conform_plan(1.0, 0.5)))
    assert len(trim) == 12 and trim[-1].mean() < 160                       # stopped halfway up the ramp
    hold = list(edit.video_frames(clip, 48, (32, 24), FPS, edit.conform_plan(1.0, 2.0)))
    assert len(hold) == 48 and np.array_equal(hold[30], hold[-1]) and hold[-1].mean() > 200
    slow = list(edit.video_frames(clip, 29, (32, 24), FPS, edit.conform_plan(1.0, 29 / FPS)))
    assert len(slow) == 29 and slow[-1].mean() > 200 and slow[0].shape == (24, 32, 3)


def test_stream_film_blends_dissolves_and_writes_every_frame():
    segs = timeline.layout([("a", "shot", 1.0, 0), ("b", "shot", 1.0, 0.25), ("c", "shot", 0.5, 0)], 8)
    color = {"a": 0, "b": 200, "c": 100}
    solid = lambda value, n: (np.full((4, 4, 3), value, np.uint8) for _ in range(n))
    src = {s.key: solid(color[s.key], s.frames) for s in segs}
    out = []
    n = edit.stream_film(segs, src, out.append)
    assert n == len(out) == timeline.total_frames(segs) == 8 + 8 + 4 - 2
    means = [f.mean() for f in out]
    assert means[:6] == [0] * 6 and 0 < means[6] < means[7] < 200 and means[8] == 200
    assert means[-4:] == [100] * 4                                         # hard cut into c


def test_slate_switches_at_the_middle_of_a_dissolve():
    segs = timeline.layout([("a", "shot", 1.0, 0), ("b", "shot", 1.0, 0.5)], 8)   # 4 dissolve frames
    solid = lambda n: (np.zeros((4, 4, 3), np.uint8) for _ in range(n))
    mark = lambda v: (np.full((4, 4, 3), v, np.float32), np.ones((4, 4, 1), np.float32))  # opaque marker
    out = []
    edit.stream_film(segs, {s.key: solid(s.frames) for s in segs}, out.append, {"a": mark(10), "b": mark(20)})
    assert [int(f.mean()) for f in out[4:8]] == [10, 10, 20, 20]


def test_slate_overlay_is_partly_transparent():
    rgb, a = edit.slate_overlay({"id": "S01_01", "scale": "LS", "camera_move": "dolly_in",
                                 "beat": "Tetsuo knits beside an empty desk as rain streaks the window."}, (320, 180))
    assert rgb.shape == (180, 320, 3) and a.shape == (180, 320, 1)
    assert a.max() > 0.5 and a[60:100, 100:220].max() == 0                 # the middle of the picture stays clear


def solid_card(params, out_dir, fps, size):
    shade = 40 if params["kind"] == "open" else 220
    n = max(1, int(round(params["seconds"] * fps)))
    return write_clip(np.full((n, size[1], size[0], 3), shade, np.uint8), Path(out_dir) / f"{params['kind']}.mp4", fps)


def fake_synth(text, voice_name, cache_dir, *, gender=None, offline=False):
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = tone_wav(cache_dir / f"{abs(hash(text))}.wav", 0.4 * len(text.split()), pad_s=0.15)
    return voice.LineAudio(path, "edge-tts", voice_name)


def test_make_film_end_to_end_on_fakes(tmp_path):
    story = {
        "title": "Tiny Test",
        "characters": {"ODA": {"voice": "en-US-AriaNeural", "gender": "female"},
                       "PIP": {"voice": "en-US-AnaNeural", "gender": "female"}},
        "shots": [
            {"id": "S01_01", "beat": "Oda lifts the lid.", "scale": "MS", "camera_move": "dolly_in",
             "duration_s": 2.0, "lines": [{"speaker": "ODA", "text": "You came out round."}]},
            {"id": "S01_02", "beat": "The bun blinks.", "scale": "CS", "camera_move": "static",
             "duration_s": 1.5, "lines": [{"speaker": "PIP", "text": "Ma? Ma? Ma? Ma?"}]},
        ],
    }
    rng = np.random.default_rng(1)
    pictures = {"S01_01": rng.integers(0, 255, (90, 160, 3), dtype=np.uint8),
                "S01_02": ramp_clip(tmp_path / "clip.mp4", 10, 10, size=(176, 96))}
    cfg = edit.FilmConfig(fps=12, size=(160, 96), open_s=1.0, close_s=1.0, slate=True)
    out = tmp_path / "film.mp4"
    rep = edit.make_film(story, pictures, out, tmp_path / "work", cfg, synth=fake_synth, card_renderer=solid_card)

    assert rep["frames_written"] == rep["total_frames"] == 12 + 24 + 18 + 12 - 6 - 6
    streams = {s["codec_type"]: s for s in rep["output"]["probe"]["streams"]}
    assert streams["video"]["codec_name"] == "h264" and streams["audio"]["codec_name"] == "aac"
    assert int(streams["video"]["nb_frames"]) == rep["total_frames"]
    assert float(streams["audio"]["duration"]) == pytest.approx(rep["total_s"], abs=0.05)
    assert [r["picture"] for r in rep["shots"]] == ["still", "clip"]
    assert rep["shots"][1]["conform"] == "hold"                            # a 1.0 s clip in a 1.5 s shot: 1.5x is past MAX_STRETCH
    pip = rep["lines"][1]
    assert pip["overrun_s"] > 0 and rep["overruns"][0]["shot_id"] == "S01_02"
    assert rep["levels"]["duck_achieved_db"] == pytest.approx(-music.DUCK_DB, abs=1.0)
    assert rep["levels"]["mix_peak_dbfs_before_trim"] is not None


# --- animatic -----------------------------------------------------------------------------------------

def test_ref_ids_from_every_shape():
    assert animatic.ref_ids_from({"S1": {"ref_id": "a", "top5": ["a", "b"], "fallback": "none"}}) == {"S1": "a"}
    assert animatic.ref_ids_from({"S1": "a", "S2": ["b", "c"], "S3": [{"ref_id": "d"}]}) == \
        {"S1": "a", "S2": "b", "S3": "d"}
    assert animatic.ref_ids_from([{"shot_id": "S1", "refs": [{"ref_id": "e"}]}]) == {"S1": "e"}
    assert animatic.ref_ids_from({"shots": [{"id": "S1", "ref_id": "f"}]}) == {"S1": "f"}


def test_placeholders_use_depth_when_on_disk_else_a_card(tmp_path):
    Image.fromarray(np.full((27, 48), 128, np.uint8)).save(tmp_path / "r1.png")
    story = {"shots": [{"id": "A", "scale": "MS", "composition": "two at a table"}, {"id": "B"}, {"id": "C"}]}
    pics, kinds = animatic.placeholders(story, {"A": "r1", "B": "gone"}, tmp_path, (160, 90))
    assert pics["A"] == tmp_path / "r1.png" and kinds["A"]["placeholder"] == "depth"
    assert kinds["B"] == {"placeholder": "card", "ref_id": "gone", "reason": "no depth map on disk"}
    assert kinds["C"]["reason"] == "no reference" and pics["C"].size == (160, 90)


def test_an_unreadable_clip_falls_back_to_a_card(tmp_path):
    story = {"title": "T", "characters": {}, "shots": [
        {"id": "S1", "beat": "b", "scale": "MS", "camera_move": "static", "duration_s": 1.0, "lines": []}]}
    broken = tmp_path / "S1.mp4"
    broken.write_bytes(b"not a video")
    cfg = edit.FilmConfig(fps=8, size=(64, 48), open_s=0.5, close_s=0.5)
    rep = edit.make_film(story, {"S1": broken}, tmp_path / "f.mp4", tmp_path / "w", cfg, synth=fake_synth,
                         card_renderer=solid_card)
    assert rep["shots"][0]["picture"] == "card" and "fallback_reason" in rep["shots"][0]
    assert rep["frames_written"] == rep["total_frames"]


def test_pictures_from_dir_prefers_clip_then_still_then_card(tmp_path):
    ramp_clip(tmp_path / "A.mp4", 4, 4)
    Image.new("RGB", (32, 18)).save(tmp_path / "A.png")
    Image.new("RGB", (32, 18)).save(tmp_path / "B.jpg")
    story = {"shots": [{"id": "A"}, {"id": "B"}, {"id": "C", "scale": "LS", "composition": "a tiny room"}]}
    pics, src = edit.pictures_from_dir(story, tmp_path, (160, 90))
    assert src == {"A": "clip", "B": "still", "C": "card"}
    assert pics["A"] == tmp_path / "A.mp4" and pics["C"].size == (160, 90)
