"""The edit's generated-sound inputs: a music file as the bed, per-shot effects, expressive voices.
No model runs; the voice engine's subprocess is faked."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.film import edit, expressive_voice, voice

SR = 8000


def _tone(seconds, sr=SR, amp=0.3, hz=220.0):
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2 * np.pi * hz * t)


def _wav(path: Path, x, sr=SR):
    return edit.write_wav(x, path, sr)


def test_score_file_is_cut_to_the_film_and_louder_under_the_cards(tmp_path):
    path = _wav(tmp_path / "cue.wav", _tone(30.0))
    cfg = edit.FilmConfig()
    bed = edit.score_bed(path, 20.0, 4.0, 15.0, cfg, sr=SR)
    assert len(bed) == 20 * SR
    rms = lambda a, b: float(np.sqrt(np.mean(bed[int(a * SR): int(b * SR)] ** 2)))   # noqa: E731
    assert rms(0.5, 3.0) / rms(6.0, 13.0) == pytest.approx(cfg.card_level / cfg.scene_level, rel=0.05)
    short = edit.score_bed(_wav(tmp_path / "short.wav", _tone(5.0)), 20.0, 4.0, 15.0, cfg, sr=SR)
    assert len(short) == 20 * SR and not np.any(short[6 * SR:])     # padded with silence, not looped


def test_effects_sit_under_their_own_shot_with_capped_boost():
    cfg = edit.FilmConfig()
    n = 10 * SR
    loud, quiet = _tone(4.0, amp=0.5), _tone(4.0, amp=0.001)
    fx, rows = edit.effects_track([("A", 1.0, 3.0, loud), ("B", 5.0, 3.0, quiet), ("C", 8.0, 1.0, np.zeros(SR))],
                                  n, cfg, sr=SR)
    assert not np.any(fx[: SR]) and np.any(fx[SR: 4 * SR])
    assert not np.any(fx[4 * SR + 10: 5 * SR])                     # cut to the shot's 3 s, not the 4 s file
    a = fx[int(1.2 * SR): int(3.8 * SR)]
    assert voice.db(float(np.sqrt(np.mean(a ** 2)))) == pytest.approx(cfg.effects_rms_db, abs=0.5)
    by = {r["shot_id"]: r for r in rows}
    assert by["B"]["gain_db"] == pytest.approx(cfg.effects_max_boost_db, abs=0.01)
    assert by["C"]["used"] is False


def test_mix_reports_the_music_source_and_effects(tmp_path):
    cfg = edit.FilmConfig(score_path=str(_wav(tmp_path / "cue.wav", _tone(30.0))))
    mix, rep = edit.build_mix([], [], 20.0, 4.0, 15.0, cfg, sr=SR, effects=[("A", 5.0, 3.0, _tone(3.0))])
    assert rep["music_source"] == "score file" and rep["effects"][0]["used"]
    _, rep2 = edit.build_mix([], [], 20.0, 4.0, 15.0, edit.FilmConfig(), sr=SR)
    assert rep2["music_source"] == "code score" and rep2["effects"] == []


# --- expressive voices --------------------------------------------------------------------------

STORY = {"characters": {"OLD": {"voice": "en-US-RogerNeural", "gender": "male"}},
         "shots": [{"id": "S1", "lines": [{"speaker": "OLD", "text": "Go on, then."}]},
                   {"id": "S2", "lines": [{"speaker": "OLD", "text": "It's me."}]}]}


@pytest.fixture
def no_samples(monkeypatch, tmp_path):
    """Reference clips without the network: a short tone stands in for the edge voice reading."""
    def fake_sample(edge_voice, cache_dir):
        p = Path(cache_dir) / f"sample_{edge_voice}.wav"
        _wav(p, _tone(1.0))
        return p
    monkeypatch.setattr(expressive_voice, "sample_for", fake_sample)
    python = tmp_path / "python"
    python.write_text("")
    return python


def _fake_runner(made):
    def run(cmd, **kw):
        job = json.loads(Path(cmd[-1]).read_text())
        for item in job["lines"]:
            _wav(Path(item["out"]), _tone(0.8))
            made.append(item)
        Path(cmd[-1]).with_name("chatterbox_job.result.json").write_text(
            json.dumps({"device": "cpu", "load_s": 0.1, "lines": [{"out": Path(i["out"]).name} for i in job["lines"]]}))
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    return run


def test_every_line_is_made_once_with_take_b_and_then_comes_from_the_cache(tmp_path, no_samples):
    made = []
    rep = expressive_voice.render_lines(STORY, tmp_path / "voice", python=no_samples, run=_fake_runner(made))
    assert rep["made"] == 2 and rep["error"] is None
    assert {(m["exaggeration"], m["cfg_weight"]) for m in made} == {(0.8, 0.3)}
    rep2 = expressive_voice.render_lines(STORY, tmp_path / "voice", python=no_samples, run=_fake_runner(made))
    assert rep2["cached"] == 2 and len(made) == 2
    la = expressive_voice.synth_for()("Go on, then.", "en-US-RogerNeural", tmp_path / "voice")
    assert la.engine == "chatterbox" and la.path.exists()


def test_a_failed_voice_run_falls_back_to_edge_and_never_raises(tmp_path, no_samples):
    def broken(cmd, **kw):
        return SimpleNamespace(returncode=1, stdout="", stderr="RuntimeError: MPS out of memory")
    rep = expressive_voice.render_lines(STORY, tmp_path / "voice", python=no_samples, run=broken)
    assert "MPS out of memory" in rep["error"]
    calls = []
    fallback = lambda text, v, d, **kw: calls.append(text) or voice.LineAudio(Path("x.mp3"), "edge-tts", v)  # noqa: E731
    la = expressive_voice.synth_for(fallback=fallback)("It's me.", "en-US-RogerNeural", tmp_path / "voice")
    assert la.engine == "edge-tts" and calls == ["It's me."]
    missing = expressive_voice.render_lines(STORY, tmp_path / "v2", python=tmp_path / "nope")
    assert "no voice venv" in missing["error"]
