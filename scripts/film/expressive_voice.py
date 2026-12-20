"""
Expressive voices for the film: Chatterbox (Resemble AI, MIT), zero-shot voice cloning from a short
reference clip, with an emotion control.

How it works: Chatterbox is a 0.5B Llama-style text-to-speech-token model (T3) that is conditioned on
a speaker embedding taken from a reference clip, then a flow-matching decoder (S3Gen) turns the speech
tokens into a waveform in that speaker's voice. `exaggeration` scales the emotion conditioning;
`cfg_weight` is classifier-free guidance toward the reference's pacing (lower is looser and more
expressive). Shreya picked take B by ear on 2026-12-19: exaggeration 0.8, cfg_weight 0.3 (the
README's setting for dramatic speech), over the defaults 0.5 / 0.5.

Whose voice: each character's reference clip is that character's assigned edge-tts voice reading a
neutral sentence, so no real person's voice is cloned. Every output carries Resemble's Perth
imperceptible watermark (left on).

Chatterbox pins torch 2.6.0, so it lives in its own venv (.venv-voice) and runs as one subprocess
for all of a film's lines (the model loads once, ~11.6 s on this Mac). If it fails, each line falls
back to the edge-tts / say engine in voice.py, so the film is still made.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from scripts.film import voice

ROOT = Path(__file__).resolve().parents[2]
VOICE_PYTHON = ROOT / ".venv-voice" / "bin" / "python"
RUNNER = Path(__file__).with_name("expressive_voice_runner.py")
TAKE_B = {"exaggeration": 0.8, "cfg_weight": 0.3}
SEED = 0
SAMPLE_SR = 24000
SAMPLE_TEXT = ("The morning train was late again, so I walked the long way past the river and stopped to watch "
               "the boats come in. It was quiet, and the water looked almost silver.")
ENGINE = "chatterbox"


def sample_for(edge_voice: str, cache_dir: Path) -> Path:
    """The character's reference clip: their edge voice reading SAMPLE_TEXT, 24 kHz mono WAV."""
    edge_voice = voice.resolve_voice(edge_voice)
    out = Path(cache_dir) / f"sample_{voice._key('sample', edge_voice, SAMPLE_TEXT)}.wav"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    mp3 = out.with_suffix(".partial.mp3")
    voice.edge_synthesize(SAMPLE_TEXT, edge_voice, mp3)
    tmp = out.with_suffix(".partial.wav")
    subprocess.run([voice.FFMPEG, "-y", "-v", "error", "-i", str(mp3), "-ac", "1", "-ar", str(SAMPLE_SR), str(tmp)],
                   check=True)
    mp3.unlink(missing_ok=True)
    tmp.replace(out)
    return out


def line_path(cache_dir: Path, text: str, edge_voice: str, settings: dict = TAKE_B, seed: int = SEED) -> Path:
    key = voice._key(ENGINE, voice.resolve_voice(edge_voice), str(settings["exaggeration"]),
                     str(settings["cfg_weight"]), str(seed), text)
    return Path(cache_dir) / f"{ENGINE}_{key}.wav"


def story_lines(story: dict) -> list[dict]:
    """Every spoken line with the speaker's edge voice, in film order."""
    from scripts.film.edit import _voice_for
    out = []
    for s in story["shots"]:
        for line in s.get("lines", []):
            name, _ = _voice_for(story, line["speaker"])
            out.append({"shot_id": s["id"], "speaker": line["speaker"], "text": line["text"], "edge_voice": name})
    return out


def render_lines(story: dict, cache_dir: Path, settings: dict = TAKE_B, seed: int = SEED,
                 python: Path = VOICE_PYTHON, run=subprocess.run, log=print) -> dict:
    """Make every line of the story that is not cached yet, in one Chatterbox session. Never raises:
    a failure is returned in the report and the edit falls back to edge-tts for those lines."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    lines = story_lines(story)
    todo = [ln for ln in lines if not line_path(cache_dir, ln["text"], ln["edge_voice"], settings, seed).exists()]
    report = {"engine": ENGINE, "settings": settings, "seed": seed, "lines": len(lines), "cached": len(lines) - len(todo),
              "made": 0, "error": None}
    if not todo:
        return report
    if not Path(python).exists():
        report["error"] = f"no voice venv at {python}"
        return report
    t0 = time.time()
    try:
        job = {"device": "auto", "lines": [{"text": ln["text"], "sample": str(sample_for(ln["edge_voice"], cache_dir)),
                                            "out": str(line_path(cache_dir, ln["text"], ln["edge_voice"], settings, seed)),
                                            "seed": seed, **settings} for ln in todo]}
        job_path = cache_dir / "chatterbox_job.json"
        job_path.write_text(json.dumps(job, indent=2))
        out = run([str(python), str(RUNNER), str(job_path)], capture_output=True, text=True)
        if out.returncode != 0:
            raise RuntimeError((out.stderr or out.stdout)[-1500:])
        done = json.loads((cache_dir / "chatterbox_job.result.json").read_text())
        report.update(made=len(done["lines"]), device=done.get("device"), load_s=done.get("load_s"))
    except Exception as e:                       # the film is still made, on the edge voices
        report["error"] = f"{type(e).__name__}: {e}"[:600]
        log(f"expressive voice failed, using edge-tts for {len(todo)} lines: {report['error'][:200]}")
    report["seconds"] = round(time.time() - t0, 1)
    return report


def synth_for(settings: dict = TAKE_B, seed: int = SEED, fallback=voice.synthesize_line):
    """A drop-in for voice.synthesize_line (make_film's synth=): a Chatterbox line if one was made,
    else the fallback engine."""
    def synth(text: str, voice_name: str, cache_dir: Path, *, gender: str | None = None, offline: bool = False,
              **kw) -> voice.LineAudio:
        p = line_path(cache_dir, text, voice_name, settings, seed)
        if p.exists():
            return voice.LineAudio(p, ENGINE, f"{ENGINE} as {voice.resolve_voice(voice_name)}")
        return fallback(text, voice_name, cache_dir, gender=gender, offline=offline, **kw)
    return synth
