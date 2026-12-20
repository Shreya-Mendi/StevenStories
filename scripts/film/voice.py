"""
Voice-over: each dialogue line in its character's own voice.

Engine: edge-tts (Microsoft's free neural voices, so the line's text leaves the machine), with the
fully offline fallback Reader uses (context/reader/tts.py): macOS `say`. The fallback voice is picked
from the edge voice's description (gender, age, accent) so an offline film still tells the characters
apart. Every synthesized line is cached by (engine, voice, rate, pitch, text), so a re-cut never
calls the service again.

Measuring a line. edge-tts pads each file with silence, so the file length is not the spoken length.
The spoken length is measured on the decoded audio: RMS in 10 ms frames, and speech runs from the first
to the last frame within FLOOR_DB of the loudest frame (plus a 20 ms guard on each side). The cut
places the trimmed speech, so the lead-in before a line is exactly what timeline.py says.

Level. Each trimmed line is set to LINE_RMS_DB active speech level, so a quiet voice and a loud one (or
an edge voice next to a `say` fallback) sit at the same level in the mix. Active level is the RMS over the
10 ms frames within FLOOR_DB of the loudest, the idea behind ITU-T P.56: plain RMS over a line like
"Don't. Absolutely not." counts the pause between the two sentences and reads ~2 dB too quiet (2.05 and
2.17 dB on round-one's two lines with a pause, 2026-12-19). Peaks above LINE_PEAK_DB are then caught by
a 5 ms lookahead peak limiter instead of turning the whole line down: those two lines peak ~21 dB over
their active level, so a plain peak cap at LINE_PEAK_DB would have left them ~2.7 dB under the rest.

Voice list check. `python -m scripts.film.voice --check-voices` runs `edge-tts --list-voices` (the
only call this module makes besides synthesis), compares interview.VOICES with the live English
voices and writes data/outputs/film_voice_check.json. Names Microsoft has retired map to the nearest
live voice of the same gender and accent through RETIRED_VOICES, so older stories still play.
"""

import argparse
import asyncio
import hashlib
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
SR = 48000
EDGE_RATE = "+0%"
EDGE_PITCH = "+0Hz"
FLOOR_DB = -35.0
GUARD_S = 0.02
LINE_RMS_DB = -20.0
LINE_PEAK_DB = -2.0

# Checked against `edge-tts --list-voices` on 2026-12-19 (data/outputs/film_voice_check.json): these
# five were in interview.VOICES but are no longer served. Each maps to the live voice nearest in
# gender and accent.
RETIRED_VOICES = {
    "en-GB-SoniaNeural": "en-GB-HollieNeural",
    "en-GB-LibbyNeural": "en-GB-HollieNeural",
    "en-GB-RyanNeural": "en-GB-OliverNeural",
    "en-GB-ThomasNeural": "en-GB-OliverNeural",
    "en-AU-WilliamNeural": "en-AU-WilliamMultilingualNeural",
}

# Offline fallback: macOS `say` voices that ship with the system (Eloquence and classic voices).
_SAY_BY_ACCENT = {
    ("female", "British"): "Shelley (English (UK))", ("male", "British"): "Daniel",
    ("female", "Australian"): "Karen", ("female", "Irish"): "Moira",
    ("female", "Indian"): "Tara", ("male", "Indian"): "Rishi",
}
_SAY_DEFAULT = {"female": "Samantha", "male": "Reed (English (US))"}
_SAY_OLDER = {"female": "Grandma (English (US))", "male": "Grandpa (English (US))"}
_SAY_CHILD = {"female": "Flo (English (US))", "male": "Junior"}


@dataclass
class LineAudio:
    path: Path
    engine: str        # "edge-tts" or "say"
    voice: str         # the voice actually used


def resolve_voice(name: str) -> str:
    """A story's voice name -> a voice edge-tts still serves."""
    return RETIRED_VOICES.get(name, name)


def _describe(edge_voice: str, gender: str | None) -> str:
    from scripts.story.interview import VOICES
    desc = VOICES.get(edge_voice, "")
    if not desc and gender:
        desc = gender
    return desc.lower()


def say_voice_for(edge_voice: str, gender: str | None = None) -> str:
    """The macOS `say` voice standing in for an edge voice when the service is unreachable."""
    desc = _describe(edge_voice, gender)
    sex = "female" if ("female" in desc or "girl" in desc or (gender or "").lower() == "female") else "male"
    if "child" in desc or "girl" in desc or "boy" in desc:
        return _SAY_CHILD[sex]
    if "older" in desc:
        return _SAY_OLDER[sex]
    accent = "British" if ("british" in desc or "en-gb" in edge_voice.lower()) else \
        "Australian" if ("australian" in desc or "en-au" in edge_voice.lower()) else \
        "Irish" if ("irish" in desc or "en-ie" in edge_voice.lower()) else \
        "Indian" if ("indian" in desc or "en-in" in edge_voice.lower()) else "American"
    return _SAY_BY_ACCENT.get((sex, accent), _SAY_DEFAULT[sex])


@lru_cache(maxsize=1)
def installed_say_voices() -> frozenset[str]:
    try:
        out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return frozenset()
    return frozenset(line.split("  ")[0].strip() for line in out.splitlines() if line.strip())


# --- engines ---------------------------------------------------------------------------------

def edge_synthesize(text: str, voice: str, out_path: Path, *, rate: str = EDGE_RATE,
                    pitch: str = EDGE_PITCH) -> None:
    import edge_tts

    async def run():
        await edge_tts.Communicate(text, voice=voice, rate=rate, pitch=pitch).save(str(out_path))

    asyncio.run(run())
    if not out_path.exists() or out_path.stat().st_size < 1000:
        raise RuntimeError(f"edge-tts produced no audio for voice {voice}")


def say_synthesize(text: str, say_voice: str, out_path: Path) -> None:
    voices = installed_say_voices()
    args = ["say", "-v", say_voice] if (not voices or say_voice in voices) else ["say"]
    with tempfile.TemporaryDirectory() as td:
        txt = Path(td) / "line.txt"
        txt.write_text(text, encoding="utf-8")
        subprocess.run([*args, "-f", str(txt), "-o", str(out_path)], check=True, capture_output=True)


def _key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:20]


def synthesize_line(text: str, voice: str, cache_dir: Path, *, gender: str | None = None,
                    rate: str = EDGE_RATE, pitch: str = EDGE_PITCH, offline: bool = False) -> LineAudio:
    """One line -> an audio file, cached. edge-tts first; macOS `say` if offline or if edge fails."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    edge_voice = resolve_voice(voice)
    edge_path = cache_dir / f"edge_{_key('edge', edge_voice, rate, pitch, text)}.mp3"
    if edge_path.exists():
        return LineAudio(edge_path, "edge-tts", edge_voice)
    if not offline:
        try:
            tmp = edge_path.with_suffix(".partial.mp3")
            edge_synthesize(text, edge_voice, tmp, rate=rate, pitch=pitch)
            tmp.replace(edge_path)
            return LineAudio(edge_path, "edge-tts", edge_voice)
        except Exception:
            edge_path.with_suffix(".partial.mp3").unlink(missing_ok=True)
    say_voice = say_voice_for(edge_voice, gender)
    say_path = cache_dir / f"say_{_key('say', say_voice, text)}.aiff"
    if not say_path.exists():
        tmp = say_path.with_suffix(".partial.aiff")
        say_synthesize(text, say_voice, tmp)
        tmp.replace(say_path)
    return LineAudio(say_path, "say", say_voice)


# --- measuring and levelling ------------------------------------------------------------------

def decode(path: Path, sr: int = SR) -> np.ndarray:
    """Any audio file -> mono float samples at sr, decoded by ffmpeg."""
    out = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).astype(np.float64)


def db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-12)))


def frame_rms(x: np.ndarray, sr: int, frame_s: float = 0.01) -> np.ndarray:
    k = max(1, int(sr * frame_s))
    n = len(x) // k
    if n == 0:
        return np.array([np.sqrt(np.mean(x ** 2))]) if len(x) else np.zeros(1)
    return np.sqrt(np.mean(x[: n * k].reshape(n, k) ** 2, axis=1))


def speech_bounds(x: np.ndarray, sr: int, floor_db: float = FLOOR_DB, guard_s: float = GUARD_S) -> tuple[int, int]:
    """Sample range [i0, i1) from the first to the last 10 ms frame within floor_db of the loudest."""
    k = max(1, int(sr * 0.01))
    r = frame_rms(x, sr)
    if r.max() <= 0:
        return 0, 0
    on = np.flatnonzero(r >= r.max() * 10 ** (floor_db / 20))
    g = int(guard_s * sr)
    return max(0, on[0] * k - g), min(len(x), (on[-1] + 1) * k + g)


def active_rms(x: np.ndarray, sr: int = SR, floor_db: float = FLOOR_DB) -> float:
    """RMS over the 10 ms frames within floor_db of the loudest frame (pauses left out)."""
    if not len(x):
        return 0.0
    r = frame_rms(x, sr)
    if r.max() <= 0:
        return 0.0
    on = r >= r.max() * 10 ** (floor_db / 20)
    return float(np.sqrt(np.mean(r[on] ** 2)))


def limit(x: np.ndarray, sr: int = SR, ceiling_db: float = LINE_PEAK_DB, window_s: float = 0.005) -> np.ndarray:
    """Lookahead peak limiter: the gain needed at each peak is held for +-window_s around it, then smoothed
    over window_s, so the gain is already down when the peak arrives and never overshoots the ceiling."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    if not len(x):
        return x
    c = 10 ** (ceiling_db / 20)
    w = max(1, int(window_s * sr))
    hold = maximum_filter1d(np.abs(x), size=2 * w + 1)
    g = uniform_filter1d(np.minimum(1.0, c / np.maximum(hold, 1e-12)), size=w)
    return x * g


def level(x: np.ndarray, rms_db: float = LINE_RMS_DB, peak_db: float = LINE_PEAK_DB, sr: int = SR) -> np.ndarray:
    """Active speech level to rms_db, then peaks limited to peak_db."""
    rms = active_rms(x, sr)
    if rms <= 0:
        return x
    return limit(x * (10 ** (rms_db / 20) / rms), sr, peak_db)


@dataclass
class SpokenLine:
    audio: np.ndarray      # trimmed and levelled, mono at sr
    file_s: float          # length of the synthesized file
    spoken_s: float        # measured speech length
    engine: str
    voice: str
    path: Path


def prepare_line(line_audio: LineAudio, sr: int = SR) -> SpokenLine:
    x = decode(line_audio.path, sr)
    i0, i1 = speech_bounds(x, sr)
    speech = level(x[i0:i1], sr=sr)
    return SpokenLine(speech, len(x) / sr, len(speech) / sr, line_audio.engine, line_audio.voice, line_audio.path)


# --- the voice list check -------------------------------------------------------------------------

def live_voices() -> list[dict]:
    """Rows of `edge-tts --list-voices` (network)."""
    beside = Path(sys.executable).with_name("edge-tts")   # the venv's edge-tts, even if the venv is not active
    exe = str(beside) if beside.exists() else "edge-tts"
    out = subprocess.run([exe, "--list-voices"], capture_output=True, text=True, check=True).stdout
    return parse_voice_list(out)


def parse_voice_list(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0] in ("Name",) or set(parts[0]) == {"-"}:
            continue
        if len(parts) >= 2 and "-" in parts[0] and parts[0].endswith("Neural"):
            rows.append({"name": parts[0], "gender": parts[1]})
    return rows


def check_voices() -> Path:
    from scripts.story import interview
    from src.almighty.runlog import save_results
    t0 = time.time()
    rows = live_voices()
    live = {r["name"] for r in rows}
    english = sorted(r["name"] for r in rows if r["name"].startswith("en-"))
    listed = list(interview.VOICES)
    missing = [v for v in listed if v not in live]
    return save_results(
        "film_voice_check", stage="film", model="edge-tts --list-voices", split="live voice list",
        n={"live_voices": len(rows), "live_english": len(english), "interview_voices": len(listed)},
        metrics={"interview_voices_missing": len(missing),
                 "retired_names_absent_from_live": sum(v not in live for v in RETIRED_VOICES),
                 "retired_replacements_live": sum(v in live for v in RETIRED_VOICES.values())},
        code_files=[Path(__file__), Path(interview.__file__)], seconds=time.time() - t0,
        extra={"missing": missing, "retired_map": RETIRED_VOICES, "live_english": english})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--check-voices", action="store_true", help="compare interview.VOICES with the live list")
    args = ap.parse_args()
    if args.check_voices:
        print(check_voices())
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
