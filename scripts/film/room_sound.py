"""
Where a sound is heard from: in the room, down a phone line, or as one sharp moment.

A synthesized line is bone dry, as if spoken into the microphone in an empty box, so it never sits in the picture. `in_room`
convolves it with a short made-up room response (noise under an exponential decay, the standard simple model of a reverb tail):
a small room with tatami and paper screens is soft, so the tail is short and has little treble. `on_phone` keeps only the band a
telephone carries, 300 to 3400 Hz, with a little saturation. `rain` and `air` are the long quiet sounds under a scene, and `under`
lays one of them beneath the shots at each shot's own level, unbroken across the cuts. Plain numpy and scipy, no model.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from scripts.film.voice import SR

ROOM_DECAY_S = 0.38          # time for the tail to fall 60 dB
ROOM_WET_DB = -13.0          # energy of the tail against the energy of the voice
PHONE_BAND = (300.0, 3400.0)
RING_HZ, RING_BEAT_HZ = 400.0, 16.0      # the Japanese ringback tone: 400 Hz pulsing at 16 Hz, 1 s on, 2 s off


def _band(x: np.ndarray, sr: int, low: float | None = None, high: float | None = None, order: int = 4) -> np.ndarray:
    for edge, kind in ((low, "highpass"), (high, "lowpass")):
        if edge:
            x = sosfilt(butter(order, edge, kind, fs=sr, output="sos"), x)
    return x


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def room_response(sr: int = SR, decay_s: float = ROOM_DECAY_S, seed: int = 3) -> np.ndarray:
    """The tail alone (no direct sound), unit energy, starting 9 ms after the voice."""
    t = np.arange(int(1.3 * decay_s * sr)) / sr
    tail = np.random.default_rng(seed).standard_normal(len(t)) * 10 ** (-3 * t / decay_s)
    tail = _band(tail, sr, 180, 4200, order=2)
    return np.concatenate([np.zeros(int(0.009 * sr)), tail / np.sqrt(np.sum(tail ** 2))])


def in_room(x: np.ndarray, sr: int = SR, wet_db: float = ROOM_WET_DB, decay_s: float = ROOM_DECAY_S) -> np.ndarray:
    """The voice, unchanged, with the room's tail added after it (so the result is a little longer)."""
    wet = fftconvolve(x, room_response(sr, decay_s))
    energy = np.sum(wet ** 2)
    out = wet * (np.sqrt(np.sum(np.square(x)) / energy) * 10 ** (wet_db / 20) if energy > 0 else 0.0)
    out[: len(x)] += x
    return out


def on_phone(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """The voice as the earpiece plays it, at the loudness it came in with."""
    y = _band(np.asarray(x, dtype=np.float64), sr, *PHONE_BAND)
    level = _rms(y)
    if level == 0:
        return y
    y = _band(np.tanh(1.6 * y / (4 * level)), sr, *PHONE_BAND, order=2)
    return y * (_rms(x) / _rms(y))


def ringing(seconds: float, sr: int = SR, rms_db: float = -33.0) -> np.ndarray:
    """The tone a caller in Japan hears while it rings."""
    t = np.arange(int(seconds * sr)) / sr
    tone = np.sin(2 * np.pi * RING_HZ * t) * (0.6 + 0.4 * np.sin(2 * np.pi * RING_BEAT_HZ * t))
    gate = np.clip(np.minimum((t % 3.0) / 0.02, (1.0 - t % 3.0) / 0.02), 0, 1)
    on = tone * gate
    return on * 10 ** (rms_db / 20) / max(_rms(on[gate > 0]), 1e-9)


def snip(sr: int = SR, peak_db: float = -9.0, seed: int = 5) -> np.ndarray:
    """Scissors closing on a thread: two bright metal ticks 45 ms apart, the second one the cut."""
    rng, out = np.random.default_rng(seed), np.zeros(int(0.32 * sr))
    for at, gain, decay in ((0.0, 0.45, 0.010), (0.045, 1.0, 0.016)):
        t = np.arange(int(0.2 * sr)) / sr
        hiss = _band(rng.standard_normal(len(t)), sr, 2500, 11000, order=2) * np.exp(-t / decay)
        ring = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t / d) for f, a, d in ((3150, .5, .03), (4720, .35, .022), (6900, .2, .014)))
        i = int(at * sr)
        out[i: i + len(t)] += gain * (hiss / np.abs(hiss).max() + 0.5 * ring)
    return out / np.abs(out).max() * 10 ** (peak_db / 20)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / max(_rms(x), 1e-12)


def rain(seconds: float, sr: int = SR, seed: int = 11) -> np.ndarray:
    """Steady rain on a window, unit RMS: a soft wash that drifts slowly, with small drops ticking on the glass."""
    rng, n = np.random.default_rng(seed), int(round(seconds * sr))
    wash = _unit(_band(rng.standard_normal(n), sr, 300, 4500, order=2))
    drift = np.interp(np.arange(n) / sr, np.arange(int(seconds) + 2), rng.uniform(-1.5, 1.5, int(seconds) + 2))
    drops, t = np.zeros(n + sr), np.arange(int(0.05 * sr)) / sr
    for at in np.cumsum(rng.exponential(1 / 16, int(24 * seconds) + 8)):           # about 16 drops a second
        if at < seconds:
            hz, decay, gain = rng.uniform(900, 3200), rng.uniform(0.003, 0.010), rng.lognormal(0, 0.6)
            i = int(at * sr)
            drops[i: i + len(t)] += gain * np.sin(2 * np.pi * hz * t) * np.exp(-t / decay)
    return _unit(wash * 10 ** (drift / 20) + 0.5 * _unit(drops[:n]))


def air(seconds: float, sr: int = SR, seed: int = 12) -> np.ndarray:
    """A quiet room with the window open, unit RMS: low soft noise that swells and settles."""
    rng, n = np.random.default_rng(seed), int(round(seconds * sr))
    swell = np.interp(np.arange(n) / sr, np.arange(int(seconds) + 2), rng.uniform(-3, 3, int(seconds) + 2))
    return _unit(_band(rng.standard_normal(n), sr, 90, 800, order=2) * 10 ** (swell / 20))


def under(sound: np.ndarray, spans: dict[str, tuple[float, float]], levels_db: dict[str, float], sr: int = SR,
          lead_s: float = 0.0, move_s: float = 0.25, out_s: float = 0.8) -> np.ndarray:
    """`sound` (unit RMS, as long as the film) at each shot's level in dBFS, silent under shots with no level. It fades in
    over the lead_s before its first shot, moves between levels over move_s, and takes out_s to die away."""
    gain, t = np.zeros(len(sound)), np.arange(len(sound)) / sr
    for shot_id, (start, end) in spans.items():
        if shot_id in levels_db:
            first = not np.any(gain)
            gain[(t >= (start - lead_s if first else start)) & (t < end)] = 10 ** (levels_db[shot_id] / 20)
    edges = np.concatenate([[0.0], np.cumsum(gain)])
    half = max(1, int(move_s * sr / 2))
    lo, hi = np.clip(np.arange(len(gain)) - half, 0, len(gain)), np.clip(np.arange(len(gain)) + half, 0, len(gain))
    smooth = (edges[hi] - edges[lo]) / np.maximum(hi - lo, 1)
    on = np.flatnonzero(gain)
    if len(on) and on[-1] + 1 < len(gain):                           # after the last shot with this sound: a slow end
        k = on[-1] + 1
        tail = gain[on[-1]] * np.clip(1 - np.arange(len(gain) - k) / (out_s * sr), 0, 1) ** 2
        smooth[k:] = np.maximum(tail, 0)
        smooth[max(0, k - half): k] = gain[on[-1]]
    if len(on):
        smooth *= np.clip((np.arange(len(gain)) - on[0]) / (max(lead_s, move_s) * sr), 0, 1)
    return sound * smooth
