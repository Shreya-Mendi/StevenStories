"""
The score: music generated in numpy, no samples and no third-party music, then ducked under the voice.

Attribution: ported from Shreya's SCAI 2027 film "The Questions Nobody Asked"
(~/LAW/scai-2027/art/gen_audio5.py, 2026-12-15): the same instruments (ukulele-style plucked strums
from six decaying harmonics, a sine bass with a fifth, a shaker and finger snaps from differenced
noise, a pitch-swept kick, a whistled hook with vibrato) and the same tanh soft-saturation master.
What changed in the port: the fixed SCAI timeline became arguments (length in seconds, mood, tempo,
a level per section, hook times), the beat grid runs unbroken across sections so a level change never
restarts the bar, and the output stays a mono float bus so the edit can duck and mix it.

Moods (tempo can be overridden):
  upbeat  104 bpm, C G Am F, full strum pattern, kick + snap + shaker (the SCAI film's groove)
  gentle   84 bpm, Am F C G, sparser strum, shaker only, for quiet scenes

Ducking (sidechain-style, done offline). A sidechain compressor turns the music down while the voice
is present. Here the voice track is the key signal:
  1. voice RMS in 5 ms hops; a hop is "voice" when it is above VOICE_GATE_DB
  2. hold: each voiced hop keeps the duck on for HOLD_S after it, so the music does not pump back up
     in the short pauses between words
  3. lookahead: the duck starts LOOKAHEAD_S before the voice, which a live compressor cannot do but an
     offline mix can, so the first syllable is never masked
  4. target gain is -DUCK_DB while voiced and 0 dB otherwise, smoothed by a one-pole filter with
     ATTACK_S going down and RELEASE_S coming back up (time constants in seconds)
The music bus is set so its unducked RMS sits MUSIC_UNDER_VOICE_DB under a line's RMS; with the duck the
voice sits roughly MUSIC_UNDER_VOICE_DB + DUCK_DB above the music while someone speaks.
"""

import numpy as np

SR = 48000

DUCK_DB = 10.0
VOICE_GATE_DB = -45.0
HOLD_S = 0.30
LOOKAHEAD_S = 0.15
ATTACK_S = 0.05
RELEASE_S = 0.40
HOP_S = 0.005
MUSIC_UNDER_VOICE_DB = 4.0

MOODS = {
    "upbeat": {
        "bpm": 104,
        "chords": [(48, [60, 64, 67]), (43, [59, 62, 67]), (45, [60, 64, 69]), (41, [60, 65, 69])],  # C G Am F
        "strum": [1, 0, 1, 1, 0, 1, 1, 1],   # eighth notes
        "kick_snap": True, "shaker": True,
    },
    "gentle": {
        "bpm": 84,
        "chords": [(45, [57, 60, 64]), (41, [57, 60, 65]), (48, [55, 60, 64]), (43, [55, 59, 62])],  # Am F C G
        "strum": [1, 0, 0, 1, 0, 0, 1, 0],
        "kick_snap": False, "shaker": True,
    },
}

HOOK = [(72, 1), (74, .5), (76, 1.5), (79, 1), (76, 1), (74, 2), (None, 1)]   # (midi note, beats)


def midi(n: float) -> float:
    return 440.0 * 2 ** ((n - 69) / 12)


class _Synth:
    """The SCAI instruments, writing into one buffer."""

    def __init__(self, seconds: float, sr: int, seed: int):
        self.sr = sr
        self.buf = np.zeros(int(round(seconds * sr)) + 2 * sr)
        self.rng = np.random.default_rng(seed)

    def put(self, sig: np.ndarray, at: float, gain: float = 1.0):
        i = int(at * self.sr)
        j = min(len(self.buf), i + len(sig))
        if 0 <= i < len(self.buf):
            self.buf[i:j] += sig[: j - i] * gain

    def _t(self, dur: float) -> np.ndarray:
        return np.arange(int(dur * self.sr)) / self.sr

    def pluck(self, n, dur=0.6, vol=0.1):
        t = self._t(dur); f = midi(n)
        w = sum((1 / h) * np.sin(2 * np.pi * f * h * t) * np.exp(-t * (3 + 2.5 * h)) for h in range(1, 7))
        return w * np.minimum(1, t / 0.002) * vol

    def bass(self, n, dur, vol=0.16):
        t = self._t(dur)
        w = np.sin(2 * np.pi * midi(n) * t) + 0.25 * np.sin(4 * np.pi * midi(n) * t)
        return w * np.minimum(1, t / 0.01) * np.exp(-t * 1.8) * vol

    def shaker(self, vol=0.025):
        k = int(0.06 * self.sr)
        w = np.diff(self.rng.uniform(-1, 1, k + 1))
        return w * np.exp(-np.arange(k) / (0.015 * self.sr)) * vol

    def snap(self, vol=0.09):
        k = int(0.09 * self.sr); t = np.arange(k) / self.sr
        w = np.diff(self.rng.uniform(-1, 1, k + 1)) * np.exp(-t / 0.012) \
            + 0.4 * np.sin(2 * np.pi * 1900 * t) * np.exp(-t / 0.01)
        return w * vol

    def kick(self, vol=0.22):
        t = self._t(0.18)
        return np.sin(2 * np.pi * (110 - 260 * t) * t) * np.exp(-t / 0.05) * vol

    def whistle(self, n, dur, vol=0.07):
        t = self._t(dur)
        w = np.sin(2 * np.pi * midi(n) * t + 0.004 * midi(n) * np.sin(2 * np.pi * 5.5 * t) / 5.5)
        env = np.minimum(1, t / 0.03) * np.minimum(1, (t[-1] - t) / 0.05 + 0.001)
        return w * env * vol


def hook_seconds(mood: str = "upbeat", bpm: float | None = None) -> float:
    """How long the whistled hook sounds (its last step is a rest)."""
    beats = sum(b for _, b in HOOK) - (HOOK[-1][1] if HOOK[-1][0] is None else 0)
    return beats * 60.0 / (bpm or MOODS[mood]["bpm"])


def _level_at(sections, t: float) -> tuple[float, bool]:
    for a, b, lvl, drums in sections:
        if a <= t < b:
            return lvl, drums
    return 0.0, False


def score(seconds: float, *, mood: str = "upbeat", bpm: float | None = None,
          sections: list[tuple[float, float, float, bool]] | None = None,
          hooks: list[float] = (), seed: int = 5, sr: int = SR) -> np.ndarray:
    """A music bus of exactly round(seconds * sr) samples, mono float, peak normalized to 1.

    sections: (start_s, end_s, level, drums) spans; the groove plays at that level (0 = silent) and with or
    without percussion. Default: the whole length at level 1 with the mood's drums. hooks: start times of
    the whistled hook. Deterministic for a given seed.
    """
    if mood not in MOODS:
        raise ValueError(f"unknown mood {mood!r}; expected one of {sorted(MOODS)}")
    m = MOODS[mood]
    beat = 60.0 / (bpm or m["bpm"])
    bar = 4 * beat
    sections = sections or [(0.0, seconds, 1.0, True)]
    s = _Synth(seconds, sr, seed)

    t, k = 0.0, 0
    while t < seconds - 0.05:
        root, notes = m["chords"][k % len(m["chords"])]
        lvl, drums = _level_at(sections, t)
        if lvl > 0:
            s.put(s.bass(root, beat * 1.6), t, lvl)
            s.put(s.bass(root + 7, beat * 1.2), t + 2 * beat, lvl * 0.8)
        for e, hit in enumerate(m["strum"]):
            at = t + e * beat / 2
            if at >= seconds:
                break
            le, de = _level_at(sections, at)
            if le <= 0:
                continue
            if hit:
                for i, n in enumerate(notes if e % 2 == 0 else notes[::-1]):
                    s.put(s.pluck(n, 0.5, 0.07 if e % 2 == 0 else 0.05), at + i * 0.012, le)
            if de and m["shaker"]:
                s.put(s.shaker(), at, le)
        if m["kick_snap"]:
            for q in range(4):
                at = t + q * beat
                lq, dq = _level_at(sections, at)
                if at < seconds and lq > 0 and dq:
                    s.put(s.kick() if q % 2 == 0 else s.snap(), at, lq)
        t += bar
        k += 1

    for h in hooks:
        tt = h
        for n, beats in HOOK:
            if n is not None:
                s.put(s.whistle(n, beats * beat * 0.95, 0.07), tt)
            tt += beats * beat

    out = s.buf[: int(round(seconds * sr))]
    out = np.tanh(out * 1.4) / np.tanh(1.4)          # the SCAI master's soft saturation
    peak = np.max(np.abs(out)) if len(out) else 0.0
    return out / peak if peak > 0 else out


def fade(x: np.ndarray, sr: int, in_s: float = 0.05, out_s: float = 1.5) -> np.ndarray:
    y = x.copy()
    a, b = min(len(y), int(in_s * sr)), min(len(y), int(out_s * sr))
    if a:
        y[:a] *= np.linspace(0, 1, a)
    if b:
        y[len(y) - b:] *= np.linspace(1, 0, b)
    return y


def duck_gain(voice: np.ndarray, sr: int = SR, *, depth_db: float = DUCK_DB, gate_db: float = VOICE_GATE_DB,
              hold_s: float = HOLD_S, lookahead_s: float = LOOKAHEAD_S, attack_s: float = ATTACK_S,
              release_s: float = RELEASE_S, hop_s: float = HOP_S) -> np.ndarray:
    """Per-sample linear gain for the music bus, from the voice track (see the module docstring)."""
    hop = max(1, int(hop_s * sr))
    n_hops = int(np.ceil(len(voice) / hop))
    padded = np.zeros(n_hops * hop)
    padded[: len(voice)] = voice
    rms = np.sqrt(np.mean(padded.reshape(n_hops, hop) ** 2, axis=1))
    active = rms > 10 ** (gate_db / 20)

    # hold extends each voiced hop forward, lookahead extends it backward
    fwd, back = int(round(hold_s / hop_s)), int(round(lookahead_s / hop_s))
    idx = np.flatnonzero(active)
    keyed = np.zeros(n_hops, dtype=np.int64)
    if len(idx):
        np.add.at(keyed, np.clip(idx - back, 0, n_hops - 1), 1)
        stop = np.clip(idx + fwd + 1, 0, n_hops)
        np.add.at(keyed, stop[stop < n_hops], -1)
    on = np.cumsum(keyed) > 0

    target = np.where(on, -depth_db, 0.0)
    a_down, a_up = np.exp(-hop_s / attack_s), np.exp(-hop_s / release_s)
    g = np.empty(n_hops)
    cur = 0.0
    for i, tg in enumerate(target):
        c = a_down if tg < cur else a_up
        cur = c * cur + (1 - c) * tg
        g[i] = cur
    centers = (np.arange(n_hops) + 0.5) * hop
    gain_db = np.interp(np.arange(len(voice)), centers, g)
    return 10 ** (gain_db / 20)
