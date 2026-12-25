"""
The edit: a story JSON plus one picture per shot -> the finished scene MP4 (H.264 + AAC).

Order of work:
  1. voice every line (voice.py), measure its spoken length
  2. lay out the film on one frame clock (timeline.py): opening card, the shots at their planned
     durations, closing card; place every line; list the overruns
  3. render the two reel cards (reel.py, cached)
  4. mix: voice track, the score (music.py) at card level under the cards and scene level under the
     shots, ducked under the voice, then one peak check for the whole mix
  5. stream every frame into one ffmpeg process with the mix, so there is exactly one lossy encode

Pictures. A shot's picture is either a clip (any video file) or a still (an image file, a PIL image or
an RGB array). A still becomes a clip with the naive animate tier, Ken Burns, using the shot's
camera_move (scripts/animate/ken_burns.py), rendered frame by frame so a long shot never sits in memory.
A clip is scaled to cover the frame and center-cropped, resampled to the film's fps, then conformed to
the shot's duration:
  - longer than the shot: trimmed from the end (the first frame is the planned still, keep it)
  - shorter by at most MAX_STRETCH: slowed to fit (a 20% slow-down is hard to see)
  - shorter than that: played at speed, then the last frame holds (a freeze, the editor's usual patch)
Each conform is reported, so a clip that needed a freeze is visible in the results.

The slate (animatics only) burns the shot id, size and move in the top-left corner and the beat as a
caption, so a viewer can follow the story before any stills exist.

    python -m scripts.film.edit --story stories/<slug>/story.json --pictures <folder> --out <film>.mp4
A shot without a clip or still in the folder gets a paper card, so the film is always made.
"""

import json
import shutil
import subprocess
import textwrap
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.animate.ken_burns import DEFAULT_TRAVEL, DEFAULT_ZOOM, crop_windows, prepare_still, render_window
from scripts.film import music, reel, timeline, voice
from scripts.film import title as title_over

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
MAX_STRETCH = 1.25
ESTIMATE_WPS = 2.5      # the shot plan's speaking-rate estimate (scripts/story/shot_plan.WORDS_PER_SECOND)
SLATE_FONT = "/System/Library/Fonts/Supplemental/AmericanTypewriter.ttc"
CARD_PAPER, CARD_RULE, CARD_MARGIN, INK = (248, 239, 192), (158, 195, 223), (217, 83, 79), (42, 42, 42)
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


@dataclass
class FilmConfig:
    fps: int = 24
    size: tuple[int, int] = (1280, 720)
    open_s: float = 4.5
    close_s: float = 5.0
    card_dissolve_s: float = 0.5        # reel card <-> film
    shot_dissolve_s: float = 0.5        # only for shots marked transition_in = "dissolve"
    mood: str = "upbeat"
    bpm: float | None = None
    card_level: float = 0.9             # music level under the cards (the SCAI film used 0.9 for its reel)
    scene_level: float = 0.55           # and under the story (the SCAI film used 0.55 under its stories)
    music_seed: int = 5
    lead_in_s: float = timeline.LEAD_IN_S
    line_gap_s: float = timeline.LINE_GAP_S
    line_at: dict = field(default_factory=dict)   # {shot id: seconds into the shot its first line starts}, else lead_in_s
    mix_peak_db: float = -1.0
    crf: int = 18
    slate: bool = False
    offline: bool = False               # skip edge-tts, use macOS `say`
    score_path: str | None = None       # a music file (the shoot's generated cue) in place of the code score
    effects_rms_db: float = -30.0       # each shot's sound effects, RMS over the shot (lines sit at -20)
    effects_max_boost_db: float = 6.0   # a near-silent effects track is room tone; never pump it up more than this
    duck_db: float = music.DUCK_DB      # how far the music dips under a line
    duck_release_s: float = music.RELEASE_S     # and how slowly it comes back
    effects_duck: float = 0.5           # effects dip under a line by this fraction of the music's duck, in dB
    kicker: str = "ALMIGHTY STEVEN PRESENTS"
    open_sub: str = ""
    close_title: str = "The End"
    close_credit: str = ""
    cards: bool = True                  # False: no reel cards, the film fades in from black and out to black
    fade_out_s: float | None = None     # the last picture into the closing card or black; default card_dissolve_s
    title_over: str = ""                # a shot id: the title is written over this shot (scripts/film/title.py)
    title_at_s: float = 0.5
    title_hold_s: float = 3.5


# --- pictures ------------------------------------------------------------------------------------

def is_video(picture) -> bool:
    return isinstance(picture, (str, Path)) and Path(picture).suffix.lower() in VIDEO_SUFFIXES


def probe_seconds(path: Path) -> float:
    out = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def conform_plan(src_s: float, shot_s: float, max_stretch: float = MAX_STRETCH) -> tuple[str, float]:
    """How a clip of src_s seconds fills a shot of shot_s seconds: (method, factor).

    trim (factor = kept fraction), exact, retime (factor = slow-down), hold (factor = seconds frozen).
    """
    if src_s <= 0:
        raise ValueError("clip has no duration")
    if abs(src_s - shot_s) < 1e-3:
        return "exact", 1.0
    if src_s > shot_s:
        return "trim", shot_s / src_s
    stretch = shot_s / src_s
    if stretch <= max_stretch:
        return "retime", stretch
    return "hold", shot_s - src_s


def _video_filter(size, fps, plan) -> str:
    w, h = size
    method, factor = plan
    pre = f"setpts=PTS*{factor:.6f}," if method == "retime" else ""
    post = f",tpad=stop_mode=clone:stop_duration={factor + 1:.3f}" if method == "hold" else ""
    return (f"{pre}fps={fps},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={w}:{h},setsar=1{post}")


def video_frames(path: Path, n: int, size: tuple[int, int], fps: float, plan=("trim", 1.0)):
    """Decode exactly n RGB frames at size and fps (the last frame repeats if the decoder comes up short)."""
    w, h = size
    proc = subprocess.Popen([FFMPEG, "-v", "error", "-i", str(path), "-vf", _video_filter(size, fps, plan),
                             "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                            stdout=subprocess.PIPE)
    nbytes, last, got = w * h * 3, None, 0
    try:
        while got < n:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            last = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
            got += 1
            yield last
    finally:
        proc.stdout.close()
        proc.wait()
    if last is None:
        raise RuntimeError(f"no frames decoded from {path}")
    for _ in range(n - got):
        yield last


def still_frames(picture, move: str, n: int, size: tuple[int, int]):
    """Ken Burns over a still, one frame at a time (same geometry as ken_burns.ken_burns_frames)."""
    img = Image.open(picture) if isinstance(picture, (str, Path)) else picture
    arr = prepare_still(img, size, DEFAULT_ZOOM)
    windows = crop_windows(move, n, (arr.shape[1], arr.shape[0]), size, zoom=DEFAULT_ZOOM, travel=DEFAULT_TRAVEL)
    for wdw in windows:
        yield render_window(arr, wdw, size)


def shot_source(picture, shot: dict, n: int, cfg: FilmConfig):
    """(frame iterator, info) for one shot."""
    if is_video(picture):
        src_s = probe_seconds(Path(picture))
        plan = conform_plan(src_s, n / cfg.fps)
        info = {"picture": "clip", "path": str(picture), "clip_s": round(src_s, 3), "conform": plan[0],
                "conform_factor": round(plan[1], 4)}
        return video_frames(Path(picture), n, cfg.size, cfg.fps, plan), info
    info = {"picture": "still", "path": str(picture) if isinstance(picture, (str, Path)) else "in memory",
            "conform": "ken_burns", "camera_move": shot["camera_move"]}
    return still_frames(picture, shot["camera_move"], n, cfg.size), info


# --- the slate ---------------------------------------------------------------------------------------

def _font(px: int):
    try:
        return ImageFont.truetype(SLATE_FONT, px)
    except OSError:
        return ImageFont.load_default(size=px)


def slate_overlay(shot: dict, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(rgb, alpha) float32 layers: shot tag top-left, beat caption at the bottom."""
    w, h = size
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    tag_font, cap_font = _font(max(10, int(h * 0.03))), _font(max(10, int(h * 0.032)))
    pad = int(h * 0.015)
    tag = f"{shot['id']}   {shot.get('scale', '')}   {shot.get('camera_move', '')}"
    tb = d.textbbox((0, 0), tag, font=tag_font)
    d.rectangle([pad, pad, pad * 3 + tb[2], pad * 3 + tb[3]], fill=(17, 17, 17, 170))
    d.text((pad * 2, pad * 2), tag, font=tag_font, fill=(251, 250, 246, 255))
    lines = textwrap.wrap(shot.get("beat", ""), width=max(20, int(w / (h * 0.0185))))[:3]
    if lines:
        lh = int(h * 0.045)
        top = h - pad * 2 - lh * len(lines)
        d.rectangle([0, top - pad, w, h], fill=(17, 17, 17, 150))
        for i, ln in enumerate(lines):
            lb = d.textbbox((0, 0), ln, font=cap_font)
            d.text(((w - lb[2]) // 2, top + i * lh), ln, font=cap_font, fill=(251, 250, 246, 255))
    arr = np.asarray(layer).astype(np.float32) / 255.0
    return arr[..., :3] * 255.0, arr[..., 3:4]


def shot_card(shot: dict, size: tuple[int, int]) -> Image.Image:
    """The picture of last resort: a lined-paper card (the SCAI film's notepad) with the shot's size and
    composition, for a shot with no clip, no still and no reference structure."""
    w, h = size
    im = Image.new("RGB", size, CARD_PAPER)
    d = ImageDraw.Draw(im)
    step = max(8, int(h * 0.05))
    for y in range(step, h, step):
        d.line([(0, y), (w, y)], fill=CARD_RULE, width=max(1, h // 400))
    d.line([(int(w * 0.06), 0), (int(w * 0.06), h)], fill=CARD_MARGIN, width=max(1, h // 300))
    big, small = _font(int(h * 0.08)), _font(int(h * 0.04))
    # text kept inside the middle 75%, so a 1.25x Ken Burns zoom never crops it
    d.text((int(w * 0.15), int(h * 0.2)), f"{shot.get('scale', '')}  {shot.get('angle', '')}".strip(), font=big,
           fill=INK)
    for i, ln in enumerate(textwrap.wrap(shot.get("composition", ""), width=42)[:5]):
        d.text((int(w * 0.15), int(h * 0.38) + i * int(h * 0.07)), ln, font=small, fill=INK)
    return im


def apply_overlay(frame: np.ndarray, overlay) -> np.ndarray:
    if overlay is None:
        return frame
    rgb, a = overlay
    return np.clip(frame.astype(np.float32) * (1 - a) + rgb * a + 0.5, 0, 255).astype(np.uint8)


# --- writing the picture ---------------------------------------------------------------------------

def stream_film(segs: list[timeline.Segment], sources: dict, write, overlays: dict | None = None) -> int:
    """Write every frame of the film in order, blending dissolves. sources[key] -> iterator of frames,
    overlays[key] -> an optional slate burned on after the blend (the outgoing shot's slate for the first
    half of a dissolve, the incoming one's for the second half, so two captions never mix).

    Returns the number of frames written (equals timeline.total_frames(segs)).
    """
    overlays = overlays or {}
    written, tail, prev = 0, [], None
    for i, seg in enumerate(segs):
        k_out = segs[i + 1].overlap_in if i + 1 < len(segs) else 0
        it = iter(sources[seg.key])
        ov = overlays.get(seg.key)
        for j in range(seg.overlap_in):
            alpha = (j + 1) / (seg.overlap_in + 1)
            b = next(it)
            mixed = np.clip(tail[j].astype(np.float32) * (1 - alpha) + b.astype(np.float32) * alpha + 0.5,
                            0, 255).astype(np.uint8)
            write(apply_overlay(mixed, ov if alpha >= 0.5 else overlays.get(prev)))
            written += 1
        tail = []
        for j in range(seg.frames - seg.overlap_in):
            f = next(it)
            if j >= seg.frames - seg.overlap_in - k_out:
                tail.append(f)
            else:
                write(apply_overlay(f, ov))
                written += 1
        prev = seg.key
    return written


# --- the mix -----------------------------------------------------------------------------------------------

def rms_db(x: np.ndarray) -> float:
    return voice.db(float(np.sqrt(np.mean(x ** 2)))) if len(x) else float("-inf")


def score_bed(path, total_s: float, open_end_s: float, close_start_s: float, cfg: FilmConfig, sr: int = voice.SR,
              ramp_s: float = 0.5) -> np.ndarray:
    """A music file as the film's bed: cut or padded to the film, louder under the cards than under the
    story (card_level / scene_level, the same balance the code score uses), with short ramps between."""
    x = voice.decode(Path(path), sr)
    n = int(round(total_s * sr))
    x = np.concatenate([x, np.zeros(max(0, n - len(x)))])[:n]
    r = max(0.01, min(ramp_s, open_end_s / 2, (close_start_s - open_end_s) / 2))
    t = np.arange(n) / sr
    env = np.interp(t, [0.0, open_end_s - r, open_end_s + r, close_start_s - r, close_start_s + r, total_s + 1.0],
                    [cfg.card_level, cfg.card_level, cfg.scene_level, cfg.scene_level, cfg.card_level, cfg.card_level])
    return x * env


def effects_track(effects, n: int, cfg: FilmConfig, sr: int = voice.SR) -> tuple[np.ndarray, list[dict]]:
    """effects = [(shot_id, start_s, held_s, audio)]: each shot's effects placed under its own picture,
    cut to the shot, levelled to cfg.effects_rms_db (boost capped) with short fades at the cuts."""
    fx, rows = np.zeros(n), []
    target = 10 ** (cfg.effects_rms_db / 20)
    for shot_id, start_s, held_s, audio in effects:
        a = np.asarray(audio, dtype=np.float64)[: int(round(held_s * sr))]
        rms = float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0
        if rms <= 0:
            rows.append({"shot_id": shot_id, "used": False, "reason": "silent"})
            continue
        g = min(target / rms, 10 ** (cfg.effects_max_boost_db / 20))
        a = music.fade(a * g, sr, in_s=0.03, out_s=0.12)
        i = int(round(start_s * sr))
        j = min(n, i + len(a))
        if i < n:
            fx[i:j] += a[: j - i]
        rows.append({"shot_id": shot_id, "used": True, "source_rms_dbfs": round(voice.db(rms), 2),
                     "gain_db": round(voice.db(g), 2)})
    return fx, rows


def build_mix(cues, lines, total_s: float, open_end_s: float, close_start_s: float, cfg: FilmConfig,
              sr: int = voice.SR, effects=(), spots=()) -> tuple[np.ndarray, dict]:
    """cues[i] and lines[i] are the same spoken line. spots = [(start_s, audio)]: single sounds placed by hand at their own
    level (a snip, a phone ringing). Returns (mono mix, level report)."""
    n = int(round(total_s * sr))
    vox = np.zeros(n)
    for cue, ln in zip(cues, lines):
        i = int(round(cue.start_s * sr))
        j = min(n, i + len(ln.audio))
        if i < n:
            vox[i:j] += ln.audio[: j - i]

    if cfg.score_path:
        bed = score_bed(cfg.score_path, total_s, open_end_s, close_start_s, cfg, sr)
    else:
        sections = [(0.0, open_end_s, cfg.card_level, True), (open_end_s, close_start_s, cfg.scene_level, True),
                    (close_start_s, total_s + 1, cfg.card_level, True)]
        # the whistled hook only where it fits: over the opening card before the first line can start, and
        # over the closing card before the film ends
        tune = music.hook_seconds(cfg.mood, cfg.bpm)
        hooks = [t for t, room in ((0.2, open_end_s + cfg.lead_in_s), (close_start_s + 0.4, total_s))
                 if t + tune <= room]
        bed = music.score(total_s, mood=cfg.mood, bpm=cfg.bpm, sections=sections, hooks=hooks,
                          seed=cfg.music_seed, sr=sr)
    scene = bed[int(open_end_s * sr): int(close_start_s * sr)]
    target = 10 ** ((voice.LINE_RMS_DB - music.MUSIC_UNDER_VOICE_DB) / 20)
    scene_rms = float(np.sqrt(np.mean(scene ** 2))) if len(scene) else 0.0
    bed = bed * (target / scene_rms if scene_rms > 0 else 1.0)
    gain = music.duck_gain(vox, sr, depth_db=cfg.duck_db, release_s=cfg.duck_release_s)
    ducked = music.fade(bed * gain, sr, in_s=0.05, out_s=1.5)
    fx, fx_rows = effects_track(effects, n, cfg, sr)
    for start_s, audio in spots:
        i = int(round(start_s * sr))
        j = min(n, i + len(audio))
        if i < n:
            fx[i:j] += audio[: j - i]
    mix = vox + ducked + fx * gain ** cfg.effects_duck
    peak = float(np.max(np.abs(mix))) if n else 0.0
    limit = 10 ** (cfg.mix_peak_db / 20)
    trim_db = 0.0
    if peak > limit:
        trim_db = voice.db(limit / peak)
        mix = mix * (limit / peak)

    voiced = gain < 10 ** (-(cfg.duck_db - 1.0) / 20)        # samples where the duck is within 1 dB of full depth
    report = {
        "line_rms_dbfs_target": voice.LINE_RMS_DB,
        "voice_active_rms_dbfs": round(voice.db(voice.active_rms(vox, sr)), 2) if np.any(vox) else None,
        "line_active_rms_dbfs": [round(voice.db(voice.active_rms(ln.audio, sr)), 2) for ln in lines],
        "music_scene_rms_dbfs_unducked": round(rms_db(bed[int(open_end_s * sr): int(close_start_s * sr)]), 2),
        "music_rms_dbfs_under_voice_before_duck": round(rms_db(bed[voiced]), 2) if voiced.any() else None,
        "music_rms_dbfs_under_voice_after_duck": round(rms_db((bed * gain)[voiced]), 2) if voiced.any() else None,
        "duck_depth_db_setting": cfg.duck_db,
        "duck_seconds_at_full_depth": round(float(voiced.sum()) / sr, 2),
        "mix_peak_dbfs_before_trim": round(voice.db(peak), 2) if peak > 0 else None,
        "mix_trim_db": round(trim_db, 2),
        "mix_rms_dbfs": round(rms_db(mix), 2),
        "music_source": "score file" if cfg.score_path else "code score",
        "effects": fx_rows,
    }
    if voiced.any():
        report["duck_achieved_db"] = round(report["music_rms_dbfs_under_voice_after_duck"]
                                           - report["music_rms_dbfs_under_voice_before_duck"], 2)
    return mix, report


def write_wav(x: np.ndarray, path: Path, sr: int = voice.SR) -> Path:
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.stack([pcm, pcm], 1).tobytes())
    return path


def probe(path: Path) -> dict:
    out = subprocess.run([FFPROBE, "-v", "error", "-show_entries",
                          "stream=codec_type,codec_name,width,height,nb_frames,duration,sample_rate,channels"
                          ":format=duration,size", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


# --- the whole film ---------------------------------------------------------------------------------------

def _voice_for(story: dict, speaker: str) -> tuple[str, str | None]:
    ch = story.get("characters", {})
    c = ch.get(speaker) if isinstance(ch, dict) else next((x for x in ch if x.get("key") == speaker), None)
    if not c or not c.get("voice"):
        raise ValueError(f"no voice for speaker {speaker!r}")
    return c["voice"], c.get("gender")


def make_film(story: dict, pictures: dict, out_path: Path, work_dir: Path, cfg: FilmConfig | None = None, *,
              transitions: dict[str, str] | None = None, synth=voice.synthesize_line,
              card_renderer=reel.render_card, effects: dict | None = None, treat=None, spots=(), ambience=None) -> dict:
    """Cut the story's shots into one MP4 at out_path. pictures[shot_id] is a clip path, a still path,
    a PIL image or an RGB array. transitions[shot_id] = "dissolve" overrides a shot's transition_in.
    treat(shot, line, audio) -> audio changes how a finished line sounds (room, phone); its timing stays the spoken length.
    spots = [{"shot_id", "at_s", "audio"}]: single sounds, timed inside their shot.
    Returns a report (layout, lines, overruns, levels, output probe)."""
    cfg = cfg or FilmConfig()
    t0 = time.time()
    work_dir, out_path = Path(work_dir), Path(out_path)
    work_dir.mkdir(parents=True, exist_ok=True)
    shots = story["shots"]
    if not shots:
        raise ValueError("the story has no shots")
    missing = [s["id"] for s in shots if s["id"] not in pictures]
    if missing:
        raise ValueError(f"no picture for shots {missing}")
    transitions = transitions or {}

    # 1. voice
    spoken, prepared, line_rows = {}, [], []
    for s in shots:
        for i, line in enumerate(s.get("lines", [])):
            name, gender = _voice_for(story, line["speaker"])
            la = synth(line["text"], name, work_dir / "voice", gender=gender, offline=cfg.offline)
            sl = voice.prepare_line(la)
            if treat:
                sl.audio = treat(s, line, sl.audio)
            spoken[(s["id"], i)] = sl.spoken_s
            prepared.append(sl)
            line_rows.append({"engine": sl.engine, "voice": sl.voice, "story_voice": name, "file_s": round(sl.file_s, 3),
                              "estimate_s": round(len(line["text"].split()) / ESTIMATE_WPS, 3)})

    # 2. layout and line placement
    items = [("open", "card", cfg.open_s, 0.0)]
    for s in shots:
        how = transitions.get(s["id"], s.get("transition_in", "cut"))
        items.append((s["id"], "shot", float(s["duration_s"]), cfg.shot_dissolve_s if how == "dissolve" else 0.0))
    items.append(("close", "card", cfg.close_s, cfg.card_dissolve_s if cfg.fade_out_s is None else cfg.fade_out_s))
    items[1] = (items[1][0], items[1][1], items[1][2], cfg.card_dissolve_s)
    segs = timeline.layout(items, cfg.fps)
    cues = timeline.schedule_lines(segs, shots, spoken, cfg.fps, lead_in_s=cfg.lead_in_s, line_gap_s=cfg.line_gap_s,
                                   line_at=cfg.line_at)
    by_key = {g.key: g for g in segs}
    total_s = timeline.total_frames(segs) / cfg.fps
    open_end_s, close_start_s = by_key["open"].end / cfg.fps, by_key["close"].start / cfg.fps

    # 3. cards
    title = story.get("title", "Untitled")
    open_card = cfg.cards and card_renderer(reel.card_params("open", title=title, kicker=cfg.kicker, sub=cfg.open_sub,
                                               seconds=cfg.open_s, fade_in_s=0.4), work_dir / "reel",
                              fps=cfg.fps, size=cfg.size)
    close_card = cfg.cards and card_renderer(reel.card_params("close", title=cfg.close_title, sub=cfg.close_credit,
                                                seconds=cfg.close_s, fade_out_s=0.8, grain=0.3), work_dir / "reel",
                               fps=cfg.fps, size=cfg.size)

    # 4. mix (each shot's effects sit under that shot's picture)
    fx_in = []
    for s in shots:
        if (effects or {}).get(s["id"]):
            try:
                fx_in.append((s["id"], by_key[s["id"]].start / cfg.fps, by_key[s["id"]].frames / cfg.fps,
                              voice.decode(Path(effects[s["id"]]))))
            except Exception:           # an unreadable effects file: the shot plays without effects
                pass
    placed = [(by_key[x["shot_id"]].start / cfg.fps + x["at_s"], x["audio"]) for x in spots]
    if ambience:                        # sound that runs on under the cuts: ambience({shot id: (start_s, end_s)}, total_s)
        spans = {s["id"]: (by_key[s["id"]].start / cfg.fps, by_key[s["id"]].end / cfg.fps) for s in shots}
        placed.append((0.0, ambience(spans, total_s)))
    mix, levels = build_mix(cues, prepared, total_s, open_end_s, close_start_s, cfg, effects=fx_in, spots=placed)
    wav = write_wav(mix, work_dir / "mix.wav")

    # 5. picture and mux
    sources, shot_rows = {}, []
    black = np.zeros((cfg.size[1], cfg.size[0], 3), np.uint8)
    for key, card in (("open", open_card), ("close", close_card)):
        sources[key] = (video_frames(card, by_key[key].frames, cfg.size, cfg.fps) if card
                        else (black for _ in range(by_key[key].frames)))
    for s in shots:
        g = by_key[s["id"]]
        try:
            frames, info = shot_source(pictures[s["id"]], s, g.frames, cfg)
        except Exception as e:          # an unreadable clip or still: the film is still made, on a card
            frames, info = shot_source(shot_card(s, cfg.size), s, g.frames, cfg)
            info = {**info, "picture": "card", "fallback_reason": f"{type(e).__name__}: {e}"[:200]}
        if cfg.title_over == s["id"]:
            frames = title_over.titled(frames, title_over.Title(title, cfg.size), cfg.fps, cfg.title_at_s, cfg.title_hold_s)
        sources[s["id"]] = frames
        shot_rows.append({"shot_id": s["id"], "planned_s": float(s["duration_s"]), "frames": g.frames,
                          "held_s": round(g.frames / cfg.fps, 3), "start_s": round(g.start / cfg.fps, 3),
                          "end_s": round(g.end / cfg.fps, 3), "transition_in": "dissolve" if g.overlap_in else "cut",
                          **info})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".partial.mp4")
    w, h = cfg.size
    enc = subprocess.Popen(
        [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(cfg.fps),
         "-i", "-", "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "medium",
         "-crf", str(cfg.crf), "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", str(voice.SR),
         "-movflags", "+faststart", str(tmp)],
        stdin=subprocess.PIPE)
    try:
        overlays = {s["id"]: slate_overlay(s, cfg.size) for s in shots} if cfg.slate else None
        written = stream_film(segs, sources, lambda f: enc.stdin.write(np.ascontiguousarray(f).tobytes()), overlays)
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode the film")
    except BaseException:
        enc.kill()
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out_path)

    lines_out = [{**c.as_dict(), **row} for c, row in zip(cues, line_rows)]
    return {
        "config": {**asdict(cfg), "size": list(cfg.size)},
        "frames_written": written,
        "total_frames": timeline.total_frames(segs),
        "total_s": round(total_s, 3),
        "scene_s": round((by_key[shots[-1]["id"]].end - by_key[shots[0]["id"]].start) / cfg.fps, 3),
        "segments": [{"key": g.key, "kind": g.kind, "frames": g.frames, "start_s": round(g.start / cfg.fps, 3),
                      "end_s": round(g.end / cfg.fps, 3), "overlap_in_frames": g.overlap_in} for g in segs],
        "shots": shot_rows,
        "lines": lines_out,
        "overruns": timeline.overrun_report(cues),
        "lines_cut_by_film_end": sum(c.end_s > total_s for c in cues),
        "levels": levels,
        "output": {"path": str(out_path), "probe": probe(out_path)},
        "seconds": round(time.time() - t0, 2),
    }


# --- the finished scene from a folder of pictures ------------------------------------------------------

def pictures_from_dir(story: dict, folder: Path, size: tuple[int, int]) -> tuple[dict, dict]:
    """{shot_id: picture} and {shot_id: source}, from <folder>/<shot_id>.<ext>.

    The product rule "if a model fails, the film still gets made": a shot uses its clip if the animate
    stage made one, else its still with Ken Burns, else a paper card with its size and composition.
    """
    pictures, sources = {}, {}
    for s in story["shots"]:
        clip = next((folder / f"{s['id']}{x}" for x in sorted(VIDEO_SUFFIXES) if (folder / f"{s['id']}{x}").exists()),
                    None)
        still = next((folder / f"{s['id']}{x}" for x in IMAGE_SUFFIXES if (folder / f"{s['id']}{x}").exists()), None)
        if clip:
            pictures[s["id"]], sources[s["id"]] = clip, "clip"
        elif still:
            pictures[s["id"]], sources[s["id"]] = still, "still"
        else:
            pictures[s["id"]], sources[s["id"]] = shot_card(s, size), "card"
    return pictures, sources


def line_times(text: str, story: dict) -> dict[str, float]:
    """"S01_03=1.5,S01_11=2" -> {"S01_03": 1.5, "S01_11": 2.0}; a shot without a line is a typo, so it raises."""
    times = {k.strip(): float(v) for k, v in (part.split("=") for part in text.split(",") if part.strip())}
    silent = set(times) - {s["id"] for s in story["shots"] if s.get("lines")}
    if silent:
        raise ValueError(f"no spoken line in {sorted(silent)}")
    return times


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Cut a story's scene: voice, music, reel open and close.")
    ap.add_argument("--story", type=Path, required=True, help="story.json")
    ap.add_argument("--pictures", type=Path, required=True, help="folder of <shot_id>.mp4 clips or <shot_id>.png stills")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, help="voice, reel and mix cache; default <out folder>/<out name>_work")
    ap.add_argument("--dissolve", default="", help="comma-separated shot ids that dissolve in (time passes)")
    ap.add_argument("--line-at", default="", help="when a shot's first line starts, in seconds into the shot: S01_03=1.5,S01_11=2")
    ap.add_argument("--mood", default="upbeat", choices=sorted(music.MOODS))
    ap.add_argument("--credit", default="", help="line under The End")
    ap.add_argument("--offline", action="store_true", help="macOS say instead of edge-tts")
    ap.add_argument("--voices", default="edge", choices=["edge", "chatterbox"],
                    help="chatterbox: expressive cloned voices from .venv-voice, edge-tts where it fails")
    ap.add_argument("--score", type=Path, help="a music file to use in place of the code score")
    ap.add_argument("--effects", type=Path, help="folder of <shot_id>.wav sound effects")
    a = ap.parse_args(argv)
    story = json.loads(a.story.read_text())
    cfg = FilmConfig(mood=a.mood, offline=a.offline, close_credit=a.credit,
                     score_path=str(a.score) if a.score else None, line_at=line_times(a.line_at, story))
    pictures, sources = pictures_from_dir(story, a.pictures, cfg.size)
    work = a.work_dir or a.out.with_name(a.out.stem + "_work")
    transitions = {x.strip(): "dissolve" for x in a.dissolve.split(",") if x.strip()}
    synth, voices = voice.synthesize_line, None
    if a.voices == "chatterbox":
        from scripts.film import expressive_voice
        voices = expressive_voice.render_lines(story, work / "voice")
        synth = expressive_voice.synth_for()
    fx = {p.stem: p for p in sorted(a.effects.glob("*.wav"))} if a.effects else None
    report = make_film(story, pictures, a.out, work, cfg, transitions=transitions, synth=synth, effects=fx)
    report["voice_render"] = voices
    for row in report["shots"]:
        row["source"] = sources[row["shot_id"]]
    (work / "report.json").write_text(json.dumps(report, indent=1))
    print(a.out, f"{report['total_s']} s", {k: list(sources.values()).count(k) for k in ("clip", "still", "card")})
    for o in report["overruns"]:
        print(f"overrun {o['shot_id']} {o['speaker']}: {o['overrun_s']} s past the shot ({o['text']})")


if __name__ == "__main__":
    main()
