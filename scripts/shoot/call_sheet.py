"""
The call sheet: what the shoot needs for every shot of a story, written once from story.json.

- the video prompt: the beat with every character name swapped for how the character looks (a video
  model has never heard of "Tetsuo"), then the story's look; the camera move and the style sentence
  are added by scripts.animate.bakeoff.video_prompt, the same code the bake-off uses;
- the sound-effects prompt: what the shot should sound like, never speech or music (voices and the
  score are their own tracks, so the effects model is told to leave them out);
- the music brief: one instrumental cue for the whole scene, from the story's tone.

No model runs here; this file is plain text in, plain text out, so it is tested on the Mac.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from scripts.animate.bakeoff import Shot, video_prompt
from scripts.animate.camera_moves import normalize_move
from scripts.reference.find_reference import query_text

STYLE = "anime"
# Sound effects: the effects model's own default negative prompt is "noisy, harsh"; speech and music
# are added because the film has separate voice and score tracks.
EFFECTS_NEGATIVE = "speech, talking, voices, singing, music, noisy, harsh"
# Music: ACE-Step reads comma-separated style tags and generates an instrumental when the lyrics are
# "[instrumental]" (ACE-Step UI help text, commit 2571b81).
INSTRUMENTAL = "[instrumental]"
MUSIC_TAGS = "film score, solo piano, soft strings, warm, gentle, bittersweet, slow tempo, 68 bpm, instrumental"


def described(text: str, story: dict) -> str:
    """Text with character names replaced by what the characters look like."""
    return query_text(text, story["characters"])


def as_drawn(story: dict, chosen: dict) -> dict:
    """The story with each shot's beat (and lighting) replaced by what its chosen picture shows and how that moves:
    {shot id: {"motion", "light" (optional)}}. The video model starts from the picture, so a beat that names something the
    picture lacks would make it draw that in. The music brief and the captions keep the story's own words.

    "clip_by" names the script that already made a shot's clip, so it is left out here. "again" lists extra ids: the same picture
    and words filmed once more each, with the seed that id gives."""
    shots = []
    for s in story["shots"]:
        line = chosen[s["id"]]
        if "clip_by" in line:
            continue
        shot = {**s, "beat": line["motion"], "lighting": line.get("light", s.get("lighting", ""))}
        shots += [shot, *({**shot, "id": extra} for extra in line.get("again", ()))]
    return {**story, "shots": shots}


def video_shots(story: dict, style: str = STYLE) -> list[Shot]:
    """The story's shots in the animate stage's Shot form, each with its own prompt for `style`."""
    look = (story.get("look") or "").split(":")[0].strip()
    out = []
    for s in story["shots"]:
        text = " ".join(p for p in (described(s["beat"], story).rstrip(".") + ".", s.get("lighting", "") and
                                    f"{s['lighting'].rstrip('.')}.", look and f"{look.rstrip('.')}.") if p)
        out.append(Shot(s["id"], normalize_move(s["camera_move"]), s["beat"], {style: text},
                        duration_s=s.get("duration_s"), scale=s.get("scale"),
                        characters=tuple(s.get("characters") or ()), people_in_frame=s.get("people_in_frame"),
                        scene_id=s.get("scene_id")))
    return out


def video_prompts(story: dict, style: str = STYLE) -> dict[str, str]:
    """shot id -> the full prompt the video model gets (what the clip records will also show)."""
    return {sh.shot_id: video_prompt(sh, style) for sh in video_shots(story, style)}


def _setting(story: dict, scene_id: str | None) -> str:
    for sc in story.get("scenes", []):
        if sc.get("scene_id") == scene_id:
            return sc.get("heading", "")
    return ""


def effects_prompt(shot: dict, story: dict) -> str:
    """What one shot should sound like: its action and its room, with no voices."""
    action = described(shot["beat"], story).rstrip(".")
    place = _setting(story, shot.get("scene_id"))
    where = "indoors" if shot.get("int_ext") == "INT" or place.startswith("INT") else "outdoors"
    weather = "rain on the window, " if re.search(r"\brain", shot["beat"] + shot.get("lighting", ""), re.I) else ""
    return f"Sound effects for: {action}. Quiet {where} room tone, {weather}soft close foley, no speech, no music."


def effects_rows(story: dict, clips: dict[str, str | Path]) -> list[dict]:
    """One row per shot that has a clip, in the effects model's CSV form (index, video, prompt)."""
    rows = []
    for s in story["shots"]:
        if s["id"] in clips:
            rows.append({"index": len(rows), "video": str(clips[s["id"]]), "prompt": effects_prompt(s, story),
                         "shot_id": s["id"]})
    return rows


def film_seconds(story: dict, open_s: float = 4.5, close_s: float = 5.0) -> float:
    """How long the music cue must run: cards plus every shot (dissolves overlap, so this is an upper bound)."""
    return round(open_s + sum(float(s["duration_s"]) for s in story["shots"]) + close_s, 1)


def music_brief(story: dict, seconds: float | None = None) -> dict:
    """One instrumental cue for the whole film. The tags are fixed for now; the story's tone is kept in
    the brief so a later version can write tags from it."""
    return {"prompt": MUSIC_TAGS, "lyrics": INSTRUMENTAL, "audio_duration": float(seconds or film_seconds(story)),
            "tone": story.get("tone", "")}


def write_call_sheet(story_path: str | Path, out_path: str | Path) -> dict:
    """Everything above for one story, as one JSON a person can read before the GPU session."""
    story = json.loads(Path(story_path).read_text())
    sheet = {"story": str(story_path), "title": story.get("title"), "style": STYLE,
             "video_prompts": video_prompts(story),
             "effects_prompts": {s["id"]: effects_prompt(s, story) for s in story["shots"]},
             "effects_negative": EFFECTS_NEGATIVE, "music": music_brief(story)}
    Path(out_path).write_text(json.dumps(sheet, indent=2))
    return sheet
