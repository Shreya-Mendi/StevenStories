"""
When Claude is unreachable the product still works (her rule: "If the model fails, the product still
works. Always."). Two fallbacks, both by rules, no model:

1. Paste your own script. A pasted scene is measured with the same checks as a written one (Fountain
   format, card fidelity, copy rate against the screenplay library when it is on this machine). Pasted
   with no interview at all, the story card is built from the script itself by the writer stage's
   rule-based scene card (scripts/writer/fountain.scene_card).
2. A shot plan by rules, the naive tier of shot planning: one wide establishing shot, then one shot per
   spoken line (medium for a speaker's first line, close after that), then a closing shot if the scene
   ends on action. Voice-over lines ride on the shot before them. The plan goes through the shot plan
   stage's own checks and finishing code (scripts/story/shot_plan.check_shots, finish_shots), so it has
   the same fields, durations and line order as a planned one.
"""

from __future__ import annotations

import math
import re

from scripts.story import interview, shot_plan
from scripts.story.claude import StoryError
from scripts.breakdown.screenplay import heading_time_of_day
from scripts.writer.fountain import _FOUNTAIN_HEADING, parse_cue, parse_fountain
from scripts.writer.fountain import scene_card as rules_scene_card
from scripts.writer.score import card_fidelity, clean, format_validity

_KEY_JUNK = re.compile(r"[^A-Z0-9 '\-]")
OFFSCREEN = {"V.O.", "O.S.", "O.C."}
LENS = {"ECS": "135mm", "CS": "85mm", "MS": "50mm", "FS": "35mm", "LS": "24mm"}


# --- 1. paste your own script ------------------------------------------------------------------

def split_scenes(text: str) -> list[str]:
    """A pasted script -> one Fountain text per scene, cut at each scene heading line."""
    lines = clean(text).replace("\r\n", "\n").split("\n")
    starts = [i for i, ln in enumerate(lines)
              if (_FOUNTAIN_HEADING.match(ln.strip()) or (ln.startswith(".") and not ln.startswith("..")))
              and (i == 0 or not lines[i - 1].strip()) and (i + 1 == len(lines) or not lines[i + 1].strip())]
    if not starts:
        return [text.strip()] if text.strip() else []
    return ["\n".join(lines[a:b]).strip() for a, b in zip(starts, starts[1:] + [len(lines)])]


def measure_scene(fountain: str, scene: dict, corpus=None) -> dict:
    """A scene the writer pasted, with the same record the write stage keeps for a written one.
    copy_rate_examples is NaN: no example scenes were shown (the run log's existing 'not measured')."""
    text = clean(fountain)
    card = scene["card"]
    return {"scene_id": scene["scene_id"], "heading": card["heading"], "fountain": text,
            "format": format_validity(text, card), "repaired": False, "fidelity": card_fidelity(text, card),
            "examples": [], "copy_rate_examples": float("nan"),
            "elements": len(parse_fountain(text)["elements"]),
            "copy_rate_corpus": corpus.copy_rate(text) if corpus is not None else float("nan"),
            "source": "writer"}


def _key(name: str) -> str:
    return _KEY_JUNK.sub("", name.upper()).strip()[:24] or "SOMEONE"


def card_from_script(text: str, title: str = "", mode: str = "live_action") -> tuple[dict, list[str]]:
    """A story card built from a pasted script by rules, plus the scene texts in order."""
    scenes_text = split_scenes(text)
    if not scenes_text:
        raise ValueError("the script is empty")
    voices = list(interview.VOICES)
    cast: list[str] = []
    scenes, last_tod = [], "DAY"
    for i, s in enumerate(scenes_text, 1):
        p = parse_fountain(s)
        if p["heading"] is None:
            raise ValueError(f"scene {i} has no scene heading (a line like INT. KITCHEN - NIGHT)")
        cues = [_key(parse_cue(t)[0]) for k, t in p["elements"] if k == "character"]
        cast += [c for c in dict.fromkeys(cues) if c not in cast]
        heading = p["heading"].strip()
        tod = heading_time_of_day(heading)
        tod = last_tod if tod in (None, "CARRY") else tod
        last_tod = tod
        rc = rules_scene_card(heading, p["elements"], tod, cast)
        speakers = [_key(k) for k in rc["speakers"]]
        int_ext = "EXT" if heading.upper().startswith("EXT") else "INT"
        scene = {"int_ext": int_ext, "location": rc["location"] or "SOMEWHERE",
                 "time_of_day": tod,
                 "title": f"Scene {i}", "setting": (rc["location"] or "").lower(), "setting_tags": [],
                 "summary": rc["opening"], "speakers": speakers,
                 "also_present": [_key(k) for k in rc["also_present"] if _key(k) not in speakers],
                 "opening": rc["opening"], "length": rc["length"], "scene_id": f"S{i:02d}"}
        scene["card"] = interview.scene_card(scene)
        scene["card"]["heading"] = scene["heading"] = heading   # their heading, kept as written
        scenes.append(scene)
    characters = [{"key": k, "name": k.title(), "title": "", "role": "", "gender": "nonbinary", "description": "",
                   "anime_tags": [], "tag_noun": "", "voice": voices[i % len(voices)], "recurring": False}
                  for i, k in enumerate(cast)]
    card = {"title": title.strip() or scenes[0]["location"].title(), "logline": "", "genres": [], "tone": "",
            "look": "", "characters": characters, "beats": [], "scenes": scenes, "source": "pasted script"}
    return card, scenes_text


# --- 2. a shot plan by rules -------------------------------------------------------------------

def _first_sentence(text: str, words: int = 20) -> str:
    s = re.split(r"(?<=[.!?])\s+", text.strip())[0]
    return " ".join(s.split()[:words])


def _raw(beat, characters, people, scale, move, grammar, lines, look, tone):
    return {"beat": beat, "characters": characters, "people_in_frame": people, "scale": scale,
            "angle": "eye_level", "lens": LENS[scale], "lighting": look or "as the scene describes",
            "composition": "subject centered", "camera_move": move, "mood": tone or "as the scene plays",
            "grammar": grammar, "line_numbers": lines, "duration_s": 3.0}


def plan_by_rules(story: dict, scene: dict, fountain: str) -> list[dict]:
    """Shots for one written scene without Claude, finished by the shot plan stage's own code."""
    keys = [c["key"] for c in story["characters"]]
    names = {c["key"]: c["name"] or c["key"].title() for c in story["characters"]}
    present = [k for k in scene["speakers"] + scene["also_present"] if k in keys]
    look, tone = story.get("look", ""), story.get("tone", "")
    elements = parse_fountain(fountain)["elements"]
    actions = [t for k, t in elements if k == "action"]
    opening = _first_sentence(actions[0]) if actions else (scene.get("opening") or scene["heading"])
    raw = [_raw(opening, present, len(present), "LS", "jib_down", "establishing", [], look, tone)]
    pending, spoke, n, speaker, offscreen, used_first = None, set(), 0, None, False, False
    for kind, text in elements:
        if kind == "action":
            speaker = None
            if not used_first:
                used_first = True
                continue
            pending = text
        elif kind == "character":
            name, exts = parse_cue(text)
            speaker, offscreen = _key(name), bool(OFFSCREEN & set(exts))
        elif kind == "dialogue" and speaker:
            n += 1
            if offscreen:
                raw[-1]["line_numbers"].append(n)
                continue
            who = [speaker] if speaker in keys else []
            scale = "CS" if speaker in spoke else "MS"
            spoke.add(speaker)
            beat = _first_sentence(pending) if pending else f"{names.get(speaker, speaker.title())} speaks."
            raw.append(_raw(beat, who, 1, scale, "static", "coverage", [n], look, tone))
            pending = None
        elif kind != "parenthetical":
            speaker = None
    if pending:
        raw.append(_raw(_first_sentence(pending), present, len(present), "MS", "dolly_out", "coverage", [], look,
                        tone))
    lines = shot_plan.dialogue_lines(fountain)
    problems = shot_plan.check_shots(raw, lines, keys)
    if problems:
        raise StoryError("plan by rules: " + "; ".join(problems))
    return shot_plan.finish_shots(raw, scene, lines)


def is_missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))
