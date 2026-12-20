"""
Shot plan stage: one Fountain scene -> its shots, in the schema of the frozen eval story
(data/examples/eval_shots.json), so the stills and animate stages read a new story through
scripts/stills/shot_list.load_story without any change.

What Claude decides per shot: the story action (beat), who is in frame, shot size, angle, lens, lighting,
composition, camera move, mood, editing role (grammar), which dialogue lines are voiced over it, and how
long it holds. Size, move, angle, lens and grammar are enums in the JSON schema, so only values the
graders and video models know can come back.

What code decides, so it is never left to the model:
  - every dialogue line of the scene is voiced over exactly one shot, in script order (lines are numbered
    from the parsed Fountain; Claude only assigns numbers; one repair call if the numbering is wrong)
  - coarse size from scale (ECS, CS close; MS medium; FS, LS wide), as in shot_list.COARSE
  - time of day and INT/EXT from the scene heading
  - duration: at least long enough to speak the shot's lines at ~2.5 words per second plus a short
    pause (inferred speaking rate for unhurried voice-over), and never under 2 s on screen
  - recurring: a character in two or more shots (the stills stage scores their consistency across shots)

The prompt asks for one moment per shot, because a shot becomes one still: the 2026-12-19 test run
packed a montage (bow, fold a sock, hide and seek) into one 41-word beat before this rule.

Claude Opus 5.5 at effort medium.
"""

import time

from scripts.stills.shot_list import ANGLES, CAMERA_MOVES, COARSE, LENSES, SCALES
from scripts.story.claude import Ledger, StoryError, ask
from scripts.writer.fountain import cue_name, parse_fountain

EFFORT = "medium"
GRAMMAR = ("establishing", "coverage", "reaction", "insert", "reveal")   # the general part of shot_list.GRAMMAR
SHOTS_PER_SCENE = {"one_scene": (6, 12), "short": (5, 10)}
MAX_PEOPLE = 12
WORDS_PER_SECOND = 2.5
PAUSE_S = 0.6
MIN_SHOT_S = 2.0
MIN_VOICED_S = 3.0

SYSTEM = """You are the director of photography for one scene of a short film. Each shot you plan becomes \
one generated still, animated with one camera move, and the characters' lines are voiced over the shots.

Each shot is one moment that a single still image can show: one action, one gesture, one look. A \
montage or a chain of actions in the script becomes several shots, never one.

For each shot:
- beat: the one moment in the shot, as story action only, in one sentence of at most 20 words, no camera \
words.
- characters: keys of the characters visible in frame; empty for a place or object.
- people_in_frame: how many human people are visible, even partly (a shoulder in the foreground, a \
pair of hands), extras included. A doll, a creature, an object or a voice on a phone is not a person.
- scale: ECS extreme close-up (eyes, hands, an object detail), CS close-up (one face), MS medium (waist \
up), FS full (whole body in the place), LS long (people small in the place).
- angle, lens, lighting, composition, camera_move, mood.
- grammar: establishing (sets the place), coverage (the main action), reaction (a face answering what \
just happened), insert (an object that matters), reveal (shows something new).
- line_numbers: the numbered dialogue lines voiced over this shot. Every line goes in exactly one shot, \
in script order. A shot carries no line, one line, or two short ones.
- duration_s: how long the shot holds, long enough to speak its lines.

Cover the scene the way an edited film does: establish a new place wide, go closer for emotion, use \
inserts for objects that matter, keep the characters' looks consistent with the cast list. Choose the \
camera move for the moment: static for dialogue, dolly_in for tension or realization, dolly_out for \
isolation or an ending, jib_up or jib_down for arrivals and openings, pans and tilts to follow or reveal."""


def dialogue_lines(fountain: str) -> list[dict]:
    """Numbered spoken lines of a scene, in order: {"n", "speaker", "text"}."""
    lines, speaker = [], None
    for kind, text in parse_fountain(fountain)["elements"]:
        if kind == "character":
            speaker = cue_name(text)
        elif kind == "dialogue" and speaker:
            lines.append({"n": len(lines) + 1, "speaker": speaker, "text": text.strip()})
        elif kind not in ("parenthetical",):
            speaker = None
    return lines


def schema(cast_keys: list[str]) -> dict:
    def enum(values):
        return {"type": "string", "enum": list(values)}

    shot = {"type": "object", "additionalProperties": False, "properties": {
        "beat": {"type": "string"},
        "characters": {"type": "array", "items": enum(cast_keys)},
        "people_in_frame": {"type": "integer"},
        "scale": enum(SCALES), "angle": enum(ANGLES), "lens": enum(LENSES),
        "lighting": {"type": "string"}, "composition": {"type": "string"},
        "camera_move": enum(CAMERA_MOVES), "mood": {"type": "string"}, "grammar": enum(GRAMMAR),
        "line_numbers": {"type": "array", "items": {"type": "integer"}},
        "duration_s": {"type": "number"},
    }}
    shot["required"] = list(shot["properties"])
    return {"type": "object", "additionalProperties": False, "required": ["shots"],
            "properties": {"shots": {"type": "array", "items": shot}}}


def plan_prompt(story: dict, scene: dict, fountain: str, lines: list[dict], lo: int, hi: int) -> str:
    cast = "\n".join(f"- {c['key']}: {c['name']}, {c['description']}" for c in story["characters"])
    numbered = "\n".join(f"{l['n']}. {l['speaker']}: {l['text']}" for l in lines) or "(no dialogue)"
    return (f"FILM: {story['title']}. {story['logline']}\nLOOK: {story['look']}\nCAST:\n{cast}\n\n"
            f"SCENE {scene['scene_id']}: {scene['title']}\n{scene['summary']}\n\nSCRIPT:\n{fountain}\n"
            f"NUMBERED LINES:\n{numbered}\n\nPlan this scene in {lo} to {hi} shots.")


def check_shots(shots: list[dict], lines: list[dict], cast_keys: list[str]) -> list[str]:
    problems = []
    if not shots:
        return ["no shots"]
    assigned = [n for s in shots for n in s["line_numbers"]]
    want = [l["n"] for l in lines]
    if sorted(assigned) != want:
        missing = sorted(set(want) - set(assigned))
        extra = sorted(n for n in set(assigned) if n not in want or assigned.count(n) > 1)
        problems.append(f"every line must be in exactly one shot (missing {missing}, extra or repeated {extra})")
    elif assigned != want:
        problems.append("lines must be voiced in script order across the shots")
    for i, s in enumerate(shots, 1):
        unknown = [k for k in s["characters"] if k not in cast_keys]
        if unknown:
            problems.append(f"shot {i} has characters not in the cast: {unknown}")
        if not 0 <= s["people_in_frame"] <= MAX_PEOPLE:
            problems.append(f"shot {i} people_in_frame must be 0 to {MAX_PEOPLE}")
    return problems


def spoken_seconds(lines: list[dict]) -> float:
    words = sum(len(l["text"].split()) for l in lines)
    return words / WORDS_PER_SECOND + PAUSE_S * len(lines)


def finish_shots(raw: list[dict], scene: dict, lines: list[dict]) -> list[dict]:
    by_n = {l["n"]: l for l in lines}
    card = scene["card"]
    out = []
    for i, s in enumerate(raw, 1):
        spoken = [by_n[n] for n in s["line_numbers"]]
        need = max(MIN_SHOT_S, MIN_VOICED_S if spoken else 0.0, spoken_seconds(spoken))
        duration = round(max(float(s["duration_s"]), need), 1)
        out.append({
            "id": f"{scene['scene_id']}_{i:02d}", "scene_id": scene["scene_id"], "beat": s["beat"].strip(),
            "characters": list(dict.fromkeys(s["characters"])), "people_in_frame": int(s["people_in_frame"]),
            "scale": s["scale"], "coarse": COARSE[s["scale"]],
            "angle": s["angle"], "lens": s["lens"], "lighting": s["lighting"], "composition": s["composition"],
            "camera_move": s["camera_move"], "mood": s["mood"], "time_of_day": card["time_of_day"],
            "int_ext": card["int_ext"], "grammar": s["grammar"],
            "lines": [{"speaker": l["speaker"], "text": l["text"]} for l in spoken],
            "duration_s": duration, "duration_adjusted": duration > float(s["duration_s"]),
        })
    return out


def plan_scene(client, story: dict, scene: dict, fountain: str, length: str,
               ledger: Ledger | None = None) -> list[dict]:
    keys = [c["key"] for c in story["characters"]]
    lines = dialogue_lines(fountain)
    lo, hi = SHOTS_PER_SCENE[length]
    user = plan_prompt(story, scene, fountain, lines, lo, hi)
    step = f"shots_{scene['scene_id']}"
    out = ask(client, step=step, system=SYSTEM, messages=[{"role": "user", "content": user}], schema=schema(keys),
              effort=EFFORT, max_tokens=16000, ledger=ledger)
    problems = check_shots(out["shots"], lines, keys)
    if problems:
        fix = (user + "\n\nYOUR DRAFT PLAN HAD THESE PROBLEMS:\n" + "\n".join(f"- {p}" for p in problems)
               + "\n\nWrite the corrected plan.")
        out = ask(client, step=step + "_repair", system=SYSTEM, messages=[{"role": "user", "content": fix}],
                  schema=schema(keys), effort=EFFORT, max_tokens=16000, ledger=ledger)
        problems = check_shots(out["shots"], lines, keys)
        if problems:
            raise StoryError(f"{step}: shot plan still has problems after one repair: " + "; ".join(problems))
    return finish_shots(out["shots"], scene, lines)


def assemble_story(state: dict, written: list[dict], shots: list[dict]) -> dict:
    """The film in the eval story's schema (plus mode, length, look, voices, lines and durations)."""
    card = state["story"]
    fountain = {w["scene_id"]: w["fountain"] for w in written}
    return {
        "version": "1.0",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "description": "Generated by scripts/story (interview, screenplay, shot plan with Claude Opus 5.5) "
                       f"from the idea: {state['idea']}",
        "title": card["title"], "logline": card["logline"], "mode": state["preferences"]["mode"],
        "length": state["preferences"]["length"], "genres": card["genres"], "tone": card["tone"],
        "look": card["look"],
        "vocabulary": {"scale": list(SCALES), "coarse": COARSE, "angle": list(ANGLES), "lens": list(LENSES),
                       "camera_move": list(CAMERA_MOVES), "grammar": list(GRAMMAR)},
        "characters": {c["key"]: {**{k: c[k] for k in ("name", "title", "role", "gender", "description",
                                                       "anime_tags", "tag_noun", "voice")},
                                  "recurring": sum(c["key"] in s["characters"] for s in shots) >= 2}
                       for c in card["characters"]},
        "beats": card["beats"],
        "scenes": [{"scene_id": s["scene_id"], "heading": s["heading"], "title": s["title"],
                    "int_ext": s["int_ext"], "time_of_day": s["time_of_day"], "setting": s["setting"],
                    "setting_tags": s["setting_tags"], "summary": s["summary"],
                    "fountain": fountain.get(s["scene_id"], "")}
                   for s in card["scenes"] if s["scene_id"] in fountain],
        "shots": shots,
        "video_subset": [s["id"] for s in shots],
    }
