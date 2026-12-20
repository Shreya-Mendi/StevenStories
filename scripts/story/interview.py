"""
Interview stage: a one-line idea -> premises to pick from -> a few rounds of questions -> the story card
the film is written and shot from.

Flow (each step is a function on a JSON-serializable state, so the CLI and the app drive it the same way):
  1. new_state(idea, preferences)   the writer's idea plus the story picker's options:
                                    mode, length, tone, genres, audience, how many premises
  2. pitch()                        Claude pitches N distinct premises; calling it again pitches a new
                                    batch that avoids the earlier titles ("show me more")
  3. pick([k], note) / pick([j,k])  choose one premise, or blend two, with an optional note
  4. next_questions() / answer()    up to MAX_ROUNDS rounds of at most 3 questions, each with a
                                    suggested answer; Claude stops early once the story is pinned down
  5. story_card()                   title, cast (fixed looks, anime tags, a voice each), 5 beats, scene
                                    cards; checked in code, one repair call if a check fails

Adapted from Reader's premise prompt (context/reader/prompts.py): distinct premises, 5-beat arc.
Not a modeled stage, so no tiers: Claude Opus 5.5, effort medium (bookkeeping, not prose).
"""

import re

from scripts.story.claude import Ledger, StoryError, ask
from scripts.writer.genres import COARSE as GENRE_MAP

EFFORT = "medium"
MAX_ROUNDS = 3
MODES = ("live_action", "anime")
LENGTHS = {
    "one_scene": {"scenes": 1, "screen_time": "one scene, about 45 to 75 seconds on screen"},
    "short": {"scenes": 5, "screen_time": "a short film of about 3 minutes, 5 scenes"},
}
AUDIENCES = ("all ages", "teens and up", "adults")
GENRES = tuple(GENRE_MAP)
WORDS_FOR_LENGTH = {"short": 50, "medium": 150, "long": 300}

# edge-tts neural voices (Microsoft, free, online). Checked against `edge-tts --list-voices` on
# 2026-12-19 (data/outputs/film_voice_check.json): five names were no longer served and were replaced
# (en-GB-Sonia, en-GB-Libby, en-GB-Ryan, en-GB-Thomas, en-AU-William). scripts/film/voice.RETIRED_VOICES
# maps those old names to the nearest live voice, so stories written before the fix still play.
VOICES = {
    "en-US-AriaNeural": "female, adult, American",
    "en-US-JennyNeural": "female, adult, American, warm",
    "en-US-MichelleNeural": "female, adult, American, bright",
    "en-US-AnaNeural": "girl, child, American",
    "en-US-GuyNeural": "male, adult, American",
    "en-US-ChristopherNeural": "male, adult, American, deep",
    "en-US-EricNeural": "male, adult, American, light",
    "en-US-RogerNeural": "male, older, American",
    "en-GB-HollieNeural": "female, adult, British",
    "en-US-AvaNeural": "female, adult, American, caring",
    "en-GB-OliverNeural": "male, adult, British",
    "en-US-AndrewNeural": "male, adult, American, warm",
    "en-AU-NatashaNeural": "female, adult, Australian",
    "en-AU-WilliamMultilingualNeural": "male, adult, Australian",
    "en-IN-NeerjaNeural": "female, adult, Indian English",
    "en-IN-PrabhatNeural": "male, adult, Indian English",
    "en-IE-EmilyNeural": "female, adult, Irish",
    "en-IE-ConnorNeural": "male, adult, Irish",
    "en-CA-ClaraNeural": "female, adult, Canadian",
    "en-CA-LiamNeural": "male, adult, Canadian",
}

_KEY = re.compile(r"^[A-Z][A-Z0-9 '\-]{0,23}$")


# --- schemas ----------------------------------------------------------------------------------

def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or list(props),
            "additionalProperties": False}


_STR = {"type": "string"}
_STRS = {"type": "array", "items": _STR}

PITCH_SCHEMA = _obj({"premises": {"type": "array", "items": _obj({
    "title": _STR, "logline": _STR,
    "genres": {"type": "array", "items": {"type": "string", "enum": list(GENRES)}},
    "tone": _STR, "setting": _STR, "hook": _STR,
    "characters": {"type": "array", "items": _obj({"name": _STR, "role": _STR})},
    "beats": _STRS,
})}})

QUESTIONS_SCHEMA = _obj({
    "pinned_down": {"type": "boolean"},
    "questions": {"type": "array", "items": _obj({"question": _STR, "suggested_answer": _STR})},
})

CARD_SCHEMA = _obj({
    "title": _STR, "logline": _STR,
    "genres": {"type": "array", "items": {"type": "string", "enum": list(GENRES)}},
    "tone": _STR, "look": _STR,
    "characters": {"type": "array", "items": _obj({
        "key": _STR, "name": _STR, "title": _STR, "role": _STR,
        "gender": {"type": "string", "enum": ["female", "male", "nonbinary"]},
        "description": _STR, "anime_tags": _STRS, "tag_noun": _STR,
        "voice": {"type": "string", "enum": list(VOICES)}, "recurring": {"type": "boolean"},
    })},
    "beats": _STRS,
    "scenes": {"type": "array", "items": _obj({
        "int_ext": {"type": "string", "enum": ["INT", "EXT"]}, "location": _STR,
        "time_of_day": {"type": "string", "enum": ["DAY", "NIGHT"]},
        "title": _STR, "setting": _STR, "setting_tags": _STRS, "summary": _STR,
        "speakers": _STRS, "also_present": _STRS, "opening": _STR,
        "length": {"type": "string", "enum": list(WORDS_FOR_LENGTH)},
    })},
})


# --- prompts ----------------------------------------------------------------------------------

_SCREEN = """The film is made shot by shot with image and video models, then each character's lines are \
voiced over the pictures. So every story has to work on screen:
- 2 to 4 main characters with distinct looks that never change, and few locations.
- Events we can see, not inner thoughts. Spoken lines are short, voiced by the character.
- A clear arc in 5 beats: setup, inciting moment, turn, climax, resolution."""

PITCH_SYSTEM = f"""You develop ideas for short films. A writer gives you a one-line idea and a few \
preferences; you pitch premises they can choose from.

{_SCREEN}

Make the premises genuinely different from each other: a different genre, angle, protagonist or twist \
each, not variations of one story. Stay true to the writer's idea and preferences; where a preference is \
left open, use that freedom to vary the premises. If earlier premises are listed, do not repeat them. \
Titles are evocative, not generic. Each premise has 2 to 4 characters and exactly 5 beats."""

QUESTIONS_SYSTEM = f"""You are interviewing a writer to pin down their short film before it is written. \
You have their idea, their preferences, the premise they picked and the answers so far.

{_SCREEN}

Ask only questions whose answers change what we see or hear: the ending, what a character wants, a \
relationship, a rule of the world, the look of a place or a person. Never ask about cameras, shots or \
editing; those are planned later. Ask at most 3 short, plain questions, each with a suggested answer the \
writer can simply accept. Do not ask again about anything already answered. Once the story is pinned \
down enough to write, set pinned_down to true and ask nothing."""

CARD_SYSTEM = f"""You turn a pinned-down pitch into the story card a short film is written and shot from.

{_SCREEN}

Rules:
- Characters: 2 to 5. key is the name used as the character's cue in the script, uppercase, usually \
the first name (JUNO). description is the fixed live-action look: age, build, hair, face, and one \
signature outfit, specific enough that every image draws the same person. anime_tags give the same \
look as Danbooru-style tags (hair color, hairstyle, eye color, clothing items). tag_noun is a short \
phrase that identifies them without their name ("the inspector in the yellow coat"). recurring is true \
for characters in more than one scene. voice: pick from the voice list the one that fits their age, \
gender and accent; no two characters share a voice.
- look: the film's visual style in one line (palette, era, weather), shared by both render modes.
- Beats: exactly 5, the arc from setup to resolution.
- Scenes: exactly {{n_scenes}}, in story order. location is a short uppercase place name \
(FERRY OFFICE). speakers are keys of characters who talk in the scene; also_present are keys of \
characters there who stay silent. opening is the first thing we see, one sentence. length is the \
scene's size on the page: short (under 60 words), medium (60 to 250), long (over 250). Screen time \
for the whole film: {{screen_time}}."""


def _voice_list() -> str:
    return "\n".join(f"- {v}: {d}" for v, d in VOICES.items())


def _preferences(state: dict) -> str:
    p = state["preferences"]
    lines = [f"Render mode: {p['mode'].replace('_', '-')}",
             f"Length: {LENGTHS[p['length']]['screen_time']}",
             f"Audience: {p['audience']}",
             f"Tone: {p['tone'] or 'open'}",
             f"Genres: {', '.join(p['genres']) or 'open'}"]
    return "PREFERENCES\n" + "\n".join(lines)


def _premise_text(p: dict) -> str:
    chars = "; ".join(f"{c['name']} ({c['role']})" for c in p["characters"])
    beats = "\n".join(f"  {i + 1}. {b}" for i, b in enumerate(p["beats"]))
    return (f"{p['title']}: {p['logline']}\nGenres: {', '.join(p['genres'])}. Tone: {p['tone']}. "
            f"Setting: {p['setting']}. Hook: {p['hook']}\nCharacters: {chars}\nBeats:\n{beats}")


def _brief(state: dict) -> str:
    parts = [f"THE WRITER'S IDEA\n{state['idea']}", _preferences(state)]
    if state.get("picked"):
        picked = state["picked"]
        label = "THE PREMISE THEY PICKED" if len(picked["premises"]) == 1 else "THE PREMISES THEY WANT BLENDED"
        parts.append(label + "\n" + "\n\n".join(_premise_text(p) for p in picked["premises"]))
        if picked["note"]:
            parts.append(f"THEIR NOTE ON THE PICK\n{picked['note']}")
    for i, r in enumerate(state.get("rounds", [])):
        qs = "\n".join(f"- {q['question']} (suggested: {q['suggested_answer']})" for q in r["questions"])
        parts.append(f"ROUND {i + 1} QUESTIONS\n{qs}\nTHEIR ANSWER\n{r.get('answer') or '(no answer yet)'}")
    return "\n\n".join(parts)


# --- the flow ---------------------------------------------------------------------------------

def new_state(idea: str, *, mode: str = "live_action", length: str = "one_scene", tone: str = "",
              genres: list[str] | tuple = (), audience: str = "all ages", n_premises: int = 4) -> dict:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if length not in LENGTHS:
        raise ValueError(f"length must be one of {tuple(LENGTHS)}")
    if audience not in AUDIENCES:
        raise ValueError(f"audience must be one of {AUDIENCES}")
    bad = [g for g in genres if g not in GENRES]
    if bad:
        raise ValueError(f"unknown genres {bad}; choose from {GENRES}")
    if not 2 <= n_premises <= 6:
        raise ValueError("n_premises must be 2 to 6")
    return {"idea": idea.strip(), "preferences": {"mode": mode, "length": length, "tone": tone.strip(),
                                                   "genres": list(genres), "audience": audience,
                                                   "n_premises": n_premises},
            "batches": [], "picked": None, "rounds": [], "story": None}


def all_premises(state: dict) -> list[dict]:
    return [p for batch in state["batches"] for p in batch]


def pitch(client, state: dict, ledger: Ledger | None = None) -> list[dict]:
    """A new batch of premises, numbered after any earlier batches."""
    n = state["preferences"]["n_premises"]
    earlier = all_premises(state)
    user = _brief({**state, "picked": None, "rounds": []}) + f"\n\nPitch exactly {n} premises."
    if earlier:
        user += "\n\nEARLIER PREMISES (do not repeat these)\n" + "\n".join(f"- {p['title']}: {p['logline']}"
                                                                          for p in earlier)
    out = ask(client, step="pitch", system=PITCH_SYSTEM, messages=[{"role": "user", "content": user}],
              schema=PITCH_SCHEMA, effort=EFFORT, max_tokens=12000, ledger=ledger)
    batch = [p for p in out["premises"] if len(p["beats"]) >= 3 and p["characters"]]
    if not batch:
        raise StoryError("pitch: no usable premises in the reply")
    state["batches"].append(batch)
    return batch


def pick(state: dict, choices: list[int], note: str = ""):
    """choices are 1-based numbers across every batch pitched so far; two numbers blend two premises."""
    premises = all_premises(state)
    if not 1 <= len(choices) <= 2:
        raise ValueError("pick one premise, or two to blend")
    if any(not 1 <= c <= len(premises) for c in choices):
        raise ValueError(f"choices must be between 1 and {len(premises)}")
    state["picked"] = {"choices": list(choices), "premises": [premises[c - 1] for c in choices],
                       "note": note.strip()}
    state["rounds"], state["story"] = [], None


def next_questions(client, state: dict, ledger: Ledger | None = None) -> list[dict] | None:
    """The next round of questions, or None when the story is pinned down or the rounds are used up."""
    if not state.get("picked"):
        raise ValueError("pick a premise first")
    if state["rounds"] and not state["rounds"][-1].get("answer"):
        return state["rounds"][-1]["questions"]   # still waiting on this round
    if len(state["rounds"]) >= MAX_ROUNDS:
        return None
    out = ask(client, step=f"questions_{len(state['rounds']) + 1}", system=QUESTIONS_SYSTEM,
              messages=[{"role": "user", "content": _brief(state)}], schema=QUESTIONS_SCHEMA,
              effort=EFFORT, max_tokens=6000, ledger=ledger)
    questions = out["questions"][:3]
    if out["pinned_down"] or not questions:
        return None
    state["rounds"].append({"questions": questions, "answer": ""})
    return questions


def answer(state: dict, text: str):
    if not state["rounds"] or state["rounds"][-1].get("answer"):
        raise ValueError("there is no open question round to answer")
    state["rounds"][-1]["answer"] = text.strip() or "Go with your suggested answers."


def check_card(card: dict, n_scenes: int) -> list[str]:
    """Problems that would break writing or shooting. Empty list = usable."""
    problems = []
    keys = [c["key"] for c in card["characters"]]
    if not 2 <= len(keys) <= 5:
        problems.append(f"need 2 to 5 characters, got {len(keys)}")
    if len(set(keys)) != len(keys):
        problems.append("character keys must be unique")
    problems += [f"character key {k!r} must be an uppercase cue name" for k in keys if not _KEY.match(k)]
    voices = [c["voice"] for c in card["characters"]]
    if len(set(voices)) != len(voices):
        problems.append("two characters share a voice")
    if len(card["beats"]) != 5:
        problems.append(f"need exactly 5 beats, got {len(card['beats'])}")
    if len(card["scenes"]) != n_scenes:
        problems.append(f"need exactly {n_scenes} scenes, got {len(card['scenes'])}")
    for i, s in enumerate(card["scenes"], 1):
        unknown = [k for k in s["speakers"] + s["also_present"] if k not in keys]
        if unknown:
            problems.append(f"scene {i} names characters not in the cast: {unknown}")
        if not s["location"].strip():
            problems.append(f"scene {i} has no location")
    return problems


def scene_card(scene: dict) -> dict:
    """The writer's scene card (scripts/writer/fountain.scene_card's fields) for one story-card scene."""
    heading = f"{scene['int_ext']}. {scene['location'].strip().upper()} - {scene['time_of_day']}"
    return {"heading": heading, "int_ext": scene["int_ext"], "time_of_day": scene["time_of_day"],
            "location": scene["location"].strip().upper(), "speakers": scene["speakers"],
            "also_present": [k for k in scene["also_present"] if k not in scene["speakers"]],
            "opening": scene["opening"].strip(), "words": WORDS_FOR_LENGTH[scene["length"]],
            "length": scene["length"]}


def story_card(client, state: dict, ledger: Ledger | None = None) -> dict:
    if not state.get("picked"):
        raise ValueError("pick a premise first")
    length = LENGTHS[state["preferences"]["length"]]
    system = CARD_SYSTEM.replace("{n_scenes}", str(length["scenes"])).replace("{screen_time}", length["screen_time"])
    user = _brief(state) + "\n\nVOICES\n" + _voice_list() + "\n\nWrite the story card."
    messages = [{"role": "user", "content": user}]
    card = ask(client, step="story_card", system=system, messages=messages, schema=CARD_SCHEMA,
               effort=EFFORT, max_tokens=16000, ledger=ledger)
    problems = check_card(card, length["scenes"])
    if problems:   # one repair: show the card and what is wrong with it
        fix = (user + "\n\nYOUR DRAFT CARD HAD THESE PROBLEMS\n" + "\n".join(f"- {p}" for p in problems)
               + "\n\nWrite the corrected story card.")
        card = ask(client, step="story_card_repair", system=system, messages=[{"role": "user", "content": fix}],
                   schema=CARD_SCHEMA, effort=EFFORT, max_tokens=16000, ledger=ledger)
        problems = check_card(card, length["scenes"])
        if problems:
            raise StoryError("story card still has problems after one repair: " + "; ".join(problems))
    for i, s in enumerate(card["scenes"], 1):
        s["scene_id"] = f"S{i:02d}"
        s["card"] = scene_card(s)
        s["heading"] = s["card"]["heading"]
    state["story"] = card
    return card
