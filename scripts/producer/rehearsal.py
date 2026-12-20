"""
Rehearsal mode: the whole app runs on a scripted stand-in for Claude (scripts/story/claude.FakeClient),
$0 and offline, so the flow can be tested and demoed without an API key.

The stand-in answers by looking at the request's JSON schema (which step is asking) and the prompt
(the scene heading, cast keys and numbered lines it must use), so every reply passes the story stages'
own checks. The words are placeholders and the app labels them as rehearsal; no rehearsal number is ever
written to data/outputs/.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from scripts.story.claude import FakeClient
from scripts.writer.retrieval import CardIndex

REPLIES = 2000   # FakeClient pops one reply per call; plenty for a long session


def _premise(i: int) -> dict:
    titles = ["The Paper Boat Keeper", "Tea for the Lighthouse", "A Kite in the Kitchen", "Night Market Echo",
              "The Last Lantern", "Snow on the Ferry", "The Clockmaker's Cat", "Rain Bells"]
    t = titles[i % len(titles)]
    return {"title": t, "logline": f"Rehearsal premise {i + 1}: a small, warm story built around {t.lower()}.",
            "genres": ["family", "fantasy"], "tone": "warm and a little funny",
            "setting": "a small room by the sea", "hook": "something handmade comes to life",
            "characters": [{"name": "Mara", "role": "the maker"}, {"name": "Pip", "role": "the made thing"}],
            "beats": ["setup", "inciting moment", "turn", "climax", "resolution"]}


def _card(n_scenes: int) -> dict:
    chars = [
        {"key": "MARA", "name": "Mara", "title": "", "role": "protagonist", "gender": "female",
         "description": "woman in her sixties, short gray hair, round glasses, green knit sweater",
         "anime_tags": ["gray hair", "short hair", "glasses", "green sweater"], "tag_noun": "the woman in the green sweater",
         "voice": "en-GB-SoniaNeural", "recurring": True},
        {"key": "PIP", "name": "Pip", "title": "", "role": "deuteragonist", "gender": "nonbinary",
         "description": "palm-sized paper figure, folded from blue paper, two ink-dot eyes",
         "anime_tags": ["paper", "blue", "small"], "tag_noun": "the little blue paper figure",
         "voice": "en-US-AnaNeural", "recurring": True},
    ]
    scenes = [{"int_ext": "INT", "location": "WORKSHOP", "time_of_day": "DAY", "title": f"Scene {i + 1}",
               "setting": "a cluttered seaside workshop", "setting_tags": ["workshop", "window"],
               "summary": "Mara folds a paper figure and it wakes up.", "speakers": ["MARA", "PIP"],
               "also_present": [], "opening": "Sun through a salt-stained window.", "length": "short"}
              for i in range(n_scenes)]
    return {"title": "The Paper Boat Keeper", "logline": "A lonely maker folds a friend who has to leave.",
            "genres": ["family", "fantasy"], "tone": "warm", "look": "soft daylight, sea blues, paper whites",
            "characters": chars, "beats": ["setup", "inciting moment", "turn", "climax", "resolution"],
            "scenes": scenes}


def _fountain(prompt: str) -> str:
    heading = re.search(r"^Heading: (.+)$", prompt, re.M)
    speakers = re.search(r"^Speaking: (.+)$", prompt, re.M)
    heading = heading.group(1).strip() if heading else "INT. WORKSHOP - DAY"
    who = [s.strip() for s in speakers.group(1).split(",")] if speakers and speakers.group(1) != "nobody" else []
    lines = [heading, "", "Sun through a salt-stained window. Paper scraps everywhere."]
    for i, k in enumerate(who or []):
        lines += ["", k, "Is it morning already?" if i == 0 else "It is. Get up."]
    lines += ["", "A small paper figure stands up on the table and bows."]
    return "\n".join(lines) + "\n"


def _shots(prompt: str, schema: dict) -> dict:
    nums = [int(n) for n in re.findall(r"^(\d+)\. [A-Z]", prompt.split("NUMBERED LINES:")[-1], re.M)]
    cast = schema["properties"]["shots"]["items"]["properties"]["characters"]["items"]["enum"]
    first = cast[:1]
    shots = [{"beat": "The workshop in morning light, paper scraps on every surface.", "characters": first,
              "people_in_frame": len(first), "scale": "LS", "angle": "eye_level", "lens": "24mm",
              "lighting": "soft daylight", "composition": "wide, window at right", "camera_move": "jib_down",
              "mood": "quiet", "grammar": "establishing", "line_numbers": [], "duration_s": 3.0}]
    for k, n in enumerate(nums):
        shots.append({"beat": "A face reacts to what was just said.", "characters": cast[k % len(cast):][:1],
                      "people_in_frame": 1, "scale": ["MS", "CS"][k % 2], "angle": "eye_level", "lens": "50mm",
                      "lighting": "soft daylight", "composition": "centered", "camera_move": "static",
                      "mood": "warm", "grammar": "coverage", "line_numbers": [n], "duration_s": 3.0})
    shots.append({"beat": "The paper figure bows on the table.", "characters": cast[-1:], "people_in_frame": 0,
                  "scale": "ECS", "angle": "high", "lens": "135mm", "lighting": "soft daylight",
                  "composition": "figure centered", "camera_move": "dolly_in", "mood": "wonder",
                  "grammar": "insert", "line_numbers": [], "duration_s": 2.5})
    return {"shots": shots}


def respond(request: dict) -> dict:
    """One scripted reply, chosen by which step's schema the request carries."""
    props = request["output_config"]["format"]["schema"]["properties"]
    prompt = request["messages"][0]["content"]
    if "premises" in props:
        n = int(re.search(r"Pitch exactly (\d+) premises", prompt).group(1))
        start = prompt.count("\n- ") if "EARLIER PREMISES" in prompt else 0
        return {"premises": [_premise(start + i) for i in range(n)]}
    if "pinned_down" in props:
        if "ROUND 1 QUESTIONS" in prompt:
            return {"pinned_down": True, "questions": []}
        return {"pinned_down": False, "questions": [
            {"question": "How does the story end for Pip?", "suggested_answer": "Pip sails away on a paper boat."},
            {"question": "What does Mara keep?", "suggested_answer": "One folded crane on the windowsill."}]}
    if "look" in props:
        m = re.search(r"Scenes: exactly (\d+)", request["system"])
        return _card(int(m.group(1)) if m else 1)
    if "fountain" in props:
        return {"fountain": _fountain(prompt)}
    if "shots" in props:
        return _shots(prompt, request["output_config"]["format"]["schema"])
    raise ValueError("rehearsal client: unknown step")


def rehearsal_client() -> FakeClient:
    return FakeClient([respond] * REPLIES, usage=(0, 0))   # $0: rehearsal never shows a made-up cost


def rehearsal_examples() -> CardIndex:
    """Three made-up example scenes standing in for the acclaimed screenplay library."""
    texts = [("WORKSHOP", "INT. WORKSHOP - DAY\n\nA kettle whistles. Someone ignores it."),
             ("WORKSHOP", "INT. WORKSHOP - NIGHT\n\nA lamp hums over a cluttered bench."),
             ("HARBOR", "EXT. HARBOR - DAY\n\nGulls fight over a crust of bread.")]
    rows = []
    for i, (loc, text) in enumerate(texts):
        card = {"heading": text.split("\n")[0], "location": loc, "opening": text.split("\n")[-1], "speakers": [],
                "length": "short"}
        rows.append({"film": f"Rehearsal example {i + 1}", "imdb_id": f"rehearsal{i}", "scene_idx": i,
                     "card": json.dumps(card), "target": text})
    return CardIndex(pd.DataFrame(rows), {})
