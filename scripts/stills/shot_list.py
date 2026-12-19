"""
The frozen shot list the stills and animate bake-offs are scored on, and the shot vocabulary.

data/examples/eval_shots.json holds one original mystery, 10 scenes x 5 shots, with a recurring cast
of four whose looks never change, so character consistency can be measured across shots.

Vocabulary:
  - scale: the MovieShots classes, so the shotcheck CV model can grade generated frames.
    ECS extreme close-up, CS close-up, MS medium, FS full, LS long.
  - coarse: close / medium / wide, the breakdown stage's weak labels. ECS and CS are close, MS is
    medium, FS and LS are wide.
  - camera_move: the first seven match LTX-2's official camera LoRAs (decisions.md 2026-10-15);
    pans and tilts can only be prompted.
"""

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL_SHOTS = ROOT / "data" / "examples" / "eval_shots.json"

SCALES = ("ECS", "CS", "MS", "FS", "LS")
COARSE = {"ECS": "close", "CS": "close", "MS": "medium", "FS": "wide", "LS": "wide"}
ANGLES = ("eye_level", "low", "high", "overhead", "dutch")
LENSES = ("24mm", "35mm", "50mm", "85mm", "135mm")
CAMERA_MOVES = ("static", "dolly_in", "dolly_out", "dolly_left", "dolly_right", "jib_up", "jib_down",
                "pan_left", "pan_right", "tilt_up", "tilt_down")
LTX2_LORA_MOVES = CAMERA_MOVES[:7]
TIMES_OF_DAY = ("DAY", "NIGHT")
INT_EXT = ("INT", "EXT")
GRAMMAR = ("establishing", "coverage", "reaction", "insert", "clue", "red_herring",
           "interrogation_shot", "interrogation_reverse", "reveal")

SHOT_FIELDS = ("id", "scene_id", "beat", "characters", "scale", "coarse", "angle", "lens", "lighting",
               "composition", "camera_move", "mood", "time_of_day", "int_ext", "grammar")


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def load_story(path: str | Path = EVAL_SHOTS) -> dict:
    """The whole eval set: version, characters, scenes, shots, video_subset. Cached; do not mutate."""
    return _load(str(path))


def shots_by_id(story: dict) -> dict[str, dict]:
    return {s["id"]: s for s in story["shots"]}


def scene_of(shot: dict, story: dict) -> dict:
    return next(sc for sc in story["scenes"] if sc["scene_id"] == shot["scene_id"])


def recurring_cast(story: dict) -> list[str]:
    return [cid for cid, c in story["characters"].items() if c.get("recurring")]
