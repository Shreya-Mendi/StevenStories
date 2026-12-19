"""
Shot-scale vocabulary for the shotcheck stage.

We train and grade on five classes named after MovieShots (Rao et al., ECCV 2020), because the shot
planner and the image generator speak that vocabulary, and the grader has to answer in the same
words:

    ECS extreme close-up   CS close-up   MS medium shot   FS full shot   LS long shot

trailerShotScale already uses exactly these five codes. ShotBench (Vchitect/ShotBench, 2025) uses
seven, mapped below. Medium Close Up goes to CS and Medium Wide to FS: both are the "in between"
framings, and the FS definition below covers knees-up as well as whole body, so the two datasets ask
the same question. That mapping is an assumption, logged in docs/decisions.md.

Coarse 3-class map (close / medium / wide) matches the breakdown stage's shot head, so a planned
"close" shot from the text side can be checked against the image side directly.
"""

SCALE5 = ["ECS", "CS", "MS", "FS", "LS"]

SCALE3 = ["close", "medium", "wide"]
SCALE5_TO_SCALE3 = {"ECS": "close", "CS": "close", "MS": "medium", "FS": "wide", "LS": "wide"}

# ShotBench shot-size answers (checked in data/raw/shotbench/test.tsv on 2026-10-16).
SHOTBENCH_TO_SCALE5 = {
    "Extreme Close Up": "ECS",
    "Close Up": "CS",
    "Medium Close Up": "CS",
    "Medium": "MS",
    "Medium Wide": "FS",
    "Wide": "LS",
    "Extreme Wide": "LS",
}

# Written by a grader that could not be parsed into a class (the VLM). Always scored as wrong.
UNPARSED = "unparsed"

# One line per class, used in the VLM prompt.
DEFINITIONS = {
    "ECS": "extreme close-up: a detail fills the frame, such as eyes, a mouth, a hand or a small object.",
    "CS": "close-up: a face, or a head and shoulders down to the chest, fills most of the frame.",
    "MS": "medium shot: a person seen from about the waist up.",
    "FS": "full shot: a person seen from about the knees up or the whole body, filling most of the frame height.",
    "LS": "long shot: people look small in a wide view of the place, or tiny in a landscape.",
}


def shotbench_to_scale5(answer: str) -> str | None:
    """A ShotBench answer to one of our classes.

    Some answers list two framings ("Close Up, Medium Close Up"). If both land in the same class of
    ours, that class is the label; if they span two classes the frame is ambiguous for our task and
    None is returned (the frame is dropped). Unknown text also returns None.
    """
    parts = [p.strip() for p in str(answer).split(",") if p.strip()]
    mapped = {SHOTBENCH_TO_SCALE5.get(p) for p in parts}
    if not parts or None in mapped or len(mapped) != 1:
        return None
    return mapped.pop()


def scale5_to_scale3(label: str) -> str:
    """ECS/CS -> close, MS -> medium, FS/LS -> wide. Anything else (UNPARSED) passes through."""
    return SCALE5_TO_SCALE3.get(label, label)
