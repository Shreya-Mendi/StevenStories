"""
Screenplay parsing and labeling rules for the breakdown stage.

One MovieSum screenplay (XML) becomes a list of text units with labels:
  - unit text: action lines and dialogue only. No headings, transitions or camera words, because
    story prose from the write stage has none of them and the model must not learn them as cues.
  - boundary: 1 on the first unit of each scene (from the <scene> tag).
  - int_ext / tod: scene-level labels parsed from the heading (stage_direction) text.
  - shot: close / medium / wide weak label on an action unit that carried a camera direction.

Rules come from the data look on 2026-10-15 (data/outputs/breakdown_data_report.json):
every stage_direction is a heading, intercut, shot heading or transition; 32% of action
elements carry Penn Treebank tokenization artifacts (-LRB-, spaced punctuation) that dialogue
does not.
"""

import re
import xml.etree.ElementTree as ET

# --- scene heading labels -------------------------------------------------------------------

_IE = re.compile(r"\b(INT\.?\s*/\s*EXT|EXT\.?\s*/\s*INT|I\s*/\s*E)\b", re.I)
_INT = re.compile(r"\b(INT|INTERIOR)\b", re.I)
_EXT = re.compile(r"\b(EXT|EXTERIOR)\b", re.I)
_DAY = ["DAY", "MORNING", "AFTERNOON", "DAWN", "SUNRISE", "NOON", "A.M."]
_NIGHT = ["NIGHT", "EVENING", "DUSK", "SUNSET", "TWILIGHT", "MIDNIGHT", "P.M."]
_CARRY = ["CONTINUOUS", "LATER", "SAME", "MOMENTS", "CONTINUED"]


def heading_int_ext(heading: str) -> str | None:
    """INT, EXT or INT/EXT if the heading says so anywhere, else None."""
    if _IE.search(heading):
        return "INT/EXT"
    has_int, has_ext = bool(_INT.search(heading)), bool(_EXT.search(heading))
    if has_int and has_ext:
        return "INT/EXT"
    if has_int:
        return "INT"
    if has_ext:
        return "EXT"
    return None


def heading_time_of_day(heading: str) -> str | None:
    """DAY, NIGHT, CARRY (continuous / later: inherits the previous scene) or None."""
    s = heading.upper()
    for label, words in (("CARRY", _CARRY), ("NIGHT", _NIGHT), ("DAY", _DAY)):
        if any(re.search(rf"(?<![A-Z]){re.escape(w)}(?![A-Z])", s) for w in words):
            return label
    return None


# --- text cleaning --------------------------------------------------------------------------

_PTB = re.compile(r"-LRB-|-RRB-| \.(\s|$)| ,| 's\b|``|''")


def has_ptb_artifacts(text: str) -> bool:
    return bool(_PTB.search(text))


def detokenize(text: str) -> str:
    """Undo Penn Treebank tokenization. Only applied to text that shows PTB artifacts."""
    if not has_ptb_artifacts(text):
        return re.sub(r"\s+", " ", text).strip()
    t = (text.replace("-LRB-", "(").replace("-RRB-", ")").replace("-LSB-", "[")
         .replace("-RSB-", "]").replace("-LCB-", "{").replace("-RCB-", "}"))
    t = re.sub(r"``\s*", '"', t)
    t = re.sub(r"\s*''", '"', t)
    t = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", t, flags=re.I)
    t = re.sub(r" ([.,;:!?%)\]}])", r"\1", t)
    t = re.sub(r"([(\[{$]) ", r"\1", t)
    t = re.sub(r"(\w) - (\w)", r"\1-\2", t)
    return re.sub(r"\s+", " ", t).strip()


_TRANSITION = re.compile(
    r"\b(CUT TO|SMASH CUT( TO)?|MATCH CUT( TO)?|JUMP CUT( TO)?|DISSOLVE TO|FADE (IN|OUT|TO( BLACK)?)"
    r"|BACK TO SCENE|CONTINUED|CONT'D|OMITTED|INTERCUT( WITH)?|END (OF )?FLASHBACK|FLASHBACK)\s*[:.]?"
)
# Multiword transitions are unambiguous in any case ("Cut to:", "Dissolve to"). The leak audit of
# 2026-10-15 found lowercase forms the caps-only pattern missed, and TF-IDF lowercases everything.
# Single words (CONTINUED, OMITTED) stay caps-only so "She continued walking" survives.
_TRANSITION_ANYCASE = re.compile(
    r"\b(cut (back )?to|smash cut( to)?|match cut( to)?|jump cut( to)?|dissolve to|fade (in|out|to)( black)?"
    r"|back to scene)\b\s*[:.]?", re.I)
_CAMERA_ANYCASE = re.compile(
    r"\b(extreme close[ -]?up|close shot|wide shot|medium shot|long shot|establishing shot|tracking shot"
    r"|two[ -]shot|angle on|new angle|reverse angle)\b\s*[:\-.]*\s*", re.I)
_SHOT_ANYCASE = [("close", re.compile(r"\b(extreme close[ -]?up|close shot)\b", re.I)),
                 ("medium", re.compile(r"\bmedium shot\b", re.I)),
                 ("wide", re.compile(r"\b(wide shot|long shot|establishing shot)\b", re.I))]


def strip_screenplay_cues(text: str) -> tuple[str, int, int]:
    """Remove transitions and camera directions in any case. Returns (text, n_transition, n_camera)."""
    t, n1 = _TRANSITION.subn(" ", text)
    t, n2 = _TRANSITION_ANYCASE.subn(" ", t)
    t, n3 = _CAMERA_WORDS.subn(" ", t)
    t, n4 = _CAMERA_ANYCASE.subn(" ", t)
    return t, n1 + n2, n3 + n4

# Shot-scale weak labels. Checked in order; first match wins. Capitals only: screenplays write
# camera directions in caps, and lowercase matches were "a frying pan" or "close up the shop".
_SHOT_SCALE = [
    ("close", re.compile(r"\bEXTREME CLOSE[ -]?(UP|ON|SHOT)?\b|\bE\.?C\.?U\.?\b")),
    ("medium", re.compile(r"\bMED(IUM|\.)? (CLOSE[ -]?)?(SHOT|ON)\b|\bMCU\b|^\s*MEDIUM\b")),
    ("close", re.compile(r"\bCLOSE[ -]?(ON|UP|SHOT)\b|\bCLOSEUP\b|\bC\.?U\.?\b")),
    ("wide", re.compile(r"\bWIDE (SHOT|ANGLE|ON)\b|^\s*WIDE\b|\bLONG SHOT\b|\bESTABLISHING( SHOT)?\b")),
]
# All camera vocabulary removed from input text, labeled or not.
_CAMERA_WORDS = re.compile(
    r"^\s*(MEDIUM|WIDE)\b\s*[:\-.]*\s*|\b(EXTREME CLOSE[ -]?(UP|ON|SHOT)?|MED(IUM|\.)? (CLOSE[ -]?)?(SHOT|ON)|CLOSE[ -]?(ON|UP|SHOT)"
    r"|CLOSEUP|WIDE (SHOT|ANGLE|ON)|LONG SHOT|ESTABLISHING( SHOT)?|ANGLE ON|NEW ANGLE"
    r"|REVERSE ANGLE|TWO[ -]SHOT|P\.?O\.?V\.?|INSERT|TRACKING( SHOT)?|TRACK WITH|PUSH(ING)? IN"
    r"|DOLLY( IN| OUT)?|PAN(S|NING)?( TO| WITH| UP| DOWN)?|CRANE( UP| DOWN| SHOT)?|AERIAL( SHOT)?"
    r"|OVER[ -]THE[ -]SHOULDER|ZOOM( IN| OUT)?|E\.?C\.?U\.?|MCU|C\.?U\.?|O\.?T\.?S\.?)\b\s*[:\-.]*\s*"
)


def shot_label(text: str) -> str | None:
    for label, rx in _SHOT_SCALE + _SHOT_ANYCASE:
        if rx.search(text):
            return label
    return None


def clean_action(text: str) -> tuple[str, str | None, dict]:
    """Detokenize, take the shot weak label, strip transitions and camera words.

    Returns (clean_text, shot_label, counts) where counts records what was removed.
    """
    counts = {"ptb": int(has_ptb_artifacts(text)), "transition": 0, "camera": 0}
    t = detokenize(text)
    shot = shot_label(t)
    t, counts["transition"], counts["camera"] = strip_screenplay_cues(t)
    t = re.sub(r"\s+", " ", t).strip()
    # Trim what removed camera words leave behind ("CLOSE ON: the letter" -> ": the letter"),
    # but keep sentence-final punctuation.
    t = re.sub(r"^[\s\-:.,]+", "", t)
    t = re.sub(r"[\s\-:]+$", "", t)
    return t, shot, counts


# --- one screenplay -------------------------------------------------------------------------

# MovieSum's parser sometimes tags a scene heading as a <character> (about 2.5% of train
# boundaries). Those are real scene changes the <scene> tags missed.
_HEADING_START = re.compile(r"^\s*(INT\.?\s*/\s*EXT|EXT\.?\s*/\s*INT|I\s*/\s*E|INTERIOR|EXTERIOR|INT|EXT)\b[.\s-]")
# Shooting-script revision marks, stored as a literal backslash-asterisk.
_REVISION = re.compile(r"\s*\\\*\s*")


def parse_screenplay(script_xml: str) -> dict:
    """Turn one MovieSum <script> into units and labels.

    Returns {"units": [{"text", "kind", "scene", "boundary", "shot"}],
             "scenes": [{"int_ext", "tod"}], "counts": {...}}.
    A heading mistagged as <character> starts a new scene, and the text after it is action.
    Scenes that end up with no units (heading only) are skipped.
    """
    root = ET.fromstring(script_xml)
    units, scenes = [], []
    counts = {"ptb": 0, "transition": 0, "camera": 0, "dropped_empty_scenes": 0,
              "headings_tagged_as_character": 0}
    last_tod = [None]

    def resolve(heading: str):
        int_ext = heading_int_ext(heading) if heading else None
        tod = heading_time_of_day(heading) if heading else None
        if tod == "CARRY":
            tod = last_tod[0]
        elif tod is not None:
            last_tod[0] = tod
        return int_ext, tod

    def flush(buf, int_ext, tod):
        if not buf:
            counts["dropped_empty_scenes"] += 1
            return
        idx = len(scenes)
        scenes.append({"int_ext": int_ext, "tod": tod})
        for i, u in enumerate(buf):
            units.append({**u, "scene": idx, "boundary": int(i == 0)})

    def add_action(buf, text):
        clean, shot, c = clean_action(text)
        for k in ("ptb", "transition", "camera"):
            counts[k] += c[k]
        if clean:
            buf.append({"text": clean, "kind": "action", "shot": shot})

    for sc in root.findall("scene"):
        heading = " ".join((e.text or "") for e in sc if e.tag == "stage_direction")
        int_ext, tod = resolve(heading)
        buf, speaker, speaker_is_heading = [], None, False
        for e in sc:
            text = _REVISION.sub(" ", e.text or "").strip()
            if e.tag == "scene_description":
                add_action(buf, text)
            elif e.tag == "character":
                if _HEADING_START.match(text):
                    counts["headings_tagged_as_character"] += 1
                    flush(buf, int_ext, tod)
                    int_ext, tod = resolve(text)
                    buf, speaker, speaker_is_heading = [], None, True
                else:
                    speaker = re.sub(r"\s*\(.*?\)\s*", "", detokenize(text)).strip()
                    speaker = _TRANSITION.sub("", speaker).strip()
                    speaker_is_heading = False
            elif e.tag == "dialogue":
                if speaker_is_heading:
                    add_action(buf, text)
                    continue
                line, n_tr, n_cam = strip_screenplay_cues(detokenize(text))
                counts["transition"] += n_tr
                counts["camera"] += n_cam
                line = re.sub(r"\s+", " ", line).strip()
                if line:
                    who = f"{speaker}: " if speaker else ""
                    buf.append({"text": f'{who}"{line}"', "kind": "dialogue", "shot": None})
            # stage_direction (headings, transitions) and parenthetical never reach the input.
        flush(buf, int_ext, tod)
    return {"units": units, "scenes": scenes, "counts": counts}
