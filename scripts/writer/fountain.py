"""
Fountain screenplay format for the writer stage.

Two jobs:
  1. moviesum_to_scenes: one MovieSum screenplay (XML) -> master scenes, each a heading plus a list of
     (kind, text) elements, cleaned. These are the writer's training targets.
  2. to_fountain / parse_fountain: write a scene as Fountain text and read it back. The parser is
     also the format validator for the writer's own output.

Fountain (https://fountain.io/syntax) is the plain-text screenplay standard. We use the subset that
MovieSum scripts contain: scene headings, action, character cues with extensions, parentheticals,
dialogue and transitions.

Rules from the writer data look of 2026-12-09 (619 acclaimed films, 84,995 raw scenes):
  - A master scene starts only at a heading with INT or EXT in it. MovieSum also splits scenes on shot
    and secondary headings ("CLOSE - BRODY", "HALLWAY": 3,853 of them); those stay inside the current
    scene as a capitalised action line, the way real scripts write them.
  - Headings tagged as <character> (1,339) open a new scene; the text after them is action.
  - Cue extensions split into parentheticals ("( V.O . )", "( CONT 'D . )") go back on the cue line.
    V.O., O.S. and O.C. are kept; CONT'D and MORE are page-break debris and are dropped.
  - Penn Treebank spacing (49.9% of action, 1.3% of dialogue) is undone with the breakdown detokenizer.
  - Camera directions and transitions are KEPT in action: unlike the breakdown input, they are part
    of what a screenplay looks like.
"""

import re
import xml.etree.ElementTree as ET

from scripts.breakdown.screenplay import (_HEADING_START, _REVISION, _TRANSITION, detokenize,
                                          heading_int_ext, heading_time_of_day)

KINDS = ("action", "character", "parenthetical", "dialogue", "transition")

# The breakdown detokenizer only runs on text it detects as PTB-tokenized, and its contraction test is
# lowercase, so all-caps text keeps "SOMERSET 'S". Fixed here rather than there, so the built
# breakdown dataset does not change under it.
_CONTRACTION = re.compile(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", re.I)


def _detok(text: str) -> str:
    """detokenize, plus two gaps it leaves when a line has no ' .' or ' ,' to trigger it:
    caps contractions and a space before ! ? ; : at the end of a word."""
    t = _CONTRACTION.sub(r"\1", detokenize(text))
    return re.sub(r"(\w) ([!?;:]+)(?=\s|$)", r"\1\2", t)

# --- headings -------------------------------------------------------------------------------

_SCENE_NUM_LEAD = re.compile(r"^\s*(\d+[A-Z]?|[A-Z]\d*)\s+(?=(INT|EXT|I/E|INTERIOR|EXTERIOR)\b)")
_SCENE_NUM_TRAIL = re.compile(r"\s+\d+[A-Z]?\s*$")
# Fountain's own heading test: these prefixes followed by a dot or a space, any case.
_FOUNTAIN_HEADING = re.compile(r"^(INT\.?/EXT|EXT\.?/INT|INT|EXT|EST|I/E)[.\s]", re.I)


def normalize_heading(text: str) -> str:
    """'INT.  AMTRACK TRAIN -- EARLY EVENING' -> 'INT. AMTRACK TRAIN - EARLY EVENING'."""
    t = _detok(_REVISION.sub(" ", text)).upper()
    t = re.sub(r"^[^A-Z0-9]+", "", t)  # OCR junk before the heading (". INT. HOUSE", ".-., 124 EXT.")
    t = re.sub(r"\s*-{2,}\s*", " - ", t)
    t = _SCENE_NUM_LEAD.sub("", t)
    t = _SCENE_NUM_TRAIL.sub("", t)
    t = re.sub(r"\s+", " ", t).strip(" -")
    return re.sub(r"^(INT|EXT)\.?\s+", lambda m: m.group(1) + ". ", t)


def is_master_heading(heading: str) -> bool:
    return bool(heading) and heading_int_ext(heading) is not None


# For films that never write INT/EXT (JFK: "LOUISIANA HIGHWAY - DAY", Shrek: "NIGHT - NEAR SHREK'S
# HOME"), any heading opens a scene except these: camera shots, transitions, bare "SCENE 12" labels.
_SHOT_HEADING = re.compile(
    r"^(FULL|CLOSE|CLOSER|MED(IUM)?|LONG|WIDE|TWO|THREE|GROUP|PANNING|TRACKING|MOVING|DOLLY|TRUCKING|INSERT"
    r"|ANGLE|NEW ANGLE|REVERSE|POV|P\.O\.V|CLOSEUP|CLOSE-UP|EXTREME|E\.?C\.?U|M\.?C\.?U|C\.?U|OVERHEAD|AERIAL"
    r"|HIGH ANGLE|LOW ANGLE|SERIES OF SHOTS|MONTAGE|BACK TO SCENE)\b|^\S+( \S+)? SHOT\b")
_NOT_A_SCENE = re.compile(r"^(CUT|FADE|DISSOLVE|SMASH|MATCH|INTERCUT|TIME CUT|WIPE|THE END|END)\b|^SCENE\b[\s\d]*$")


def is_fallback_heading(heading: str) -> bool:
    return (bool(re.search(r"[A-Z]{2}", heading)) and not _SHOT_HEADING.match(heading)
            and not _NOT_A_SCENE.match(heading))


# --- cues and parentheticals ----------------------------------------------------------------

_EXT_MAP = {"VO": "V.O.", "V0": "V.O.", "OS": "O.S.", "OC": "O.C."}
_DROP_EXT = {"CONTD", "CONT", "CONTINUED", "CONTINUING", "MORE"}


def _ext_key(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def _norm_ext(inner: str) -> str | None:
    key = _ext_key(inner)
    if not key or key in _DROP_EXT:
        return None
    return _EXT_MAP.get(key, re.sub(r"\s+", " ", inner).strip(" .").upper())


def parse_cue(text: str) -> tuple[str, list[str]]:
    """'SOMERSET ( CONT 'D . )' -> ('SOMERSET', []); 'MILLS (V.0.)' -> ('MILLS', ['V.O.'])."""
    t = _detok(_REVISION.sub(" ", text))
    name = _TRANSITION.sub(" ", t.split("(")[0])
    name = re.sub(r"\s+", " ", name).strip(" :.-").upper()
    name = re.sub(r"^[^A-Z0-9]+", "", name)  # OCR junk ("!AMIE", "'RANI"); a leading ! forces action
    exts = [e for e in (_norm_ext(p) for p in re.findall(r"\(([^()]*)", t)) if e]
    return name, exts


def cue_line(name: str, exts: list[str]) -> str:
    return " ".join([name, *[f"({e})" for e in dict.fromkeys(exts)]])


def cue_name(cue: str) -> str:
    return cue.lstrip("@").split("(")[0].strip()


def classify_parenthetical(text: str) -> tuple[str, str | None]:
    """('ext', 'V.O.') | ('drop', None) | ('paren', '(beat)')."""
    t = _detok(_REVISION.sub(" ", text)).strip()
    inner = t[1:] if t.startswith("(") else t
    inner = inner[:-1] if inner.endswith(")") else inner
    key = _ext_key(inner)
    if not key or key in _DROP_EXT:
        return "drop", None
    if key in _EXT_MAP:
        return "ext", _EXT_MAP[key]
    return "paren", f"({re.sub(r'[\s.]+$', '', inner.strip())})"


# --- action ---------------------------------------------------------------------------------

_DEBRIS = re.compile(r"\(MORE\)|\(CONT(INUED|'D)\)|\bCONTINUED\s*:?|\bOMITTED\b|\bCONT'D\b")
_TRANSITION_LINE = re.compile(
    r"^(CUT( BACK)? TO|SMASH CUT( TO)?|MATCH CUT( TO)?|JUMP CUT( TO)?|TIME CUT( TO)?|DISSOLVE( TO)?"
    r"|FADE (IN|OUT|TO( BLACK)?)|WIPE TO|BACK TO SCENE|INTERCUT( WITH)?)\s*[:.]?$")


def clean_action(text: str) -> str:
    t = _detok(_REVISION.sub(" ", text))
    t = _DEBRIS.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def as_transition(text: str) -> str | None:
    t = text.strip().upper()
    return t if len(t) <= 30 and _TRANSITION_LINE.match(t) else None


# --- MovieSum XML -> scenes -----------------------------------------------------------------

def moviesum_to_scenes(script_xml: str, any_heading: bool = False) -> tuple[list[dict], dict]:
    """Returns (scenes, counts). Each scene is {"heading": str | None, "elements": [(kind, text)]}.

    The first scene has heading None when the script has text before its first heading.
    any_heading=True is the fallback for films that do not write INT/EXT: every heading that is not a
    camera shot, transition or bare scene label opens a scene.
    """
    root = ET.fromstring(script_xml)
    counts = dict.fromkeys(["xml_scenes", "master_headings", "secondary_merged", "empty_headings",
                            "headings_tagged_as_character", "ext_attached", "ext_dropped",
                            "cue_repeated_after_action", "cue_without_dialogue", "long_cue_to_action",
                            "dialogue_without_any_cue"], 0)
    scenes = [{"heading": None, "elements": []}]
    state = {"last_cue": None, "heading_char": False}

    def els():
        return scenes[-1]["elements"]

    def in_block() -> bool:
        return bool(els()) and els()[-1][0] in ("character", "parenthetical", "dialogue")

    def new_scene(heading):
        counts["master_headings"] += 1
        scenes.append({"heading": heading, "elements": []})
        state["last_cue"], state["heading_char"] = None, False

    def add_action(text):
        t = clean_action(text)
        if not t:
            return
        tr = as_transition(t)
        els().append(("transition", tr) if tr else ("action", t))

    for sc in root.findall("scene"):
        counts["xml_scenes"] += 1
        for e in sc:
            raw = _REVISION.sub(" ", e.text or "").strip()
            if e.tag == "stage_direction":
                h = normalize_heading(raw)
                if is_master_heading(h) or (any_heading and is_fallback_heading(h)):
                    new_scene(h)
                elif h:
                    counts["secondary_merged"] += 1
                    add_action(h)
                else:
                    counts["empty_headings"] += 1
            elif e.tag == "character":
                if _HEADING_START.match(raw):
                    counts["headings_tagged_as_character"] += 1
                    new_scene(normalize_heading(raw))
                    state["heading_char"] = True
                    continue
                name, exts = parse_cue(raw)
                if not name:
                    continue
                if len(name) > 40:
                    counts["long_cue_to_action"] += 1
                    add_action(raw)
                    continue
                state["heading_char"] = False
                state["last_cue"] = name
                els().append(("character", cue_line(name, exts)))
            elif e.tag == "parenthetical":
                kind, val = classify_parenthetical(raw)
                if kind == "ext" and els() and els()[-1][0] == "character":
                    counts["ext_attached"] += 1
                    name, exts = parse_cue(els()[-1][1])
                    els()[-1] = ("character", cue_line(name, exts + [val]))
                elif kind in ("drop", "ext"):
                    counts["ext_dropped"] += 1
                elif in_block():
                    els().append(("parenthetical", val))
                else:
                    add_action(val)
            elif e.tag == "dialogue":
                text = re.sub(r"\s+", " ", _TRANSITION.sub(" ", _detok(raw))).strip()
                if not text:
                    continue
                if state["heading_char"]:
                    add_action(text)
                    continue
                if re.fullmatch(r"\([^()]*\)", text):
                    if in_block():
                        els().append(("parenthetical", text))
                    continue
                if not in_block():
                    if state["last_cue"] is None:
                        counts["dialogue_without_any_cue"] += 1
                        add_action(text)
                        continue
                    counts["cue_repeated_after_action"] += 1
                    els().append(("character", state["last_cue"]))
                # "(laughs) Okay." would read back as one parenthetical: split the note off first.
                while (m := re.match(r"^(\([^()]*\))\s*(.+)$", text)):
                    els().append(("parenthetical", m.group(1)))
                    text = m.group(2)
                if els()[-1][0] == "dialogue":
                    els()[-1] = ("dialogue", els()[-1][1] + " " + text)
                else:
                    els().append(("dialogue", text))
            elif e.tag == "scene_description":
                add_action(raw)

    for s in scenes:
        s["elements"], dropped = _fix_orphan_cues(s["elements"])
        counts["cue_without_dialogue"] += dropped
    if scenes[0]["heading"] is None and not scenes[0]["elements"]:
        scenes.pop(0)
    return scenes, counts


def _fix_orphan_cues(elements):
    """A cue with no dialogue or parenthetical after it is not a cue; keep its text as action."""
    out, n = [], 0
    for i, (kind, text) in enumerate(elements):
        nxt = elements[i + 1][0] if i + 1 < len(elements) else None
        if kind == "character" and nxt not in ("parenthetical", "dialogue"):
            n += 1
            out.append(("action", text))
        else:
            out.append((kind, text))
    return out, n


# --- Fountain writer and parser -------------------------------------------------------------

def _is_caps(s: str) -> bool:
    return any(c.isalpha() for c in s) and not any(c.islower() for c in s)


def _force_action(text: str) -> str:
    """Prefix '!' when Fountain would read an action line as something else."""
    risky = (_FOUNTAIN_HEADING.match(text) or text[:1] in "!@>~=#" or text.startswith("[[")
             or (text.startswith(".") and not text.startswith(".."))
             or (_is_caps(text) and text.endswith("TO:")))
    return "!" + text if risky else text


def heading_line(heading: str) -> str:
    return heading if _FOUNTAIN_HEADING.match(heading) else "." + heading


def to_fountain(heading: str, elements: list[tuple[str, str]]) -> str:
    lines = [heading_line(heading), ""] if heading else []
    i = 0
    while i < len(elements):
        kind, text = elements[i]
        if kind == "character":
            name = cue_name(text)
            lines.append(text if any(c.isalpha() for c in name) else "@" + text)
            i += 1
            while i < len(elements) and elements[i][0] in ("parenthetical", "dialogue"):
                lines.append(elements[i][1])
                i += 1
            lines.append("")
            continue
        if kind == "transition":
            lines += [text if text.endswith("TO:") else ">" + text, ""]
        else:
            lines += [_force_action(text), ""]
        i += 1
    return "\n".join(lines).rstrip() + "\n"


def parse_fountain(text: str) -> dict:
    """Fountain text for one scene -> {"heading", "elements", "errors"}. Errors make the scene invalid."""
    blocks, cur = [], []
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.strip():
            cur.append(line.strip())
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)

    heading, elements, errors = None, [], []
    for bi, lines in enumerate(blocks):
        first = lines[0]
        is_heading = (_FOUNTAIN_HEADING.match(first) or (first.startswith(".") and not first.startswith("..")))
        if is_heading and len(lines) == 1 and not first.startswith("!"):
            h = first[1:].strip() if first.startswith(".") else first
            if heading is None and bi == 0:
                heading = h
            else:
                errors.append("extra_heading")
                elements.append(("action", h))
        elif first.startswith("!"):
            elements.append(("action", " ".join([first[1:], *lines[1:]]).strip()))
        elif first.startswith(">") and not first.endswith("<") and len(lines) == 1:
            elements.append(("transition", first[1:].strip()))
        elif len(lines) == 1 and _is_caps(first) and first.endswith("TO:"):
            elements.append(("transition", first))
        elif len(lines) >= 2 and (first.startswith("@") or _is_caps(cue_name(first))):
            elements.append(("character", first.lstrip("@")))
            for ln in lines[1:]:
                if ln.startswith("(") and ln.endswith(")"):
                    elements.append(("parenthetical", ln))
                elif elements[-1][0] == "dialogue":
                    elements[-1] = ("dialogue", elements[-1][1] + " " + ln)
                else:
                    elements.append(("dialogue", ln))
            if elements[-1][0] == "character":
                errors.append("cue_without_dialogue")
        else:
            elements.append(("action", " ".join(lines)))
    if heading is None:
        errors.append("no_heading")
    if not elements:
        errors.append("empty")
    return {"heading": heading, "elements": elements, "errors": errors}


# --- scene cards ----------------------------------------------------------------------------

_LOC_PREFIX = re.compile(r"^(INT\.?\s*/\s*EXT|EXT\.?\s*/\s*INT|I\s*/\s*E|INTERIOR|EXTERIOR|INT|EXT)[.\s]*")


def heading_location(heading: str) -> str:
    """'INT. HARBOR OFFICE - NIGHT' -> 'HARBOR OFFICE'."""
    parts = _LOC_PREFIX.sub("", heading).split(" - ")
    if len(parts) > 1 and heading_time_of_day(parts[-1]):
        parts = parts[:-1]
    return " - ".join(p.strip() for p in parts if p.strip())


def scene_words(elements) -> tuple[int, int]:
    """(all words, dialogue words) in a scene's elements."""
    total = sum(len(t.split()) for _, t in elements)
    dialogue = sum(len(t.split()) for k, t in elements if k == "dialogue")
    return total, dialogue


def scene_card(heading: str, elements, tod: str | None, film_cast: list[str]) -> dict:
    """The outline beat a scene is written from. Built from the scene by rules, no language model."""
    speakers = list(dict.fromkeys(cue_name(t) for k, t in elements if k == "character"))
    action = " ".join(t for k, t in elements if k == "action")
    silent = [n for n in film_cast if n not in speakers
              and re.search(rf"\b({re.escape(n)}|{re.escape(n.title())})\b", action)]
    first_action = next((t for k, t in elements if k == "action"), "")
    opening = " ".join(re.split(r"(?<=[.!?])\s+", first_action)[0].split()[:30])
    words, dlg = scene_words(elements)
    return {"heading": heading, "int_ext": heading_int_ext(heading), "time_of_day": tod,
            "location": heading_location(heading), "speakers": speakers, "also_present": silent,
            "opening": opening, "words": words,
            "length": "short" if words < 60 else "medium" if words <= 250 else "long",
            "dialogue_share": round(dlg / words, 2) if words else 0.0}
