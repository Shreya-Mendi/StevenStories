"""
Every number the writer sees, said as a plain sentence. Her product rule: "Surface model uncertainty in
human terms, never raw scores." So no probabilities, cosines or rates go to the browser, only words, and
the few counts that are already human (words in a scene, seconds on screen, dollars).
"""

from __future__ import annotations

import math
import re

from scripts.stills.shot_list import SCALES

SIZE_WORDS = {"ECS": "extreme close-up", "CS": "close-up", "MS": "medium shot", "FS": "full shot",
              "LS": "long shot"}
SIZE_PLURAL = {"ECS": "extreme close-ups", "CS": "close-ups", "MS": "medium shots", "FS": "full shots",
               "LS": "long shots"}
MOVE_WORDS = {"static": "camera holds still", "dolly_in": "camera pushes in", "dolly_out": "camera pulls back",
              "dolly_left": "camera slides left", "dolly_right": "camera slides right",
              "jib_up": "camera rises", "jib_down": "camera comes down", "pan_left": "camera turns left",
              "pan_right": "camera turns right", "tilt_up": "camera tilts up", "tilt_down": "camera tilts down"}
LENGTH_RANGE = {"short": "under 60 words", "medium": "60 to 250 words", "long": "over 250 words"}
FORMAT_ERRORS = {"no_heading": "it has no scene heading", "extra_heading": "it has more than one scene heading",
                 "empty": "it is empty", "cue_without_dialogue": "a character name has no line under it"}

# The framing check is "sure" when the shot size it reads gets at least this share of its belief.
# A plain cut-off of my choosing (2026-12-19, logged in docs/decisions.md), not a tuned value.
SURE = 0.6

STEP_GROUPS = (("pitch", "Premises"), ("questions", "Questions"), ("story_card", "Story card"),
               ("write", "Script"), ("shots", "Shot plan"))


def money(dollars: float | None) -> str:
    if dollars is None:
        return "price unknown"
    if dollars == 0:
        return "$0.00"
    if dollars < 0.005:
        return "under a cent"
    return f"${dollars:.2f}"


def step_group(step: str) -> str:
    for prefix, label in STEP_GROUPS:
        if step.startswith(prefix):
            return label
    return step.replace("_", " ").capitalize()


def cost_summary(calls: list[dict]) -> dict:
    """Total and per-step cost from the ledger rows in state.json, in dollars and in words."""
    groups: dict[str, dict] = {}
    for c in calls:
        g = groups.setdefault(step_group(c["step"]), {"dollars": 0.0, "calls": 0, "unpriced": 0, "seconds": 0.0})
        g["calls"] += 1
        g["seconds"] += c.get("seconds") or 0.0
        if c.get("dollars") is None:
            g["unpriced"] += 1
        else:
            g["dollars"] += c["dollars"]
    steps = []
    for label, g in groups.items():
        words = f"{money(g['dollars'])} over {g['calls']} call{'s' * (g['calls'] != 1)}"
        if g["unpriced"]:
            words += f" ({g['unpriced']} at a price we do not know)"
        steps.append({"step": label, "dollars": round(g["dollars"], 4), "calls": g["calls"],
                      "seconds": round(g["seconds"], 1), "words": words})
    total = round(sum(g["dollars"] for g in groups.values()), 4)
    n = len(calls)
    words = (f"Claude has cost {money(total)} for this story so far, over {n} call{'s' * (n != 1)}."
             if n else "No Claude calls yet, so nothing spent.")
    return {"dollars": total, "calls": n, "words": words, "steps": steps}


def step_cost(calls: list[dict], label: str) -> str | None:
    for s in cost_summary(calls)["steps"]:
        if s["step"] == label:
            return f"This step: {s['words']}."
    return None


def _per_hundred(rate: float) -> str:
    k = round(rate * 100)
    return "fewer than 1 in 100" if k == 0 else f"about {k} in 100"


def copy_words(rate_examples, rate_corpus, n_examples: int) -> list[str]:
    """The copy rate (share of 8-word runs found verbatim elsewhere) as sentences."""
    out = []
    if rate_examples is None or (isinstance(rate_examples, float) and math.isnan(rate_examples)):
        if n_examples == 0:
            out.append("You wrote this scene, so no example scenes were involved.")
    elif rate_examples == 0:
        out.append(f"None of its 8-word runs appear in the {n_examples} example scenes Claude was shown.")
    else:
        out.append(f"{_per_hundred(rate_examples).capitalize()} of its 8-word runs also appear in the "
                   f"example scenes Claude was shown. Worth a read before you use it.")
    if rate_corpus is None or (isinstance(rate_corpus, float) and math.isnan(rate_corpus)):
        out.append("It was not checked against the full screenplay library on this machine.")
    elif rate_corpus == 0:
        out.append("None appear anywhere in the screenplay library either, so nothing was copied.")
    else:
        out.append(f"{_per_hundred(rate_corpus).capitalize()} of its 8-word runs appear somewhere in the "
                   f"screenplay library.")
    return out


def script_checks(written: dict, scene_card: dict | None) -> list[dict]:
    """The format check, card fidelity and copy rate for one scene, as {ok, text} lines."""
    fmt, fid = written["format"], written["fidelity"]
    checks = []
    if fmt["valid"]:
        text = "Reads as a proper screenplay page."
        if written.get("repaired"):
            text += " It took Claude one fix-up pass to get there."
        checks.append({"ok": True, "text": text})
    else:
        problems = [FORMAT_ERRORS.get(e, e.replace("_", " ")) for e in fmt["errors"]]
        if not fmt["heading_match"]:
            problems.append("the heading differs from the story card")
        checks.append({"ok": False, "text": "Does not read as a proper screenplay page yet: " + "; ".join(problems) + "."})
    speakers = (scene_card or {}).get("speakers") or []
    if speakers:
        k = round(fid["speakers_covered"] * len(speakers))
        if k == len(speakers):
            checks.append({"ok": True, "text": "Everyone the story card says speaks gets a line."})
        else:
            checks.append({"ok": False, "text": f"Only {k} of the {len(speakers)} people the story card says speak "
                                                f"get a line."})
    checks.append({"ok": bool(fid["heading_match"]),
                   "text": "The scene heading matches the story card." if fid["heading_match"]
                   else "The scene heading differs from the story card."})
    length = (scene_card or {}).get("length")
    if length:
        if fid["length_match"]:
            checks.append({"ok": True, "text": f"It runs {fid['words']} words, which fits the {length} scene the "
                                               f"card asked for."})
        else:
            checks.append({"ok": False, "text": f"It runs {fid['words']} words; the card asked for {_a(length)} scene "
                                                f"({LENGTH_RANGE[length]})."})
    for t in copy_words(written.get("copy_rate_examples"), written.get("copy_rate_corpus"),
                        len(written.get("examples") or [])):
        copied = "also appear" in t or "appear somewhere" in t
        checks.append({"ok": not copied, "text": t})
    return checks


def _a(noun: str) -> str:
    return ("an " if noun[0] in "aeiou" else "a ") + noun


def framing_words(planned: str, probs: dict[str, float]) -> dict:
    """What the shotcheck model read in a still, against the planned size, in words.

    verdict: match (same size), close (neighbouring size), wider, tighter. "sure" when the size it read
    has at least SURE of its belief; otherwise the sentence says the check is not sure."""
    read = max(probs, key=probs.get)
    sure = probs[read] >= SURE
    p, q = SCALES.index(planned), SCALES.index(read)
    plan, seen = SIZE_WORDS[planned], SIZE_WORDS[read]
    if p == q:
        verdict = "match"
        text = (f"Matches the planned {plan}." if sure
                else f"Probably matches the planned {plan}, but the check is not sure.")
    else:
        if abs(p - q) == 1:
            verdict = "close"
            side = "a bit wider" if q > p else "a bit tighter"
            text = f"Close to plan: looks {side} than the planned {plan}, more like {_a(seen)}."
        else:
            verdict = "wider" if q > p else "tighter"
            text = f"Looks {verdict} than planned: reads as {_a(seen)}, the plan was {_a(plan)}."
        if not sure:
            text += " The check is not sure about this one."
    return {"verdict": verdict, "sure": sure, "read_as": read, "text": text}


def grader_track_record(accuracy_5: float | None, accuracy_3: float | None, n: int | None, what: str) -> str | None:
    """One sentence on how often the framing check agreed with people on held-out frames."""
    if accuracy_5 is None or not n:
        return None
    text = (f"On {n} held-out {what} it named the exact shot size {_per_hundred(accuracy_5)} times")
    if accuracy_3 is not None:
        text += f", and got close, medium or wide right {_per_hundred(accuracy_3)} times"
    return text + "."


def shots_summary(shots: list[dict]) -> str:
    n, secs = len(shots), sum(s["duration_s"] for s in shots)
    counts = [(SIZE_PLURAL[c] if k != 1 else SIZE_WORDS[c], k) for c in SCALES
              for k in [sum(s["scale"] == c for s in shots)] if k]
    sizes = ", ".join(f"{k} {w}" for w, k in counts)
    return f"{n} shots, {round(secs, 1):g} seconds on screen: {sizes}."


def reference_words(fallback: str | None, candidates: int | None, scale: str) -> str | None:
    if fallback is None:
        return None
    match = {"exact": "Same shot size and the same number of people as planned.",
             "near": "Same shot size; the number of people is off by one.",
             "any": "Same shot size; no frame of this size had a close number of people."}[fallback]
    if candidates:
        match += f" Picked from {candidates} trailer {SIZE_PLURAL[scale]} for how well it fits the beat."
    return match


def failure_words(exc: BaseException) -> str:
    """Why a step failed, without a stack trace."""
    from scripts.story.claude import StoryError
    name = type(exc).__name__
    if name == "ClaudeOffline":
        return "Claude is not connected on this machine, so this step cannot run."
    if isinstance(exc, StoryError):
        msg = str(exc)
        if "declined" in msg:
            return "Claude declined this request."
        if "cut off" in msg:
            return "Claude's answer was cut off before it finished."
        if "not JSON" in msg or "not a JSON" in msg:
            return "Claude's answer came back garbled."
        if "after one repair" in msg:
            return "Claude's draft still failed the checks after one fix-up pass."
        if "no usable premises" in msg:
            return "Claude did not pitch any usable premises."
        return "Claude's answer could not be used."
    if name in ("APIConnectionError", "APITimeoutError", "ConnectError", "ConnectionError"):
        return "Claude could not be reached. Check the internet connection."
    if name in ("AuthenticationError", "PermissionDeniedError"):
        return "Claude did not accept the API key."
    if name == "RateLimitError":
        return "Claude is busy right now. Try again in a minute."
    if name in ("InternalServerError", "OverloadedError", "APIStatusError", "ServiceUnavailableError"):
        return "Claude had a problem on its side. Try again in a minute."
    if isinstance(exc, ValueError):
        return re.sub(r"\s+", " ", str(exc)).strip().capitalize() + "."
    return "Something went wrong in this step."
