"""
Run the story stages from the command line, one step at a time, with the state saved between steps in
stories/<slug>/state.json (so a step can be rerun, and the app can later drive the same functions).

    python -m scripts.story.make_story new    --slug S --idea "..." [--mode anime] [--length one_scene]
                                              [--tone "..."] [--genre family --genre fantasy]
                                              [--audience "all ages"] [--premises 4]
    python -m scripts.story.make_story more   --slug S              # pitch another batch of premises
    python -m scripts.story.make_story pick   --slug S 3 [5] [--note "..."]   # one premise, or blend two
    python -m scripts.story.make_story answer --slug S "..."        # answer the current questions
    python -m scripts.story.make_story card   --slug S              # write the story card now
    python -m scripts.story.make_story write  --slug S              # Fountain scenes
    python -m scripts.story.make_story plan   --slug S              # shots -> stories/S/story.json
    python -m scripts.story.make_story show   --slug S

Every step that calls Claude costs money and needs ANTHROPIC_API_KEY in the environment
(`set -a && source .env && set +a`). Each such step rewrites data/outputs/story_<slug>_run.json with
every call so far (model, effort, tokens, dollars, seconds) and the writing metrics.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

from scripts.story import interview, screenplay, shot_plan
from scripts.story.claude import MODEL, Call, Ledger
from src.almighty.runlog import save_results

ROOT = Path(__file__).resolve().parents[2]
STORIES = ROOT / "stories"
CODE = [ROOT / "scripts" / "story" / f for f in ("claude.py", "interview.py", "screenplay.py", "shot_plan.py",
                                               "make_story.py")]


def story_dir(slug: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", slug):
        raise SystemExit("slug: lowercase letters, digits, - and _ only")
    return STORIES / slug


def load(slug: str) -> tuple[dict, Ledger]:
    path = story_dir(slug) / "state.json"
    if not path.exists():
        raise SystemExit(f"no story {slug!r} yet; start it with `new`")
    state = json.loads(path.read_text())
    return state, Ledger([Call(**c) for c in state.get("calls", [])])


def save(slug: str, state: dict, ledger: Ledger):
    d = story_dir(slug)
    d.mkdir(parents=True, exist_ok=True)
    state["calls"] = ledger.rows()
    (d / "state.json").write_text(json.dumps(state, indent=2))
    metrics = {"dollars": ledger.dollars, "calls": len(ledger.calls),
               "seconds_in_calls": round(sum(c.seconds for c in ledger.calls), 1)}
    written = state.get("written") or []
    if written:
        metrics["scenes"] = [{"scene_id": w["scene_id"], "valid": w["format"]["valid"], "repaired": w["repaired"],
                              **{k: w["fidelity"][k] for k in ("speakers_covered", "heading_match",
                                                                "length_match", "words")},
                              "copy_rate_examples": round(w["copy_rate_examples"], 4),
                              "copy_rate_corpus": round(w.get("copy_rate_corpus", float("nan")), 4)}
                             for w in written]
    shots = state.get("shots") or []
    if shots:
        metrics["shots"] = {"count": len(shots), "seconds_on_screen": round(sum(s["duration_s"] for s in shots), 1),
                            "durations_adjusted": sum(s["duration_adjusted"] for s in shots),
                            "scales": {k: sum(s["scale"] == k for s in shots) for k in shot_plan.SCALES}}
    save_results(f"story_{slug}_run", stage="story", model=MODEL, split="none",
                 n={"calls": len(ledger.calls), "scenes": len(written), "shots": len(shots)}, metrics=metrics,
                 code_files=CODE, config={"preferences": state["preferences"], "idea": state["idea"],
                                          "efforts": {"interview": interview.EFFORT, "write": screenplay.EFFORT,
                                                      "shot_plan": shot_plan.EFFORT}},
                 extra={"calls": ledger.rows()})


def client():
    import anthropic
    return anthropic.Anthropic()


# --- printing ---------------------------------------------------------------------------------

def show_premises(state: dict, batch_start: int = 0):
    premises = interview.all_premises(state)
    for i, p in enumerate(premises[batch_start:], batch_start + 1):
        print(f"\n{i}. {p['title']}  [{', '.join(p['genres'])}; {p['tone']}]")
        print(f"   {p['logline']}")
        print(f"   Setting: {p['setting']}. Hook: {p['hook']}")
        print("   Characters: " + "; ".join(f"{c['name']} ({c['role']})" for c in p["characters"]))


def show_questions(questions):
    print("\nQuestions (answer in one message; anything you skip takes the suggestion):")
    for i, q in enumerate(questions, 1):
        print(f"  {i}. {q['question']}\n     suggested: {q['suggested_answer']}")


def show_card(card: dict):
    print(f"\n{card['title']}: {card['logline']}\nLook: {card['look']}")
    for c in card["characters"]:
        print(f"  {c['key']}: {c['name']}, {c['role']}; voice {c['voice']}\n     {c['description']}")
    for s in card["scenes"]:
        print(f"  {s['scene_id']} {s['heading']} ({s['length']}): {s['summary']}")


def cost_line(ledger: Ledger, before: float):
    print(f"\n[cost] this step ${ledger.dollars - before:.4f}, story so far ${ledger.dollars:.4f} "
          f"over {len(ledger.calls)} calls")


# --- steps ------------------------------------------------------------------------------------

def after_questions(c, state, ledger):
    questions = interview.next_questions(c, state, ledger)
    if questions:
        show_questions(questions)
        return
    print("\nThe story is pinned down. Writing the story card.")
    show_card(interview.story_card(c, state, ledger))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["new", "more", "pick", "answer", "card", "write", "plan", "show"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--slug", required=True)
    ap.add_argument("--idea", default="")
    ap.add_argument("--mode", default="live_action", choices=interview.MODES)
    ap.add_argument("--length", default="one_scene", choices=list(interview.LENGTHS))
    ap.add_argument("--tone", default="")
    ap.add_argument("--genre", action="append", default=[], choices=interview.GENRES)
    ap.add_argument("--audience", default="all ages", choices=interview.AUDIENCES)
    ap.add_argument("--premises", type=int, default=4)
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)

    if a.step == "new":
        if story_dir(a.slug).joinpath("state.json").exists():
            raise SystemExit(f"story {a.slug!r} exists; pick another slug")
        if not a.idea.strip():
            raise SystemExit("--idea is required")
        state = interview.new_state(a.idea, mode=a.mode, length=a.length, tone=a.tone, genres=a.genre,
                                    audience=a.audience, n_premises=a.premises)
        ledger = Ledger()
    else:
        state, ledger = load(a.slug)
    before = ledger.dollars

    try:
        if a.step in ("new", "more"):
            start = len(interview.all_premises(state))
            interview.pitch(client(), state, ledger)
            show_premises(state, start)
            print("\nPick one with `pick N`, blend two with `pick N M`, or see more with `more`.")
        elif a.step == "pick":
            interview.pick(state, [int(x) for x in a.rest], a.note)
            after_questions(client(), state, ledger)
        elif a.step == "answer":
            interview.answer(state, " ".join(a.rest))
            after_questions(client(), state, ledger)
        elif a.step == "card":
            show_card(interview.story_card(client(), state, ledger))
        elif a.step == "write":
            if not state.get("story"):
                raise SystemExit("no story card yet")
            t0 = time.time()
            state["written"] = screenplay.write_all(client(), state["story"], ledger,
                                                    ngrams=screenplay.corpus_ngrams())
            for w in state["written"]:
                print(f"\n--- {w['scene_id']} (valid {w['format']['valid']}, repaired {w['repaired']}, "
                      f"copy rate {w['copy_rate_examples']:.3f} vs examples, "
                      f"{w.get('copy_rate_corpus', float('nan')):.4f} vs corpus)\n{w['fountain']}")
            print(f"[write] {time.time() - t0:.0f} s")
        elif a.step == "plan":
            if not state.get("written"):
                raise SystemExit("no written scenes yet")
            scenes = {s["scene_id"]: s for s in state["story"]["scenes"]}
            shots = []
            for w in state["written"]:
                shots += shot_plan.plan_scene(client(), state["story"], scenes[w["scene_id"]], w["fountain"],
                                              state["preferences"]["length"], ledger)
            state["shots"] = shots
            story = shot_plan.assemble_story(state, state["written"], shots)
            path = story_dir(a.slug) / "story.json"
            path.write_text(json.dumps(story, indent=2))
            for s in shots:
                said = " | ".join(f"{l['speaker']}: {l['text']}" for l in s["lines"])
                print(f"{s['id']} {s['scale']:3} {s['camera_move']:11} {s['duration_s']:4.1f}s  {s['beat']}"
                      + (f"\n      voiced: {said}" if said else ""))
            print(f"\n{len(shots)} shots, {sum(s['duration_s'] for s in shots):.0f} s on screen -> {path}")
        elif a.step == "show":
            if state.get("story"):
                show_card(state["story"])
            elif state.get("picked"):
                print("Picked:", ", ".join(p["title"] for p in state["picked"]["premises"]))
                if state["rounds"]:
                    show_questions(state["rounds"][-1]["questions"])
            else:
                show_premises(state)
            print(f"\n[cost] story so far ${ledger.dollars:.4f} over {len(ledger.calls)} calls")
            return
    finally:
        if a.step != "show" and (a.step != "new" or state["batches"]):
            save(a.slug, state, ledger)
            cost_line(ledger, before)


if __name__ == "__main__":
    sys.exit(main())
