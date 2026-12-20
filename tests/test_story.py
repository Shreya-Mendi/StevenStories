"""Story stages (interview, screenplay, shot plan) on a fake Claude client: no network, no cost."""

import json

import pandas as pd
import pytest

from scripts.stills import shot_list
from scripts.story import interview, make_story, screenplay, shot_plan
from scripts.story.claude import MODEL, FakeClient, Ledger, StoryError, ask
from scripts.writer.retrieval import CardIndex
from scripts.writer.score import NGramIndex

FOUNTAIN = """INT. LIGHTHOUSE KITCHEN - NIGHT

Rain on the window. ODA (70s) lifts the lid of a steaming pot.

ODA
(whispering)
You came out round.

The little bun blinks up at her.

PIP
Ma?

ODA
Eat first. Then talk.
"""


def premise(title):
    return {"title": title, "logline": f"{title} logline", "genres": ["family"], "tone": "warm",
            "setting": "a lighthouse", "hook": "a bun wakes up",
            "characters": [{"name": "Oda", "role": "keeper"}, {"name": "Pip", "role": "bun"}],
            "beats": ["a", "b", "c", "d", "e"]}


def card(speakers=("ODA", "PIP"), voices=("en-GB-SoniaNeural", "en-US-AnaNeural"), n_scenes=1):
    chars = [{"key": k, "name": k.title(), "title": "", "role": "lead", "gender": "female",
              "description": f"{k} look", "anime_tags": ["short hair"], "tag_noun": f"the {k.lower()}",
              "voice": v, "recurring": True} for k, v in zip(("ODA", "PIP"), voices)]
    scenes = [{"int_ext": "INT", "location": "lighthouse kitchen", "time_of_day": "NIGHT", "title": "Steam",
               "setting": "a kitchen", "setting_tags": ["kitchen"], "summary": "A bun wakes up.",
               "speakers": list(speakers), "also_present": [], "opening": "Rain on the window.",
               "length": "short"} for _ in range(n_scenes)]
    return {"title": "The Round One", "logline": "A keeper and a bun.", "genres": ["family"], "tone": "warm",
            "look": "warm lamplight", "characters": chars, "beats": ["1", "2", "3", "4", "5"], "scenes": scenes}


def tiny_index():
    rows = []
    for i, (loc, text) in enumerate([("KITCHEN", "INT. KITCHEN - NIGHT\n\nA pot boils at night."),
                                     ("KITCHEN", "INT. KITCHEN - NIGHT\n\nShe stirs the pot at night."),
                                     ("HARBOR", "EXT. HARBOR - DAY\n\nBoats rock in the day.")]):
        c = {"heading": text.split("\n")[0], "location": loc, "opening": text.split("\n")[-1],
             "speakers": [], "length": "short"}
        rows.append({"film": f"film{i}", "imdb_id": f"tt{i}", "scene_idx": i, "card": json.dumps(c), "target": text})
    return CardIndex(pd.DataFrame(rows), {})


def shots_reply(groups):
    def build(request):
        return {"shots": [{"beat": f"shot {i}", "characters": ["ODA"], "scale": scale, "angle": "eye_level",
                           "lens": "50mm", "lighting": "lamp", "composition": "center", "camera_move": "static",
                           "mood": "warm", "grammar": "coverage", "line_numbers": g, "duration_s": 2.0, "people_in_frame": 1}
                          for i, (g, scale) in enumerate(zip(groups, ["LS", "CS", "ECS", "MS"]))]}
    return build


def story_state(fake):
    state = interview.new_state("a bun wakes up", mode="anime")
    fake.replies[:0] = [{"premises": [premise("One"), premise("Two")]}, {"pinned_down": True, "questions": []},
                        card()]
    interview.pitch(fake, state)
    interview.pick(state, [1])
    assert interview.next_questions(fake, state) is None
    interview.story_card(fake, state)
    return state


# --- the client -------------------------------------------------------------------------------

def test_ask_sends_the_agreed_settings_and_prices_the_call():
    fake, ledger = FakeClient([{"ok": 1}]), Ledger()
    out = ask(fake, step="t", system="s", messages=[{"role": "user", "content": "u"}],
              schema={"type": "object"}, effort="high", max_tokens=100, ledger=ledger)
    req = fake.requests[0]
    assert out == {"ok": 1}
    assert req["model"] == MODEL == "claude-opus-5-5" and "thinking" not in req
    assert req["output_config"]["effort"] == "high" and req["output_config"]["format"]["type"] == "json_schema"
    assert req["fallbacks"] == "default" and req["betas"] == ["server-side-fallback-2026-07-01"]
    assert ledger.dollars == pytest.approx((1000 * 4 + 500 * 20) / 1e6)


def test_refusal_cutoff_and_bad_json_raise_but_are_still_logged():
    ledger = Ledger()
    fake = FakeClient([({"x": 1}, "refusal"), ({"x": 1}, "max_tokens"), "not json"])
    for _ in range(3):
        with pytest.raises(StoryError):
            ask(fake, step="t", system="s", messages=[], schema={}, effort="low", max_tokens=10, ledger=ledger)
    assert [c.stop_reason for c in ledger.calls] == ["refusal", "max_tokens", "end_turn"]


def test_unknown_fallback_model_has_no_price():
    ledger = Ledger()
    ask(FakeClient([{"a": 1}], model="claude-unknown"), step="t", system="s", messages=[], schema={},
        effort="low", max_tokens=10, ledger=ledger)
    assert ledger.calls[0].dollars is None and ledger.dollars == 0


# --- interview --------------------------------------------------------------------------------

def test_new_state_rejects_bad_picker_options():
    for kw in ({"mode": "cartoon"}, {"length": "feature"}, {"genres": ["nope"]}, {"audience": "kids"},
               {"n_premises": 9}):
        with pytest.raises(ValueError):
            interview.new_state("idea", **kw)


def test_pitch_more_blend_questions_and_card():
    fake = FakeClient([
        {"premises": [premise(f"A{i}") for i in range(4)]},
        {"premises": [premise(f"B{i}") for i in range(4)]},
        {"pinned_down": False, "questions": [{"question": "Ending?", "suggested_answer": "bittersweet"}]},
        {"pinned_down": True, "questions": []},
        card(),
    ])
    state = interview.new_state("a bun wakes up", mode="anime", tone="warm", genres=["family"], n_premises=4)
    interview.pitch(fake, state)
    interview.pitch(fake, state)                                  # "more"
    assert "EARLIER PREMISES" in fake.requests[1]["messages"][0]["content"]
    assert "A0" in fake.requests[1]["messages"][0]["content"]
    interview.pick(state, [2, 6], note="keep it in one kitchen")  # blend A1 and B1
    assert [p["title"] for p in state["picked"]["premises"]] == ["A1", "B1"]
    assert interview.next_questions(fake, state)[0]["question"] == "Ending?"
    interview.answer(state, "")
    assert state["rounds"][0]["answer"].startswith("Go with your suggested")
    assert interview.next_questions(fake, state) is None
    story = interview.story_card(fake, state)
    assert "BLENDED" in fake.requests[4]["messages"][0]["content"]
    assert story["scenes"][0]["scene_id"] == "S01"
    assert story["scenes"][0]["heading"] == "INT. LIGHTHOUSE KITCHEN - NIGHT"
    assert story["scenes"][0]["card"]["words"] == interview.WORDS_FOR_LENGTH["short"]
    assert {r["output_config"]["effort"] for r in fake.requests} == {"medium"}


def test_questions_stop_after_the_last_round():
    fake = FakeClient([{"pinned_down": False, "questions": [{"question": "q", "suggested_answer": "a"}]}] * 3)
    state = interview.new_state("idea")
    state["batches"] = [[premise("One")]]
    interview.pick(state, [1])
    for _ in range(interview.MAX_ROUNDS):
        assert interview.next_questions(fake, state)
        interview.answer(state, "yes")
    assert interview.next_questions(fake, state) is None and len(fake.requests) == 3


def test_story_card_repairs_once_then_gives_up():
    state = interview.new_state("idea")
    state["batches"] = [[premise("One")]]
    interview.pick(state, [1])
    bad = card(speakers=("ODA", "GHOST"))
    fixed = interview.story_card(FakeClient([bad, card()]), state)
    assert fixed["scenes"][0]["speakers"] == ["ODA", "PIP"]
    with pytest.raises(StoryError):
        interview.story_card(FakeClient([bad, card(voices=("en-GB-SoniaNeural", "en-GB-SoniaNeural"))]), state)
    assert interview.check_card(card(n_scenes=2), 1) == ["need exactly 1 scenes, got 2"]


# --- screenplay -------------------------------------------------------------------------------

def test_write_scene_uses_examples_repairs_format_and_measures_copying():
    fake = FakeClient([])
    state = story_state(fake)
    fake.replies += [{"fountain": "Rain on the window.\n\nODA\nHello."}, {"fountain": FOUNTAIN}]
    scene = state["story"]["scenes"][0]
    w = screenplay.write_scene(fake, state["story"], scene, "", tiny_index())
    prompt = fake.requests[-2]["messages"][0]["content"]
    assert "EXAMPLE SCENES FROM ACCLAIMED SCREENPLAYS" in prompt and "SCENE CARD" in prompt
    assert "This is the first scene." in prompt
    assert fake.requests[-1]["output_config"]["effort"] == "high"
    assert w["repaired"] and w["format"]["valid"] and w["fidelity"]["speakers_covered"] == 1.0
    assert 0.0 <= w["copy_rate_examples"] <= 1.0 and len(w["examples"]) == 3


def test_copy_rate_catches_a_copied_scene():
    corpus = NGramIndex(["one two three four five six seven eight nine ten"])
    assert corpus.copy_rate("one two three four five six seven eight nine ten") == 1.0
    assert corpus.copy_rate("a completely different scene with its own words entirely here") == 0.0


# --- shot plan --------------------------------------------------------------------------------

def test_dialogue_lines_are_numbered_in_order():
    lines = shot_plan.dialogue_lines(FOUNTAIN)
    assert [(l["n"], l["speaker"], l["text"]) for l in lines] == [
        (1, "ODA", "You came out round."), (2, "PIP", "Ma?"), (3, "ODA", "Eat first. Then talk.")]


def test_plan_scene_repairs_line_order_and_fixes_durations():
    fake = FakeClient([])
    state = story_state(fake)
    fake.replies += [shots_reply([[1], [3], [2]]), shots_reply([[], [1], [2, 3]])]
    scene = state["story"]["scenes"][0]
    shots = shot_plan.plan_scene(fake, state["story"], scene, FOUNTAIN, "one_scene")
    assert "YOUR DRAFT PLAN HAD THESE PROBLEMS" in fake.requests[-1]["messages"][0]["content"]
    assert [s["id"] for s in shots] == ["S01_01", "S01_02", "S01_03"]
    assert [s["coarse"] for s in shots] == ["wide", "close", "close"]
    assert shots[0]["duration_s"] == 2.0 and not shots[0]["duration_adjusted"]
    assert shots[2]["duration_s"] == pytest.approx(round(5 / 2.5 + 0.6 * 2, 1)) and shots[2]["duration_adjusted"]
    assert shots[1]["duration_s"] == 3.0                     # a voiced shot holds at least 3 s
    assert shots[0]["time_of_day"] == "NIGHT" and shots[0]["int_ext"] == "INT"


def test_check_shots_rejects_missing_repeated_and_out_of_order_lines():
    lines = shot_plan.dialogue_lines(FOUNTAIN)
    mk = lambda groups: [{"characters": [], "line_numbers": g, "people_in_frame": 1} for g in groups]
    assert shot_plan.check_shots(mk([[1], [2], [3]]), lines, ["ODA"]) == []
    assert shot_plan.check_shots(mk([[1], [2]]), lines, ["ODA"])
    assert shot_plan.check_shots(mk([[1, 1], [2], [3]]), lines, ["ODA"])
    assert shot_plan.check_shots(mk([[2], [1], [3]]), lines, ["ODA"]) == [
        "lines must be voiced in script order across the shots"]
    crowd = mk([[1], [2], [3]]); crowd[0]["people_in_frame"] = 40
    assert shot_plan.check_shots(crowd, lines, ["ODA"]) == ["shot 1 people_in_frame must be 0 to 12"]


def test_assembled_story_loads_in_the_stills_code(tmp_path):
    fake = FakeClient([])
    state = story_state(fake)
    scene = state["story"]["scenes"][0]
    fake.replies += [{"fountain": FOUNTAIN}, shots_reply([[1], [2], [3]])]
    written = [screenplay.write_scene(fake, state["story"], scene, "", tiny_index())]
    shots = shot_plan.plan_scene(fake, state["story"], scene, written[0]["fountain"], "one_scene")
    path = tmp_path / "story.json"
    path.write_text(json.dumps(shot_plan.assemble_story(state, written, shots)))
    story = shot_list.load_story(path)
    assert all(all(f in s for f in shot_list.SHOT_FIELDS) for s in story["shots"])
    assert shot_list.scene_of(story["shots"][0], story)["fountain"].startswith("INT. LIGHTHOUSE KITCHEN")
    assert shot_list.recurring_cast(story) == ["ODA"]       # in 2+ shots; PIP is in none
    assert story["characters"]["PIP"]["voice"] == "en-US-AnaNeural"
    assert set(s["grammar"] for s in story["shots"]) <= set(shot_list.GRAMMAR)
    assert [s["people_in_frame"] for s in story["shots"]] == [1, 1, 1]


# --- the command line ---------------------------------------------------------------------------

def test_cli_runs_every_step_on_a_fake_client(tmp_path, monkeypatch, capsys):
    fake = FakeClient([
        {"premises": [premise("One"), premise("Two")]},
        {"premises": [premise("Three")]},
        {"pinned_down": False, "questions": [{"question": "Ending?", "suggested_answer": "sweet"}]},
        {"pinned_down": True, "questions": []},
        card(),
        {"fountain": FOUNTAIN},
        shots_reply([[1], [2], [3]]),
    ])
    saved = []
    monkeypatch.setattr(make_story, "STORIES", tmp_path)
    monkeypatch.setattr(make_story, "client", lambda: fake)
    monkeypatch.setattr(make_story, "save_results", lambda name, **kw: saved.append((name, kw)))
    monkeypatch.setattr(screenplay, "scene_index", tiny_index)
    monkeypatch.setattr(screenplay, "corpus_ngrams", lambda: NGramIndex(["unrelated words only here at all"]))
    run = lambda *args: make_story.main([*args, "--slug", "test-run"])
    run("new", "--idea", "a bun wakes up", "--mode", "anime", "--premises", "2")
    run("more")
    run("pick", "3")
    run("answer", "make it sweet")
    run("write")
    run("plan")
    out = capsys.readouterr().out
    assert "3. Three" in out and "Ending?" in out and "S01_03" in out
    story = json.loads((tmp_path / "test-run" / "story.json").read_text())
    assert len(story["shots"]) == 3 and story["mode"] == "anime"
    name, kw = saved[-1]
    assert name == "story_test-run_run" and kw["n"] == {"calls": 7, "scenes": 1, "shots": 3}
    assert kw["metrics"]["dollars"] == pytest.approx(7 * 0.014)
