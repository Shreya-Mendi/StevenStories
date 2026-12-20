"""The app (main.py + scripts/producer) on a fake Claude: no network, no cost, nothing written to data/outputs."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
from scripts.producer import fallbacks, plain_words
from scripts.producer.desk import Settings, StoryDesk
from scripts.producer.framing import FramingCheck
from scripts.producer.rehearsal import rehearsal_client, rehearsal_examples
from scripts.stills import shot_list
from scripts.story import make_story, shot_plan
from scripts.story.claude import FakeClient
from scripts.writer.score import NGramIndex
from tests.test_story import FOUNTAIN, card, premise, shots_reply, tiny_index


def desk_for(tmp_path, replies=(), claude="rehearsal", **kw):
    fake = FakeClient(list(replies))
    desk = StoryDesk(Settings(home=tmp_path / "home", stories=tmp_path / "stories", claude=claude, inline=True),
                     client_factory=lambda: fake, examples_factory=tiny_index,
                     corpus_factory=lambda: NGramIndex(["unrelated words only here at all in this corpus"]), **kw)
    return desk, fake


@pytest.fixture
def no_run_json(monkeypatch):
    saved = []
    monkeypatch.setattr(make_story, "save_results", lambda name, **kw: saved.append((name, kw)))
    return saved


FLOW = [
    {"premises": [premise("One"), premise("Two")]},
    {"premises": [premise("Three")]},
    {"pinned_down": False, "questions": [{"question": "Ending?", "suggested_answer": "sweet"}]},
    {"pinned_down": True, "questions": []},
    card(),
    {"fountain": FOUNTAIN},
    shots_reply([[1], [2], [3]]),
]


# --- (a) the whole flow through the HTTP routes ---------------------------------------------------

def test_whole_flow_interview_card_write_plan_through_the_routes(tmp_path, no_run_json):
    desk, fake = desk_for(tmp_path, FLOW)
    http = TestClient(main.create_app(desk))

    assert http.get("/api/status").json()["claude"] == "rehearsal"
    assert http.get("/").status_code == 200 and "studio.js" in http.get("/").text
    assert http.get("/studio/studio.js").status_code == 200 and http.get("/studio/studio.css").status_code == 200

    v = http.post("/api/stories", json={"idea": "a bun wakes up", "mode": "anime", "premises": 2}).json()
    slug = v["slug"]
    assert slug == "a-bun-wakes-up" and v["stage"] == "premises" and [p["title"] for p in v["premises"]] == ["One", "Two"]
    v = http.post(f"/api/stories/{slug}/more").json()
    assert [p["n"] for p in v["premises"]] == [1, 2, 3] and v["premises"][2]["batch"] == 2

    v = http.post(f"/api/stories/{slug}/pick", json={"choices": [1, 3], "note": "one kitchen"}).json()
    assert v["stage"] == "questions" and v["open_round"] and v["picked"]["titles"] == ["One", "Three"]
    assert v["rounds"][0]["questions"][0]["suggested_answer"] == "sweet"

    v = http.post(f"/api/stories/{slug}/answer", json={"text": "1. Ending? Yes, as suggested: sweet"}).json()
    assert v["stage"] == "card" and v["card"]["scenes"][0]["heading"] == "INT. LIGHTHOUSE KITCHEN - NIGHT"
    assert v["voices"]["en-US-AnaNeural"].startswith("girl")

    v = http.post(f"/api/stories/{slug}/write").json()
    assert v["stage"] == "script" and v["error"] is None
    checks = [c["text"] for c in v["scenes"][0]["checks"]]
    assert "Reads as a proper screenplay page." in checks
    assert "Everyone the story card says speaks gets a line." in checks
    assert any("None of its 8-word runs appear in the 3 example scenes" in c for c in checks)
    assert v["scenes"][0]["elements"][0] == ["action", "Rain on the window. ODA (70s) lifts the lid of a steaming pot."]

    v = http.post(f"/api/stories/{slug}/plan", json={"by_rules": False}).json()
    assert v["stage"] == "shots" and [s["id"] for s in v["shots"]] == ["S01_01", "S01_02", "S01_03"]
    assert v["shots_summary"].startswith("3 shots,")
    first = v["shots"][0]
    assert first["size_words"] == "long shot" and first["move_words"] == "camera holds still"
    assert first["still_url"] is None and first["framing_state"] == "no_still" and first["reference"] is None
    story = shot_list.load_story(tmp_path / "stories" / slug / "story.json")
    assert len(story["shots"]) == 3 and story["mode"] == "anime"

    assert len(fake.requests) == len(FLOW)
    assert v["cost"]["calls"] == 7 and v["cost"]["dollars"] == pytest.approx(7 * 0.014)
    assert v["step_costs"]["Premises"] == "This step: $0.03 over 2 calls."
    assert no_run_json == []          # rehearsal numbers never reach data/outputs
    listed = http.get("/api/stories").json()
    assert listed[0]["slug"] == slug and listed[0]["stage"] == "shots" and listed[0]["title"] == "The Round One"


def test_connected_mode_saves_through_make_story_and_writes_the_run_json(tmp_path, monkeypatch, no_run_json):
    monkeypatch.setattr(make_story, "STORIES", make_story.STORIES)   # restored after the test
    desk, _ = desk_for(tmp_path, FLOW[:1], claude="connected")
    assert make_story.STORIES == tmp_path / "stories"
    slug = desk.create("a bun wakes up", premises=2)
    name, kw = no_run_json[-1]
    assert name == f"story_{slug}_run" and kw["n"]["calls"] == 1
    assert json.loads((tmp_path / "stories" / slug / "state.json").read_text())["calls"][0]["step"] == "pitch"


def test_rehearsal_client_passes_every_stage_check(tmp_path, no_run_json):
    desk = StoryDesk(Settings(home=tmp_path, stories=tmp_path / "stories", claude="rehearsal", inline=True))
    slug = desk.create("a keeper folds a paper friend", premises=3)
    desk.more(slug)
    desk.pick(slug, [1, 4])
    desk.answer(slug, "")
    desk.write(slug)
    desk.plan(slug)
    v = desk.view(slug)
    assert v["error"] is None and v["stage"] == "shots" and len(v["premises"]) == 6
    assert v["cost"]["dollars"] == 0 and "$0.00" in v["cost"]["words"]
    assert all(c["ok"] for c in v["scenes"][0]["checks"][:4])
    assert isinstance(rehearsal_client(), FakeClient) and len(rehearsal_examples().scenes) == 3


# --- fallbacks: the product works without Claude ---------------------------------------------------

def test_offline_pitch_fails_in_plain_words_and_offers_paste_your_own(tmp_path):
    desk = StoryDesk(Settings(home=tmp_path, stories=tmp_path / "stories", claude="offline", inline=True))
    http = TestClient(main.create_app(desk))
    v = http.post("/api/stories", json={"idea": "a bun wakes up"}).json()
    assert v["error"] == {"step": "pitch", "words": "Claude is not connected on this machine, so this step cannot run.",
                          "fallback": "paste_script"}
    assert v["stage"] == "premises" and v["premises"] == []


def test_pasted_script_with_no_interview_gets_checks_and_a_plan_by_rules(tmp_path):
    desk = StoryDesk(Settings(home=tmp_path, stories=tmp_path / "stories", claude="offline", inline=True),
                     corpus_factory=lambda: None)
    http = TestClient(main.create_app(desk))
    two = FOUNTAIN + "\nEXT. LIGHTHOUSE STEPS - LATER\n\nODA carries PIP outside.\n\nPIP\nBig sea.\n"
    v = http.post("/api/scripts", json={"fountain": two, "title": "Round One", "mode": "anime"}).json()
    assert v["stage"] == "script" and [s["scene_id"] for s in v["scenes"]] == ["S01", "S02"]
    assert v["card"]["scenes"][1]["time_of_day"] == "NIGHT"            # LATER carries the night over
    assert [c["key"] for c in v["card"]["characters"]] == ["ODA", "PIP"]
    checks = [c["text"] for c in v["scenes"][0]["checks"]]
    assert "Reads as a proper screenplay page." in checks and "You wrote this scene, so no example scenes were involved." in checks
    assert "It was not checked against the full screenplay library on this machine." in checks

    v = http.post(f"/api/stories/{v['slug']}/plan", json={"by_rules": True}).json()
    assert v["error"] is None and v["shot_plan_by"] == "rules"
    s1 = [s for s in v["shots"] if s["scene_id"] == "S01"]
    assert s1[0]["scale"] == "LS" and s1[0]["grammar"] == "establishing"
    assert [l["text"] for s in s1 for l in s["lines"]] == [l["text"] for l in shot_plan.dialogue_lines(FOUNTAIN)]
    assert [s["scale"] for s in s1[1:4]] == ["MS", "MS", "CS"]          # first line of a speaker medium, then close


def test_plan_by_rules_puts_voice_over_on_the_shot_before():
    story = {"characters": [{"key": "TETSUO", "name": "Tetsuo"}, {"key": "KENJI", "name": "Kenji"}], "look": "", "tone": ""}
    scene = {"scene_id": "S01", "heading": "INT. ROOM - DAY", "speakers": ["TETSUO", "KENJI"], "also_present": [],
             "card": {"time_of_day": "DAY", "int_ext": "INT"}}
    text = "INT. ROOM - DAY\n\nRain.\n\nHe dials.\n\nTETSUO\nIt's me.\n\nKENJI (V.O.)\nDad?\n"
    shots = fallbacks.plan_by_rules(story, scene, text)
    assert [s["lines"] for s in shots][1] == [{"speaker": "TETSUO", "text": "It's me."}, {"speaker": "KENJI", "text": "Dad?"}]
    assert shots[1]["beat"] == "He dials." and len(shots) == 2


def test_failed_write_offers_paste_and_failed_plan_offers_rules(tmp_path, no_run_json):
    replies = FLOW[:1] + [{"pinned_down": True, "questions": []}, card(),
                          ({"fountain": "x"}, "refusal"), ({"shots": []}, "refusal")]
    desk, _ = desk_for(tmp_path, replies)
    http = TestClient(main.create_app(desk))
    slug = http.post("/api/stories", json={"idea": "a bun", "premises": 2}).json()["slug"]
    http.post(f"/api/stories/{slug}/pick", json={"choices": [1]})
    v = http.post(f"/api/stories/{slug}/write").json()
    assert v["error"] == {"step": "write", "words": "Claude declined this request.", "fallback": "paste_scene"}
    assert v["cost"]["calls"] == 4                                      # the refused call is still on the bill

    v = http.post(f"/api/stories/{slug}/scenes/S01", json={"fountain": FOUNTAIN}).json()
    assert v["error"] is None and v["scenes"][0]["source"] == "writer"
    v = http.post(f"/api/stories/{slug}/plan").json()
    assert v["error"]["fallback"] == "plan_by_rules" and v["shots"] == []
    v = http.post(f"/api/stories/{slug}/plan", json={"by_rules": True}).json()
    assert v["error"] is None and len(v["shots"]) == 4


def test_bad_input_is_a_400_in_words_and_a_running_step_is_a_409(tmp_path):
    desk, _ = desk_for(tmp_path, FLOW[:1])
    http = TestClient(main.create_app(desk))
    slug = http.post("/api/stories", json={"idea": "a bun", "premises": 2}).json()["slug"]
    r = http.post(f"/api/stories/{slug}/pick", json={"choices": [9]})
    assert r.status_code == 400 and r.json()["detail"] == "Choices must be between 1 and 2."
    assert http.post("/api/stories", json={"idea": " "}).status_code == 400
    assert http.get("/api/stories/no-such-story").status_code == 404
    assert http.get("/api/stories/..%2F..%2Fetc").status_code == 404
    desk._lock(slug).acquire()
    assert http.post(f"/api/stories/{slug}/more").status_code == 409


# --- references, stills, films ---------------------------------------------------------------------

def made_story(tmp_path, desk):
    desk.from_script(FOUNTAIN, "Round One", "live_action")
    slug = desk.list()[0]["slug"]
    desk.plan(slug, by_rules=True)
    return slug


def test_references_show_depth_and_pose_never_the_trailer_frame(tmp_path):
    desk, _ = desk_for(tmp_path)
    slug = made_story(tmp_path, desk)
    home = tmp_path / "home"
    (home / "data/processed/reference/depth").mkdir(parents=True)
    Image.fromarray(np.full((432, 768), 128, np.uint8)).save(home / "data/processed/reference/depth/tt1_0001.png")
    kp = [[0.5, 0.3, 0.9]] * 134
    (home / "data/processed/reference/poses.jsonl").write_text(
        json.dumps({"ref_id": "tt1_0001", "people": [{"box": [0.4, 0.1, 0.6, 0.9], "score": 0.9, "main": True,
                                                      "keypoints": kp}]}) + "\n")
    raw = home / "data/raw/trailershotscale"
    raw.mkdir(parents=True)
    (raw / "tt1_0001.jpg").write_bytes(b"TRAILER PIXELS")
    (tmp_path / "stories" / slug / "references.json").write_text(json.dumps(
        {"S01_01": {"ref_id": "tt1_0001", "top5": ["tt1_0001"], "fallback": "near"}}))
    (home / "data/outputs").mkdir(parents=True)
    (home / "data/outputs" / f"reference_{slug}_queries.json").write_text(json.dumps(
        {"shots": [{"shot_id": "S01_01", "candidates": 412}]}))

    http = TestClient(main.create_app(desk))
    shot = http.get(f"/api/stories/{slug}").json()["shots"][0]
    ref = shot["reference"]
    assert ref["depth_url"] == "/api/reference/tt1_0001/depth" and ref["pose_url"] == "/api/reference/tt1_0001/pose"
    assert ref["words"] == ("Same shot size; the number of people is off by one. Picked from 412 trailer long shots "
                            "for how well it fits the beat.")
    depth = http.get(ref["depth_url"])
    assert depth.status_code == 200 and depth.content == (home / "data/processed/reference/depth/tt1_0001.png").read_bytes()
    pose = http.get(ref["pose_url"])
    assert pose.status_code == 200 and pose.content[:8] == b"\x89PNG\r\n\x1a\n"
    for path in ["/api/reference/..%2F..%2Fraw%2Ftrailershotscale%2Ftt1_0001/depth", "/api/reference/tt9_0000/depth",
                 "/api/reference/tt9_0000/pose", f"/media/{slug}/still/..%2F..%2Fhome"]:
        assert http.get(path).status_code == 404
    served = [http.get(r.path.replace("{slug}", slug).replace("{ref_id}", "tt1_0001").replace("{shot_id}", "S01_01")
                       .replace("{name}", "x")).content for r in main.create_app(desk).routes if r.path.count("{")]
    assert not any(b"TRAILER PIXELS" in c for c in served)


def test_cached_stills_clips_and_films_are_played_and_others_are_not(tmp_path):
    desk, _ = desk_for(tmp_path)
    slug = made_story(tmp_path, desk)
    stills = tmp_path / "stories" / slug / "stills"
    stills.mkdir()
    Image.new("RGB", (64, 36), "red").save(stills / "S01_02.png")
    media = tmp_path / "home/data/outputs/media"
    (media / slug / "clips").mkdir(parents=True)
    (media / slug / "clips" / "S01_02.mp4").write_bytes(b"clip")
    (media / f"{slug}_animatic.mp4").write_bytes(b"animatic")
    (media / f"{slug}_film.mp4").write_bytes(b"film")
    (media / f"{slug}-other_film.mp4").write_bytes(b"not this story")

    http = TestClient(main.create_app(desk))
    v = http.get(f"/api/stories/{slug}").json()
    assert [f["label"] for f in v["films"]] == ["Finished film", "Animatic"]
    assert http.get(v["films"][1]["url"]).content == b"animatic"
    shot = v["shots"][1]
    assert shot["still_url"] == f"/media/{slug}/still/S01_02" and shot["clip_url"] == f"/media/{slug}/clip/S01_02"
    assert http.get(shot["still_url"]).status_code == 200 and http.get(shot["clip_url"]).content == b"clip"
    assert shot["framing_state"] == "unavailable"                        # no checkpoint under this home
    assert http.get(f"/media/{slug}/film/{slug}-other_film.mp4").status_code == 404


def test_framing_check_is_cached_said_in_words_and_redone_when_the_still_changes(tmp_path, monkeypatch):
    desk, _ = desk_for(tmp_path)
    slug = made_story(tmp_path, desk)
    ckpt = tmp_path / "home/models/shotcheck_resnet50_full.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"stand-in")
    stills = tmp_path / "stories" / slug / "stills"
    stills.mkdir()
    Image.new("RGB", (64, 36)).save(stills / "S01_01.png")
    reads = []

    def fake_read(self, mode, images):
        reads.append(len(images))
        return [{"ECS": 0.02, "CS": 0.03, "MS": 0.05, "FS": 0.1, "LS": 0.8}]
    monkeypatch.setattr(FramingCheck, "read", fake_read)
    http = TestClient(main.create_app(desk))
    assert http.get(f"/api/stories/{slug}").json()["shots"][0]["framing_state"] == "pending"
    r = http.post(f"/api/stories/{slug}/framing").json()
    shot = r["story"]["shots"][0]
    assert r["graded"] == 1 and shot["framing"]["text"] == "Matches the planned long shot."
    assert not any(ch.isdigit() for ch in json.dumps(shot["framing"]))  # the browser never sees a score
    assert "probs" not in json.dumps(r["story"])
    http.post(f"/api/stories/{slug}/framing")
    assert reads == [1]                                                 # cached
    Image.new("RGB", (64, 40)).save(stills / "S01_01.png")
    http.post(f"/api/stories/{slug}/framing")
    assert reads == [1, 1]                                              # a new still is graded again


# --- plain words -------------------------------------------------------------------------------------

@pytest.mark.parametrize("planned, probs, verdict, text", [
    ("CS", {"ECS": .1, "CS": .7, "MS": .1, "FS": .05, "LS": .05}, "match", "Matches the planned close-up."),
    ("CS", {"ECS": .2, "CS": .4, "MS": .3, "FS": .05, "LS": .05}, "match",
     "Probably matches the planned close-up, but the check is not sure."),
    ("CS", {"ECS": .05, "CS": .2, "MS": .7, "FS": .03, "LS": .02}, "close",
     "Close to plan: looks a bit wider than the planned close-up, more like a medium shot."),
    ("CS", {"ECS": .05, "CS": .1, "MS": .1, "FS": .05, "LS": .7}, "wider",
     "Looks wider than planned: reads as a long shot, the plan was a close-up."),
    ("LS", {"ECS": .5, "CS": .2, "MS": .1, "FS": .1, "LS": .1}, "tighter",
     "Looks tighter than planned: reads as an extreme close-up, the plan was a long shot. The check is not sure about this one."),
])
def test_framing_words(planned, probs, verdict, text):
    w = plain_words.framing_words(planned, probs)
    assert w["verdict"] == verdict and w["text"] == text


def test_copy_rate_and_cost_words():
    assert plain_words.copy_words(0.0, 0.0, 3) == [
        "None of its 8-word runs appear in the 3 example scenes Claude was shown.",
        "None appear anywhere in the screenplay library either, so nothing was copied."]
    assert plain_words.copy_words(0.031, 0.004, 3)[0].startswith("About 3 in 100 of its 8-word runs")
    assert plain_words.copy_words(0.031, 0.004, 3)[1].startswith("Fewer than 1 in 100")
    calls = [{"step": "pitch", "dollars": 0.0826, "seconds": 50}, {"step": "shots_S01", "dollars": None, "seconds": 3},
             {"step": "shots_S01_repair", "dollars": 0.05, "seconds": 3}]
    c = plain_words.cost_summary(calls)
    assert c["words"] == "Claude has cost $0.13 for this story so far, over 3 calls."
    assert [s["words"] for s in c["steps"]] == ["$0.08 over 1 call", "$0.05 over 2 calls (1 at a price we do not know)"]
    assert plain_words.money(0.001) == "under a cent"


def test_every_round_one_shot_can_be_shown(tmp_path):
    """The committed test story renders: every scale and move it uses has words."""
    state = json.loads((main.ROOT / "stories/round-one/state.json").read_text())
    for s in state["shots"]:
        assert s["scale"] in plain_words.SIZE_WORDS and s["camera_move"] in plain_words.MOVE_WORDS
    assert "12 shots" in plain_words.shots_summary(state["shots"])
