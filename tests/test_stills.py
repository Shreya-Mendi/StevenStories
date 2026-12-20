"""Stills: the frozen eval set, the prompt compiler and the CLIP-based metrics.

The plan-v2 registry, render loop, graders and Colab driver are tested in test_stills_pipeline.py,
test_stills_graders.py and test_stills_structure.py. Nothing here needs torch or model weights.
"""

import copy
import re
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from scripts.stills import bakeoff, graders
from scripts.stills.models import get_candidate
from scripts.stills.prompts import (
    ANGLE_PHRASE, ANIMAGINE_NEGATIVE, ANIMAGINE_QUALITY, STYLES, TIERS, animagine_tags, build_prompt, character_tags,
    cinematic_prompt, naive_prompt,
)
from scripts.stills.shot_list import (
    CAMERA_MOVES, COARSE, GRAMMAR, LENSES, ANGLES, LTX2_LORA_MOVES, SCALES, SHOT_FIELDS, load_story,
    recurring_cast, shots_by_id,
)

STORY = load_story()
SHOTS = STORY["shots"]
BY_ID = shots_by_id(STORY)
ROOT = Path(__file__).resolve().parents[1]


# --- the frozen eval set ----------------------------------------------------------------------

def test_eval_set_schema():
    assert STORY["version"] == "1.0"
    assert STORY["frozen_date"] == "2026-10-15"
    assert len(STORY["description"]) > 100
    assert len(SHOTS) == 50
    assert len(STORY["scenes"]) == 10
    assert len(BY_ID) == 50                                   # ids unique
    assert Counter(s["scene_id"] for s in SHOTS) == {f"S{i:02d}": 5 for i in range(1, 11)}
    scenes = {sc["scene_id"]: sc for sc in STORY["scenes"]}
    for s in SHOTS:
        assert set(s) == set(SHOT_FIELDS), s["id"]
        assert re.fullmatch(r"S\d{2}_0[1-5]", s["id"]) and s["id"].startswith(s["scene_id"])
        assert s["scale"] in SCALES and s["coarse"] == COARSE[s["scale"]]
        assert s["angle"] in ANGLES and s["lens"] in LENSES and s["camera_move"] in CAMERA_MOVES
        assert s["grammar"] in GRAMMAR
        assert (s["int_ext"], s["time_of_day"]) == (scenes[s["scene_id"]]["int_ext"],
                                                    scenes[s["scene_id"]]["time_of_day"])
        assert all(c in STORY["characters"] for c in s["characters"])
        assert all(s[k].strip() for k in ("beat", "lighting", "composition", "mood"))
        # one sentence of story action ("Dr." is not a sentence end)
        assert s["beat"].endswith(".") and len(re.split(r"(?<!Dr)\.\s", s["beat"])) == 1, s["id"]


def test_eval_set_balance():
    assert Counter(s["scale"] for s in SHOTS) == {k: 10 for k in SCALES}
    moves = Counter(s["camera_move"] for s in SHOTS)
    assert set(moves) == set(CAMERA_MOVES)
    assert min(moves.values()) >= 2
    assert {s["int_ext"] for s in SHOTS} == {"INT", "EXT"}
    assert {s["time_of_day"] for s in SHOTS} == {"DAY", "NIGHT"}
    assert LTX2_LORA_MOVES == ("static", "dolly_in", "dolly_out", "dolly_left", "dolly_right",
                               "jib_up", "jib_down")


def test_eval_set_follows_film_grammar():
    for sc in STORY["scenes"]:
        first = BY_ID[f"{sc['scene_id']}_01"]
        assert first["grammar"] == "establishing" and first["coarse"] == "wide", sc["scene_id"]
    by_grammar = {}
    for s in SHOTS:
        by_grammar.setdefault(s["grammar"], []).append(s)
    assert any(s["coarse"] == "close" for s in by_grammar["clue"])
    assert by_grammar["red_herring"]
    assert any(s["scale"] == "CS" and s["characters"] for s in by_grammar["reveal"])
    shot, rev = by_grammar["interrogation_shot"][0], by_grammar["interrogation_reverse"][0]
    assert shot["scene_id"] == rev["scene_id"] and shot["scale"] == rev["scale"]
    assert set(shot["characters"]) == set(rev["characters"]) and len(shot["characters"]) == 2
    assert "over-the-shoulder" in shot["composition"] and "over-the-shoulder" in rev["composition"]


def test_recurring_cast_supports_consistency():
    cast = recurring_cast(STORY)
    assert 3 <= len(cast) <= 4
    descriptions = [STORY["characters"][c]["description"] for c in cast]
    assert len(set(descriptions)) == len(cast) and all(len(d) > 40 for d in descriptions)
    for c in cast:
        assert STORY["characters"][c]["anime_tags"]
        qualifying = [s for s in SHOTS if c in s["characters"] and s["scale"] in graders.CONSISTENCY_SCALES]
        assert len(qualifying) >= 4, c
        assert len({s["scene_id"] for s in SHOTS if c in s["characters"]}) >= 2, c


def test_beats_hold_no_camera_words():
    camera = re.compile(r"\b(close-?up|shot|camera|angle|lens|dolly|pan|tilt|zoom|frame[ds]?|wide|"
                        r"establishing|jib|crane|pov|overhead)\b", re.I)
    for s in SHOTS:
        assert not camera.search(s["beat"]), (s["id"], s["beat"])


def test_video_subset_spans_scales_and_moves():
    sub = STORY["video_subset"]
    assert len(sub) == 20 and len(set(sub)) == 20
    assert all(i in BY_ID for i in sub)
    assert {BY_ID[i]["scale"] for i in sub} == set(SCALES)
    assert {BY_ID[i]["camera_move"] for i in sub} == set(CAMERA_MOVES)


# --- prompt compiler --------------------------------------------------------------------------

def test_prompts_are_deterministic():
    fresh = copy.deepcopy(STORY)
    for s in SHOTS:
        for style in STYLES:
            for tier in TIERS:
                a = build_prompt(s, style, tier, "natural", True, STORY)
                assert a == build_prompt(s, style, tier, "natural", True, STORY)
                assert a == build_prompt(copy.deepcopy(s), style, tier, "natural", True, fresh)
        assert animagine_tags(s, STORY) == animagine_tags(s, fresh)


def test_cinematic_has_lens_angle_lighting_and_naive_does_not():
    for s in SHOTS:
        for style in STYLES:
            cine, naive = cinematic_prompt(s, style, STORY), naive_prompt(s, style, STORY)
            for needle in (s["lens"], ANGLE_PHRASE[s["angle"]], s["lighting"]):
                assert needle in cine, (s["id"], style, needle)
                assert needle not in naive, (s["id"], style, needle)
            assert s["beat"] in naive and s["beat"] in cine
            for c in s["characters"]:
                assert STORY["characters"][c]["name"] in naive
    assert naive_prompt(BY_ID["S01_02"], "live_action", STORY) == (
        "A photo of: Juno Park stands at the ferry office window, wiping the fogged glass to watch the "
        "tower. Characters: Juno Park.")
    assert naive_prompt(BY_ID["S01_03"], "anime", STORY) == (
        "An anime image of: The ferry office wall clock ticks over to eleven forty.")


def test_cinematic_describes_only_characters_in_frame():
    p = cinematic_prompt(BY_ID["S04_04"], "live_action", STORY)       # Theo alone
    assert STORY["characters"]["THEO"]["description"] in p
    assert STORY["characters"]["MARA"]["description"] not in p
    assert p.startswith("Cinematic live-action film still")
    a = cinematic_prompt(BY_ID["S04_04"], "anime", STORY)
    assert a.startswith("Anime film still, anime style, cel shading")
    assert "85mm lens perspective" in a and "shot on an 85mm lens" in p


def test_animagine_tag_order():
    def tags(shot_id):
        return animagine_tags(BY_ID[shot_id], STORY).split(", ")

    assert tags("S04_02")[:4] == ["1girl", "1boy", "original", "safe"]      # Theo + Mara
    assert tags("S03_01")[:3] == ["2girls", "original", "safe"]             # Mara + Juno
    assert tags("S01_03")[:3] == ["no humans", "original", "safe"]          # the clock
    t = tags("S04_02")
    assert "upper body" in t and "red hair" in t and "yellow coat" in t and "indoors" in t
    names = [c["name"].split()[0] for c in STORY["characters"].values()]
    for s in SHOTS:
        p = animagine_tags(s, STORY)
        assert p.endswith(", " + ANIMAGINE_QUALITY)
        assert "." not in p                                                 # tags, not sentences
        assert not any(re.search(rf"\b{n}\b", p) for n in names), (s["id"], p)
        parts = p.split(", ")
        dupes = {t for t in parts if parts.count(t) > 1}
        shared = [set(character_tags(STORY["characters"][c])) for c in s["characters"]]
        assert all(sum(t in x for x in shared) > 1 for t in dupes), dupes   # only a tag two characters share


def test_character_tags_are_word_for_word_the_same_in_every_shot():
    for story in (STORY, load_story(ROOT / "stories" / "round-one" / "story.json")):
        for cid, c in story["characters"].items():
            block = ", ".join(character_tags(c))
            shots = [s for s in story["shots"] if cid in s["characters"]]
            assert all(block in animagine_tags(s, story) for s in shots), cid
    r1 = load_story(ROOT / "stories" / "round-one" / "story.json")
    by_id = {s["id"]: s for s in r1["shots"]}
    assert animagine_tags(by_id["S01_02"], r1).startswith("1boy, original, safe, chibi, knitted doll")  # doll + Tetsuo
    assert animagine_tags(by_id["S01_07"], r1).startswith("no humans, original, safe, chibi")          # the doll alone
    assert "1girl" not in animagine_tags(by_id["S01_10"], r1)


def test_negative_prompts_follow_the_model():
    s = BY_ID["S02_03"]
    z, anim = get_candidate("z_image_turbo"), get_candidate("animagine_xl_4")
    assert build_prompt(s, "live_action", "cinematic", z.prompt_format, z.uses_negative_prompt,
                        STORY)["negative_prompt"] is None
    negs = {build_prompt(s, "anime", t, anim.prompt_format, anim.uses_negative_prompt, STORY)["negative_prompt"]
            for t in TIERS}
    assert negs == {ANIMAGINE_NEGATIVE}                                     # same for both tiers
    with pytest.raises(ValueError):
        build_prompt(s, "live_action", "cinematic", "tags", True, STORY)


def test_lora_triggers_sit_next_to_their_character_only():
    s = BY_ID["S04_02"]                                                     # Theo and Mara
    plain = cinematic_prompt(s, "live_action", STORY)
    trig = cinematic_prompt(s, "live_action", STORY, triggers={"THEO": "zqtheo"})
    assert "zqtheo" not in plain and trig.count("zqtheo") == 1
    assert "Theo Lindqvist, zqtheo, is" in trig and "Mara Okafor is" in trig
    tags = animagine_tags(s, STORY, triggers={"MARA": "zqmara"}).split(", ")
    assert tags.count("zqmara") == 1 and tags.index("zqmara") < tags.index("yellow coat")
    assert naive_prompt(s, "live_action", STORY) == build_prompt(s, "live_action", "naive", "natural", False, STORY,
                                                                 triggers={"THEO": "zqtheo"})["prompt"]


def test_story_look_goes_last_so_the_shot_size_survives_77_tokens():
    s = BY_ID["S01_02"]
    story = {**STORY, "look": "Muted teal night, sodium-orange practicals."}
    p = cinematic_prompt(s, "live_action", story)
    assert p.endswith("Look: Muted teal night, sodium-orange practicals.")
    assert "Look:" not in cinematic_prompt(s, "live_action", STORY)


# --- metrics ----------------------------------------------------------------------------------

def _shot(i, scene, scale, chars):
    return {"id": i, "scene_id": scene, "scale": scale, "characters": chars}


def test_consistency_metric_on_synthetic_embeddings():
    shots = [_shot("a", "S1", "MS", ["A"]), _shot("b", "S1", "CS", ["A"]), _shot("c", "S2", "FS", ["A", "B"]),
             _shot("d", "S3", "MS", ["B"]), _shot("e", "S3", "ECS", ["A"]), _shot("f", "S4", "MS", ["C"])]
    emb = {"a": np.array([1.0, 0.0]), "b": np.array([3.0, 0.0]),            # same direction, any norm
           "c": np.array([0.5, np.sqrt(3) / 2]),                           # 60 degrees from a and b
           "d": np.array([-0.5, -np.sqrt(3) / 2]),                         # opposite c: cos -1 -> 0
           "e": np.array([0.0, 1.0]), "f": np.array([1.0, 1.0])}
    out = graders.character_consistency(emb, shots, ["A", "B", "C"])
    # A: pairs (a,b)=1, (a,c)=.5, (b,c)=.5 -> 2/3; the ECS shot e is left out
    assert out["A"]["n_shots"] == 3 and out["A"]["n_pairs"] == 3
    assert out["A"]["score"] == pytest.approx(200 / 3)
    assert out["B"]["score"] == pytest.approx(0.0)
    assert out["C"] == {"score": None, "n_shots": 1, "n_pairs": 0}
    assert graders.mean_pairwise_similarity(np.array([[2.0, 0.0], [5.0, 0.0]])) == pytest.approx(100.0)
    # unrelated pairs: different scene and no shared character: (a,d) -.5->0, (b,d) 0, (a,f), (b,f),
    # (c,f), (d,f). cos(a,f)=cos(b,f)=cos(c,f)... computed below
    f = graders.l2_normalize(emb["f"])
    expected = [0.0, 0.0, f[0], f[0], max(float(graders.l2_normalize(emb["c"]) @ f), 0), 0.0]
    assert graders.unrelated_pair_similarity(emb, shots) == pytest.approx(100 * np.mean(expected))


def test_clip_score_math():
    s = graders.clip_scores(np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
                            np.array([[0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]]))
    assert s == pytest.approx([0.0, 100 / np.sqrt(2), 0.0])


def test_scale_accuracy_and_label_normalizing():
    acc = graders.scale_accuracy(["LS", "CS", "MS", None], ["LS", "ECS", "FS", "MS"])
    assert acc == {"n": 4, "acc_5class": 0.25, "acc_coarse": 0.5, "unparsed": 1}
    assert graders.normalize_scale(" ls ") == "LS"
    assert graders.normalize_scale({"scale": "CS", "confidence": 0.9}) == "CS"
    assert graders.normalize_scale("close-up") is None


def test_grade_scale_dispatches_lazily(monkeypatch):
    fake = types.ModuleType("scripts.shotcheck.vlm_reference")
    fake.grade_scale = lambda paths: ["ls", {"scale": "CS"}, "banana"][:len(paths)]
    monkeypatch.setitem(sys.modules, "scripts.shotcheck.vlm_reference", fake)
    assert graders.grade_scale(["a.png", "b.png", "c.png"]) == ["LS", "CS", None]
    with pytest.raises(ValueError):
        graders.grade_scale(["a.png", "b.png", "c.png", "d.png"])
    with pytest.raises(NotImplementedError):
        graders.grade_scale(["a.png"], grader="shotcheck")
    with pytest.raises(KeyError):
        graders.grade_scale(["a.png"], grader="nope")


def test_seed_is_fixed_per_shot():
    assert bakeoff.seed_for("S01_01") == bakeoff.seed_for("S01_01")
    assert bakeoff.seed_for("S01_01") != bakeoff.seed_for("S01_02")
    assert 0 <= bakeoff.seed_for("S10_05") < 2**31 - 1
