"""Writer data: MovieSum XML -> Fountain scenes, the Fountain parser, scene cards, split hygiene."""

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.writer.fountain import (classify_parenthetical, heading_location, moviesum_to_scenes,
                                     normalize_heading, parse_cue, parse_fountain, scene_card,
                                     to_fountain)


def xml(*scenes):
    body = "".join("<scene>" + "".join(f"<{t}>{x}</{t}>" for t, x in s) + "</scene>" for s in scenes)
    return f"<script>{body}</script>"


def test_heading_normalization():
    assert normalize_heading("INT.  AMTRACK TRAIN -- EARLY EVENING") == "INT. AMTRACK TRAIN - EARLY EVENING"
    assert normalize_heading("12 EXT  OAKLAND COLISEUM - DAY 12") == "EXT. OAKLAND COLISEUM - DAY"
    assert normalize_heading("INT. SOMERSET 'S APARTMENT -- NIGHT") == "INT. SOMERSET'S APARTMENT - NIGHT"
    assert heading_location("INT. HARBOR OFFICE - NIGHT") == "HARBOR OFFICE"
    assert heading_location("EXT. ROAD - FARM - DAY") == "ROAD - FARM"


def test_cue_extensions():
    assert parse_cue("MILLS (V.0.)") == ("MILLS", ["V.O."])
    assert parse_cue("SOMERSET ( CONT 'D . )") == ("SOMERSET", [])
    assert parse_cue("TRACY (ON PHONE)") == ("TRACY", ["ON PHONE"])
    assert classify_parenthetical("( V.O . )") == ("ext", "V.O.")
    assert classify_parenthetical("( CONT 'D . )") == ("drop", None)
    assert classify_parenthetical("( beat . )") == ("paren", "(beat)")


def test_secondary_headings_merge_and_extensions_attach():
    scenes, c = moviesum_to_scenes(xml(
        [("stage_direction", "EXT. BEACH - DAY"), ("scene_description", "Waves roll in .")],
        [("stage_direction", "CLOSE - BRODY"), ("character", "BRODY"), ("parenthetical", "( V.O . )"),
         ("dialogue", "Get out of the water !")],
        [("stage_direction", "INT. BRODY 'S HOUSE - NIGHT"), ("scene_description", "Quiet .")]))
    assert [s["heading"] for s in scenes] == ["EXT. BEACH - DAY", "INT. BRODY'S HOUSE - NIGHT"]
    assert scenes[0]["elements"] == [("action", "Waves roll in."), ("action", "CLOSE - BRODY"),
                                     ("character", "BRODY (V.O.)"), ("dialogue", "Get out of the water!")]
    assert c["secondary_merged"] == 1 and c["ext_attached"] == 1


def test_heading_tagged_as_character_opens_scene():
    scenes, c = moviesum_to_scenes(xml(
        [("stage_direction", "INT. OFFICE - DAY"), ("character", "ANNA"), ("dialogue", "Hi.")],
        [("character", "EXT. STREET - NIGHT"), ("dialogue", "Rain falls on the cars .")]))
    assert [s["heading"] for s in scenes] == ["INT. OFFICE - DAY", "EXT. STREET - NIGHT"]
    assert scenes[1]["elements"] == [("action", "Rain falls on the cars.")]
    assert c["headings_tagged_as_character"] == 1


def test_dialogue_after_action_repeats_the_cue():
    scenes, c = moviesum_to_scenes(xml(
        [("stage_direction", "INT. CAR - NIGHT"), ("character", "MILLS"), ("dialogue", "Wait."),
         ("scene_description", "He looks back ."), ("dialogue", "Did you hear that?")]))
    assert scenes[0]["elements"] == [("character", "MILLS"), ("dialogue", "Wait."),
                                     ("action", "He looks back."), ("character", "MILLS"),
                                     ("dialogue", "Did you hear that?")]
    assert c["cue_repeated_after_action"] == 1


def test_fountain_roundtrip_with_forced_elements():
    heading = "HERO UNIVERSE - EXT. BANK - DAY"
    els = [("action", "EXT and INT blur together."), ("action", "CLOSE ON the vault."),
           ("character", "EVELYN (V.O.)"), ("parenthetical", "(quietly)"), ("dialogue", "Not yet."),
           ("transition", "CUT TO:"), ("transition", "FADE OUT."), ("action", "THE DOOR SLAMS.")]
    text = to_fountain(heading, els)
    assert text.startswith(".HERO UNIVERSE")            # forced heading: no INT/EXT at the start
    assert "!EXT and INT" in text                         # forced action: would read as a heading
    assert ">FADE OUT." in text                           # forced transition: does not end in TO:
    parsed = parse_fountain(text)
    assert parsed["errors"] == []
    assert parsed["heading"] == heading and parsed["elements"] == els


def test_parser_flags_bad_scenes():
    assert "no_heading" in parse_fountain("She runs.\n")["errors"]
    assert "extra_heading" in parse_fountain("INT. A - DAY\n\nGo.\n\nEXT. B - NIGHT\n")["errors"]
    assert parse_fountain("INT. A - DAY\n\nANNA\nHello there.\n")["errors"] == []


def test_scene_card():
    els = [("action", "Mills walks in. Somerset ignores him."), ("character", "SOMERSET"),
           ("dialogue", "Sit down.")]
    card = scene_card("INT. PRECINCT - DAY", els, "DAY", ["SOMERSET", "MILLS", "TRACY"])
    assert card["speakers"] == ["SOMERSET"] and card["also_present"] == ["MILLS"]
    assert card["opening"] == "Mills walks in." and card["location"] == "PRECINCT"
    assert card["int_ext"] == "INT" and card["length"] == "short"


BUILT = Path("data/processed/writer")


@pytest.mark.skipif(not (BUILT / "test_scenes.parquet").exists(), reason="writer data not built")
def test_built_splits_do_not_share_films():
    ids = {s: set(pd.read_parquet(BUILT / f"{s}_scenes.parquet", columns=["imdb_id"])["imdb_id"])
           for s in ("train", "val", "test")}
    assert not ids["train"] & ids["test"] and not ids["train"] & ids["val"] and not ids["val"] & ids["test"]
    films = [json.loads(l) for l in open(BUILT / "films.jsonl")]
    assert len({f["imdb_id"] for f in films}) == len(films)


def test_fallback_headings_for_films_without_int_ext():
    doc = xml([("stage_direction", "LOUISIANA HIGHWAY - DAY (1963)"), ("scene_description", "A car .")],
              [("stage_direction", "CLOSE SHOT - THE DRIVER"), ("scene_description", "He sweats .")],
              [("stage_direction", "CUT TO BLACK AND SILENCE")],
              [("stage_direction", "SCENE 4"), ("scene_description", "Rain .")],
              [("stage_direction", "NIGHT - NEAR SHREK 'S HOME"), ("scene_description", "Quiet .")])
    strict, _ = moviesum_to_scenes(doc)
    assert [s["heading"] for s in strict] == [None]
    loose, _ = moviesum_to_scenes(doc, any_heading=True)
    assert [s["heading"] for s in loose] == ["LOUISIANA HIGHWAY - DAY (1963)", "NIGHT - NEAR SHREK'S HOME"]
    assert ("action", "CLOSE SHOT - THE DRIVER") in loose[0]["elements"]


def test_ocr_junk_and_leading_stage_notes():
    assert normalize_heading(".-., 124 EXT. CHIPPEWA STAGE - DAY") == "EXT. CHIPPEWA STAGE - DAY"
    assert normalize_heading(". INT. SAYER'S HOUSE - MORNING") == "INT. SAYER'S HOUSE - MORNING"
    assert parse_cue("!AMIE") == ("AMIE", [])
    scenes, _ = moviesum_to_scenes(xml([("stage_direction", "INT. A - DAY"), ("character", "'RANI"),
                                        ("dialogue", "(laughs) Okay (sighs) fine.")]))
    els = scenes[0]["elements"]
    assert els == [("character", "RANI"), ("parenthetical", "(laughs)"), ("dialogue", "Okay (sighs) fine.")]
    parsed = parse_fountain(to_fountain("INT. A - DAY", els))
    assert parsed["elements"] == els and parsed["errors"] == []


def test_fragment_rate_flags_cut_text():
    from scripts.writer.quality import fragment_rate
    words = frozenset({"ethan", "heads", "toward", "a", "service", "door", "the", "fireworks", "explode"})
    prefixes = frozenset(w[:i] for w in words if len(w) >= 4 for i in range(2, len(w)))
    clean = "INT. ROOF - NIGHT\n\nEthan heads toward a service door, the fireworks explode.\n"
    cut = "INT. ROOF - NIGHT\n\nEthan heads toward a servic door, the firew explode.\n"
    assert fragment_rate([clean], words, prefixes) == 0.0
    assert fragment_rate([cut], words, prefixes) == 2 / 7  # capitalised names and 1-letter words are skipped


def test_packs_break_at_dropped_scenes_and_respect_caps():
    from scripts.writer import pack
    df = pd.DataFrame({"imdb_id": ["a"] * 7 + ["b"] * 2, "scene_idx": [0, 1, 2, 3, 4, 5, 6, 0, 1],
                       "keep": [True, True, False, True, True, True, True, True, True]})
    runs = pack.runs_of_kept(df)
    assert runs == [[0, 1], [3, 4, 5, 6], [7, 8]]          # the dropped scene 2 and the film change cut runs
    cost = [10] * 9
    assert pack.split_run([3, 4, 5, 6], cost, header_cost=0) == [[3, 4, 5, 6]]
    assert pack.split_run([3, 4, 5, 6], [5000] * 9, header_cost=0) == [[3], [4], [5], [6]]  # token cap
    assert pack.split_run(list(range(9)), cost, header_cost=0) == [[0, 1, 2, 3], [4, 5, 6, 7], [8]]


def test_render_pack_alternates_and_targets_are_scenes():
    from scripts.writer import pack
    card = {"heading": "INT. A - DAY", "speakers": ["ANNA"], "also_present": [], "opening": "Rain.",
            "length": "short", "words": 3}
    scenes = pd.DataFrame({"card": [json.dumps(card)] * 2,
                           "target": ["INT. A - DAY\n\nRain.\n", "INT. A - DAY\n\nANNA\nHi.\n"]})
    film = {"summary": "Anna waits.", "cast": ["ANNA"]}
    msgs = pack.render_pack(film, ["drama"], scenes, prev_tail="")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant"]
    assert "GENRE: drama" in msgs[1]["content"] and "This is the first scene." in msgs[1]["content"]
    assert "STORY:" not in msgs[3]["content"]               # the header is shared, not repeated
    assert [m["content"] for m in msgs if m["role"] == "assistant"] == list(scenes["target"])
