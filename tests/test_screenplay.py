"""Rules for turning a screenplay into breakdown units. Expected outputs are written before running."""

from scripts.breakdown.screenplay import (
    clean_action,
    detokenize,
    heading_int_ext,
    heading_time_of_day,
    parse_screenplay,
)

SCRIPT = """<script>
  <scene>
    <stage_direction>INT. GOTHIC CHURCH - NIGHT</stage_direction>
    <scene_description>CLOSE ON the rosary -LRB- old , worn -RRB- in Connor 's hands .</scene_description>
    <character>MONSIGNOR (V.O.)</character>
    <parenthetical>( quietly )</parenthetical>
    <dialogue>Thank you, Father.</dialogue>
    <scene_description>His eyes go WIDE . CUT TO :</scene_description>
  </scene>
  <scene>
    <stage_direction>EXT. CHURCH STEPS - CONTINUOUS</stage_direction>
    <scene_description>WIDE SHOT - the brothers walk out into the snow .</scene_description>
  </scene>
  <scene>
    <stage_direction>FADE OUT.</stage_direction>
  </scene>
  <scene>
    <stage_direction>HARRY'S HOME. INT. DAY.</stage_direction>
    <scene_description>Harry reads the paper.</scene_description>
  </scene>
</script>"""


def test_heading_labels():
    assert heading_int_ext("INT. GOTHIC CHURCH - NIGHT") == "INT"
    assert heading_int_ext("HARRY'S HOME. INT. DAY.") == "INT"
    assert heading_int_ext("INT./EXT. CAR - MOVING - DAY") == "INT/EXT"
    assert heading_int_ext("EXTERIOR IRAQ- MARKET PLACE - DAY") == "EXT"
    assert heading_int_ext("HALLWAY") is None
    assert heading_time_of_day("INT. GOTHIC CHURCH 10:00 A.M. ST. PATRICK'S DAY") == "DAY"
    assert heading_time_of_day("EXT. STREET - MOMENTS LATER") == "CARRY"
    assert heading_time_of_day("INT. BATHROOM IN A NEIGHBORHOOD BAR") is None


def test_detokenize_only_touches_ptb_text():
    assert detokenize("A `` freak '' -LRB- 25 -RRB- ca n't stand .") == 'A "freak" (25) can\'t stand.'
    clean = "Adam opens the fridge - nothing there."
    assert detokenize(clean) == clean


def test_camera_label_and_strip():
    text, shot, counts = clean_action("CLOSE ON the letter . It is unsigned .")
    assert shot == "close"
    assert "CLOSE" not in text and text.startswith("the letter")
    assert counts["camera"] == 1


def test_any_case_transitions_and_camera_phrases_are_stripped():
    # Found by the 2026-10-15 leak audit: lowercase and mixed-case forms got through.
    text, shot, _ = clean_action("Close shot of the CHEMIST at his bench. Cut to: the street. OMITTED")
    assert shot == "close"
    assert text == "of the CHEMIST at his bench. the street."
    keep, _, _ = clean_action("She continued walking and tried to close up the shop.")
    assert keep == "She continued walking and tried to close up the shop."


def test_dialogue_is_stripped_too():
    script = """<script><scene>
      <stage_direction>INT. HOUSE - DAY</stage_direction>
      <character>ANNA</character>
      <dialogue>Our home is your home. Off Mia's smile, CUT TO:</dialogue>
    </scene></script>"""
    units = parse_screenplay(script)["units"]
    assert units[0]["text"] == 'ANNA: "Our home is your home. Off Mia\'s smile,"'


def test_emphasis_wide_is_not_a_shot():
    text, shot, _ = clean_action("His eyes go WIDE .")
    assert shot is None
    assert "WIDE" in text


MISTAGGED = """<script>
  <scene>
    <stage_direction>INT. OFFICE - DAY</stage_direction>
    <scene_description>Eva argues with Bill.</scene_description>
    <character>EXT. OFFICE BUILDING- NIGHT \\*</character>
    <dialogue>Bryan's Civic pulls up to an old building. \\*</dialogue>
    <character>BRYAN</character>
    <dialogue>Anyone home?</dialogue>
  </scene>
</script>"""


def test_heading_tagged_as_character_starts_a_new_scene():
    out = parse_screenplay(MISTAGGED)
    assert out["scenes"] == [{"int_ext": "INT", "tod": "DAY"}, {"int_ext": "EXT", "tod": "NIGHT"}]
    texts = [u["text"] for u in out["units"]]
    assert texts == ["Eva argues with Bill.", "Bryan's Civic pulls up to an old building.",
                     'BRYAN: "Anyone home?"']
    assert [u["boundary"] for u in out["units"]] == [1, 1, 0]
    assert [u["kind"] for u in out["units"]] == ["action", "action", "dialogue"]
    assert out["counts"]["headings_tagged_as_character"] == 1


def test_parse_screenplay():
    out = parse_screenplay(SCRIPT)
    units, scenes = out["units"], out["scenes"]
    # The heading-only FADE OUT scene is dropped; three scenes remain.
    assert out["counts"]["dropped_empty_scenes"] == 1
    assert scenes == [
        {"int_ext": "INT", "tod": "NIGHT"},
        {"int_ext": "EXT", "tod": "NIGHT"},  # CONTINUOUS inherits NIGHT
        {"int_ext": "INT", "tod": "DAY"},
    ]
    texts = [u["text"] for u in units]
    joined = " ".join(texts)
    # No heading, transition or parenthetical text reaches the input.
    for leak in ("INT.", "EXT.", "CUT TO", "FADE OUT", "quietly", "V.O."):
        assert leak not in joined
    assert texts[0] == "the rosary (old, worn) in Connor's hands."
    assert texts[1] == 'MONSIGNOR: "Thank you, Father."'
    assert [u["boundary"] for u in units] == [1, 0, 0, 1, 1]
    assert [u["scene"] for u in units] == [0, 0, 0, 1, 2]
    assert [u["shot"] for u in units] == ["close", None, None, "wide", None]
