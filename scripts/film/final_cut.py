"""
The finished film from its cut list, stories/<slug>/final_cut.json: which shots in what order, who says what and when, the title,
the fades and the hand-placed sounds. The cut list holds every choice, so the film can be made again from it.

    python -m scripts.film.final_cut --out data/outputs/media/round-one_film.mp4
    python -m scripts.film.final_cut --out /tmp/try.mp4 --stand-ins <folder>      # pictures for shots not drawn yet

A shot comes from the story itself or, with "from": "pickups", from a second small story of shots added after the first cut.
Its picture is that story's clip (or the clip "take" names, where a shot was filmed twice), else its chosen still, else a stand-in. Lines are the recordings listed in
voices/voices.json, checked by sha256, heard in the room, or down the phone line where the shot says so. With "voices": false
the lines stay written in the cut list and nobody speaks them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.film import edit, room_sound, voice

ROOT = Path(__file__).resolve().parents[2]
CUT_LIST = ROOT / "stories" / "round-one" / "final_cut.json"


def _story(slug: str, stories: Path) -> dict:
    return json.loads((stories / slug / "story.json").read_text())


def spoken_line(cut: dict, row: dict) -> dict | None:
    """The line heard in this shot, or None: no line here, or a film without voices."""
    return row.get("line") if cut.get("voices", True) else None


def merged_story(cut: dict, stories: Path = ROOT / "stories") -> dict:
    """The film's story: the cut list's order, lengths and lines over the shots of both stories."""
    parts = {"story": _story(cut["story"], stories), "pickups": _story(cut["pickups"], stories)}
    shots = []
    for row in cut["shots"]:
        shot = next(s for s in parts[row.get("from", "story")]["shots"] if s["id"] == row["id"])
        line = spoken_line(cut, row)
        shots.append({**shot, "duration_s": row.get("seconds", shot["duration_s"]),
                      "lines": [{"speaker": line["speaker"], "text": line["text"]}] if line else []})
    return {**parts["story"], "shots": shots}


def recordings(slug: str, stories: Path = ROOT / "stories") -> dict[str, Path]:
    """{shot id: the recording of its line}, each one the file voices.json names."""
    folder = stories / slug / "voices"
    out = {}
    for shot_id, rec in json.loads((folder / "voices.json").read_text())["lines"].items():
        path = folder / rec["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != rec["sha256"]:
            raise ValueError(f"{path.name} is not the recording voices.json names")
        out[shot_id] = path
    return out


def pictures(cut: dict, stories: Path = ROOT / "stories", stand_ins: Path | None = None) -> tuple[dict, dict]:
    """{shot id: picture} and {shot id: where it came from}."""
    found, source = {}, {}
    for row in cut["shots"]:
        sid, home = row["id"], stories / cut[row.get("from", "story")]
        options = [("clip", home / "clips" / f"{row.get('take', sid)}.mp4"), ("still", home / "chosen" / f"{sid}.png")]
        if stand_ins:
            options += [("stand-in", stand_ins / f"{sid}{x}") for x in (".mp4", ".png")]
        hit = next(((kind, p) for kind, p in options if p.exists()), None)
        if hit is None:
            raise FileNotFoundError(f"no clip, chosen still or stand-in for {sid}")
        source[sid], found[sid] = hit
    return found, source


def effects(cut: dict, stories: Path = ROOT / "stories") -> dict[str, Path]:
    """The sound model's effects, only for the shots the cut list keeps them for ("effect": true)."""
    files = {r["id"]: stories / cut[r.get("from", "story")] / "effects" / f"{r['id']}.wav" for r in cut["shots"] if r.get("effect")}
    return {k: p for k, p in files.items() if p.exists()}


def spot_sounds(cut: dict) -> list[dict]:
    """The snip and the ringing phone, at their moments inside their shots."""
    out = []
    for row in cut["shots"]:
        if "snip_at" in row:
            out.append({"shot_id": row["id"], "at_s": row["snip_at"], "audio": room_sound.in_room(room_sound.snip(), wet_db=-14)})
        if "ring_for" in row:
            out.append({"shot_id": row["id"], "at_s": 0.0, "audio": room_sound.on_phone(room_sound.ringing(row["ring_for"]))})
    return out


def weather(cut: dict):
    """The rain until the window opens, then the quiet air of the room, at the level each shot asks for."""
    def play(spans, total_s):
        level = lambda key: {r["id"]: r[key] for r in cut["shots"] if key in r}                         # noqa: E731
        return (room_sound.under(room_sound.rain(total_s), spans, level("rain_db"), lead_s=cut["black_before_s"])
                + room_sound.under(room_sound.air(total_s), spans, level("air_db"), out_s=cut["fade_out_s"]))
    return play


def make(cut: dict, out: Path, work: Path, stories: Path = ROOT / "stories", stand_ins: Path | None = None,
         size: tuple[int, int] = (1280, 720)) -> dict:
    story, rows = merged_story(cut, stories), {r["id"]: r for r in cut["shots"]}
    lines = {sid: line for sid, r in rows.items() if (line := spoken_line(cut, r))}
    takes = recordings(cut["story"], stories) if lines else {}
    by_text = {line["text"]: takes[sid] for sid, line in lines.items()}
    shown, source = pictures(cut, stories, stand_ins)

    def spoken(text, voice_name, cache_dir, **kw):
        return voice.LineAudio(by_text[text], "chatterbox", "the recording in voices.json")

    def heard(shot, line, audio):
        return room_sound.on_phone(audio) if rows[shot["id"]].get("phone") else room_sound.in_room(audio)

    cfg = edit.FilmConfig(
        size=size, cards=False, open_s=cut["black_before_s"], close_s=cut["black_after_s"], card_dissolve_s=cut["fade_in_s"],
        fade_out_s=cut["fade_out_s"], card_level=1.0, scene_level=1.0, score_path=str(stories / cut["story"] / cut["music"]),
        duck_db=cut["duck_db"], duck_release_s=cut["duck_release_s"], title_over=cut["title"]["over"],
        title_at_s=cut["title"]["at"], title_hold_s=cut["title"]["hold"],
        line_at={sid: line["at"] for sid, line in lines.items()})
    report = edit.make_film(story, shown, out, work, cfg, synth=spoken, treat=heard, spots=spot_sounds(cut),
                            transitions={sid: "dissolve" if r.get("dissolve") else "cut" for sid, r in rows.items()},
                            effects=effects(cut, stories), ambience=weather(cut))
    for row in report["shots"]:
        row["source"] = source[row["shot_id"]]
    (Path(work) / "report.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Make the finished film from its cut list")
    ap.add_argument("--cut", type=Path, default=CUT_LIST)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path)
    ap.add_argument("--stand-ins", type=Path, help="folder of <shot>.png or .mp4 for shots not made yet")
    a = ap.parse_args(argv)
    r = make(json.loads(a.cut.read_text()), a.out, a.work_dir or a.out.with_name(a.out.stem + "_work"), stand_ins=a.stand_ins)
    print(a.out, f"{r['total_s']} s", {row["shot_id"]: row["source"] for row in r["shots"] if row["source"] != "clip"})
    for o in r["overruns"]:
        print(f"overrun {o['shot_id']}: {o['overrun_s']} s past the shot ({o['text']})")


if __name__ == "__main__":
    main()
