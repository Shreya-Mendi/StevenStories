"""
The film's clock: where every card, shot and spoken line sits.

Everything is counted in frames at the film's fps and converted to seconds only at the end, so the
voice can never drift from the picture. A shot of d seconds holds round(d * fps) frames. A dissolve of
x seconds overlaps round(x * fps) frames of two neighbouring pictures, so the film is shorter than the
sum of its parts by the total overlap.

Transitions (the editing rule, logged in docs/decisions.md):
  - Inside a scene the default is a hard cut. Continuity editing hides cuts, and a dissolve inside a
    scene tells the audience that time has passed, so it is used only where the story says so (a shot
    with transition_in = "dissolve", for example a montage).
  - Between the reel cards and the film there is a short dissolve: it marks the step from the titles
    into the story world and back out.

Line placement (a dialogue line is voiced over the shot the shot plan gave it):
  - the first line of a shot starts LEAD_IN_S after the shot's first frame, so the cut lands before
    the voice and the audience sees who is speaking first
  - further lines in the same shot follow after LINE_GAP_S
  - a line never starts before the previous line has ended plus MIN_GAP_S, so two voices never overlap
  - a line that runs past the end of its shot keeps going over the next shot (an L-cut, the usual
    editing fix) and is reported as an overrun, so the shot plan's duration rule can be checked
LEAD_IN_S plus the gaps stay inside the 0.6 s per line of pause the shot plan budgets
(scripts/story/shot_plan.PAUSE_S).
"""

from dataclasses import asdict, dataclass

LEAD_IN_S = 0.3
LINE_GAP_S = 0.3
MIN_GAP_S = 0.15


@dataclass(frozen=True)
class Segment:
    key: str          # "open", a shot id, or "close"
    kind: str         # "card" or "shot"
    frames: int       # frames this picture holds, including any dissolve overlap
    start: int        # index of its first frame in the film
    overlap_in: int   # frames shared with the previous segment (0 = hard cut)

    @property
    def end(self) -> int:
        return self.start + self.frames


def frames_for(seconds: float, fps: float) -> int:
    return max(1, int(round(float(seconds) * fps)))


def layout(items: list[tuple[str, str, float, float]], fps: float) -> list[Segment]:
    """items: (key, kind, seconds, dissolve_in_seconds) in film order -> segments.

    A dissolve is capped at half of either picture, so a short shot is never swallowed by two
    dissolves. The first item never has a dissolve in.
    """
    segs: list[Segment] = []
    cursor = 0
    for i, (key, kind, seconds, dissolve_in) in enumerate(items):
        n = frames_for(seconds, fps)
        k = 0
        if i > 0 and dissolve_in > 0:
            k = min(frames_for(dissolve_in, fps), n // 2, segs[-1].frames // 2)
        start = cursor - k
        segs.append(Segment(key, kind, n, start, k))
        cursor = start + n
    return segs


def total_frames(segs: list[Segment]) -> int:
    return segs[-1].end if segs else 0


@dataclass
class Cue:
    """One spoken line placed on the film's clock (seconds from the first frame of the film)."""
    shot_id: str
    index: int            # line number inside its shot
    speaker: str
    text: str
    spoken_s: float       # measured speech length of the synthesized line
    start_s: float
    end_s: float
    shot_start_s: float
    shot_end_s: float
    delay_s: float        # how much later than LEAD_IN_S / LINE_GAP_S it starts (a previous line spilled)
    overrun_s: float      # seconds past the end of its shot (0 if it fits)

    def as_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def schedule_lines(segs: list[Segment], shots: list[dict], spoken: dict[tuple[str, int], float], fps: float,
                   *, lead_in_s: float = LEAD_IN_S, line_gap_s: float = LINE_GAP_S,
                   min_gap_s: float = MIN_GAP_S, line_at: dict[str, float] | None = None) -> list[Cue]:
    """Place every line of every shot. spoken[(shot_id, i)] is the measured length of line i. line_at[shot_id] is how many
    seconds into its shot the first line starts, for a line that answers something seen in the shot; else lead_in_s."""
    by_key = {s.key: s for s in segs}
    cues: list[Cue] = []
    prev_end = float("-inf")
    for shot in shots:
        seg = by_key[shot["id"]]
        shot_start, shot_end = seg.start / fps, seg.end / fps
        planned = shot_start + (line_at or {}).get(shot["id"], lead_in_s)
        for i, line in enumerate(shot.get("lines", [])):
            length = float(spoken[(shot["id"], i)])
            start = max(planned, prev_end + min_gap_s)
            end = start + length
            cues.append(Cue(shot["id"], i, line["speaker"], line["text"], length, start, end,
                            shot_start, shot_end, start - planned, max(0.0, end - shot_end)))
            prev_end = end
            planned = end + line_gap_s
    return cues


def overrun_report(cues: list[Cue], tolerance_s: float = 0.0) -> list[dict]:
    """The lines that run past their shot, worst first."""
    rows = [{"shot_id": c.shot_id, "speaker": c.speaker, "text": c.text, "spoken_s": round(c.spoken_s, 3),
             "shot_end_s": round(c.shot_end_s, 3), "end_s": round(c.end_s, 3),
             "overrun_s": round(c.overrun_s, 3)} for c in cues if c.overrun_s > tolerance_s]
    return sorted(rows, key=lambda r: -r["overrun_s"])
