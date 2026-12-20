"""
A shot's framing, borrowed from a real cinematographer: the retrieved reference frame's pose and depth
become the control images a ControlNet reads. Only structure leaves this module (a skeleton on black,
a grayscale depth map): never a trailer frame's pixels, because trailerShotScale has no license.

Inputs, built by scripts/reference (P4), read only:
  data/processed/reference/index.parquet   width and height of each cropped reference picture
  data/processed/reference/poses.jsonl     per ref_id, every person: box, 134 OpenPose-ordered keypoints
                                           as [x, y, score] normalized to the cropped picture, `main`
  data/processed/reference/depth/<ref_id>.png   Depth-Anything-V2 relative depth, near = bright, 768 wide
and which reference each shot uses (top-1 of retrieval):
  data/outputs/reference_eval_queries.json  (the 50 frozen eval shots)
  stories/<slug>/references.json            (a generated story)

Decisions, each with its reason:
  1. Aspect: keep the reference's full height, always. Shot size lives on the vertical axis (how much
     of a body's height the frame shows), so cutting the top or bottom would change the very thing the
     stills are graded on. A reference wider than the 1344x768 output (98.6% of the 2,813 index
     pictures, measured 2026-12-19 from index.parquet; median 1.778:1, max 2.5:1) is cropped at the
     sides, with the window centered on the main people so subjects stay in frame. A narrower one
     (1.35%, min 1.342:1) is padded at the sides: black in the pose image (nobody there) and the edge
     depth repeated outward in the depth map, so no artificial far wall appears.
  2. Pose draws main people only (people.main_people: box at least half as tall as the tallest).
     Retrieval matched the planned people count on main people, and a background extra drawn as a
     skeleton becomes an extra character in the still.
  3. Pose cleaning. DWPose invents shoulders and hips at the frame edge on face close-ups (seen
     2026-12-19), and the keypoints file has points beyond the frame (x = 1.05). A keypoint is drawn
     only if its score is above 0.3 (people.KEYPOINT_SCORE) and it lands inside the output frame with
     a 2% margin. For planned ECS and CS shots, hips, knees, ankles and feet are dropped too: a
     close-up cannot show them, so any found there are inventions. A person left with fewer than 3
     body points is not drawn: after the side crop that is an arm at the frame edge (seen on S05_02
     in the first real build, 2026-12-19), and drawn alone it asks for a body that is not there.
  4. Control type and strength are parameters of the render, not of this file: pose, depth, or both.
     "both" is native for the xinsir union ControlNet (two images, control_mode [0, 1]). The Fun union
     ControlNets take one control image, so "both" is a composite: the depth map with the skeleton
     drawn over it. That composite is outside what the Fun ControlNets were trained on; the focused
     experiment measures whether it helps rather than assuming it.

    python -m scripts.stills.structure --slug eval          # the 50 eval shots
    python -m scripts.stills.structure --slug round-one     # stories/round-one
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.reference import people as P
from scripts.stills.models import HEIGHT, WIDTH

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_DIR = ROOT / "data" / "processed" / "reference"
STRUCTURE_DIR = ROOT / "data" / "processed" / "stills" / "structure"
OUTPUTS = ROOT / "data" / "outputs"
STORIES = ROOT / "stories"
EVAL_STORY = ROOT / "data" / "examples" / "eval_shots.json"

CONTROL_TYPES = ("pose", "depth", "both")
EDGE_MARGIN = 0.02
BODY = 18                                         # OpenPose body points 0..17
LOWER_BODY = (8, 9, 10, 11, 12, 13) + tuple(range(18, 24))   # hips, knees, ankles, then the 6 foot points
CLOSE_SCALES = ("ECS", "CS")
MIN_BODY_POINTS = 3         # fewer body points left in frame: a sliver at the edge, not a person to draw
ASPECT_TOLERANCE = 1e-3


# --- where a reference picture lands in the output frame ----------------------------------------

@dataclass(frozen=True)
class Window:
    """How the reference picture maps onto the output frame. Coordinates are normalized (0..1).

    crop: the output shows reference x in [x0, x0 + span]; pad: the reference fills output x in
    [x0, x0 + span]; none: the two match."""
    mode: str
    x0: float
    span: float

    def to_output(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64).copy()
        if self.mode == "crop":
            xy[..., 0] = (xy[..., 0] - self.x0) / self.span
        elif self.mode == "pad":
            xy[..., 0] = self.x0 + xy[..., 0] * self.span
        return xy

    def as_dict(self) -> dict:
        return {"mode": self.mode, "x0": round(self.x0, 5), "span": round(self.span, 5)}


def frame_window(ref_w: int, ref_h: int, out_w: int = WIDTH, out_h: int = HEIGHT,
                 center_x: float | None = None) -> Window:
    """Keep the full height; crop the sides of a wider picture around center_x, pad a narrower one."""
    a_ref, a_out = ref_w / ref_h, out_w / out_h
    if abs(a_ref - a_out) <= ASPECT_TOLERANCE * a_out:
        return Window("none", 0.0, 1.0)
    if a_ref > a_out:
        span = a_out / a_ref
        c = 0.5 if center_x is None else float(center_x)
        return Window("crop", float(np.clip(c - span / 2, 0.0, 1.0 - span)), span)
    span = a_ref / a_out
    return Window("pad", (1.0 - span) / 2, span)


def main_center_x(people: list[dict]) -> float | None:
    """Horizontal center of the main people's boxes (normalized), or None if there are none."""
    boxes = [p["box"] for p in people if p.get("main")]
    if not boxes:
        return None
    b = np.asarray(boxes, dtype=np.float64)
    return float(((b[:, 0] + b[:, 2]) / 2).mean())


# --- pose -------------------------------------------------------------------------------------

def clean_people(people: list[dict], scale: str, window: Window, out_w: int = WIDTH, out_h: int = HEIGHT,
                 margin: float = EDGE_MARGIN, min_score: float = P.KEYPOINT_SCORE) -> tuple[list[dict], dict]:
    """Main people mapped into the output frame with invented and out-of-frame keypoints removed.

    Returns (people, stats). Each person: box and keypoints normalized to the OUTPUT frame, keypoint
    scores set to 0 where dropped, so the drawing and the pose-agreement grader read the same pose."""
    kept, stats = [], {"people_in_reference": len(people), "main_people": 0, "people_drawn": 0, "dropped_people": 0,
                       "dropped_out_of_frame": 0, "dropped_close_up_lower_body": 0}
    for person in people:
        if not person.get("main"):
            continue
        stats["main_people"] += 1
        kp = np.asarray(person["keypoints"], dtype=np.float64)
        xy, score = window.to_output(kp[:, :2]), kp[:, 2].copy()
        visible = score > min_score
        inside = ((xy[:, 0] >= margin) & (xy[:, 0] <= 1 - margin) & (xy[:, 1] >= margin) & (xy[:, 1] <= 1 - margin))
        out = visible & ~inside
        stats["dropped_out_of_frame"] += int(out[:BODY].sum())
        score[out] = 0.0
        if scale in CLOSE_SCALES:
            lower = np.zeros(len(score), bool)
            lower[list(LOWER_BODY)] = True
            stats["dropped_close_up_lower_body"] += int((lower & (score > min_score))[:BODY].sum())
            score[lower] = 0.0
        if int((score[:BODY] > min_score).sum()) < MIN_BODY_POINTS:
            stats["dropped_people"] += 1
            continue
        box = window.to_output(np.asarray(person["box"], dtype=np.float64).reshape(2, 2)).reshape(4)
        box = np.clip(box, 0.0, 1.0)
        kept.append({"box": np.round(box, 5).tolist(),
                     "keypoints": np.round(np.c_[xy, score], 5).tolist()})
    stats["people_drawn"] = len(kept)
    return kept, stats


def to_pixel_people(people: list[dict], out_w: int = WIDTH, out_h: int = HEIGHT) -> list[P.Person]:
    """Normalized people -> people.Person in output pixels, for people.draw_pose."""
    scale = np.array([out_w, out_h], np.float32)
    found = []
    for p in people:
        kp = np.asarray(p["keypoints"], np.float32)
        found.append(P.Person(box=np.asarray(p["box"], np.float32) * np.tile(scale, 2), score=1.0,
                              keypoints=kp[:, :2] * scale, scores=kp[:, 2]))
    return found


def pose_image(people: list[dict], out_w: int = WIDTH, out_h: int = HEIGHT) -> np.ndarray:
    return P.draw_pose(to_pixel_people(people, out_w, out_h), out_h, out_w)


# --- depth ------------------------------------------------------------------------------------

def depth_to_output(depth: np.ndarray, window: Window, out_w: int = WIDTH, out_h: int = HEIGHT) -> np.ndarray:
    """The reference depth map (any size, covering the whole cropped picture) placed in the output frame."""
    depth = np.asarray(depth)
    if depth.ndim == 3:
        depth = depth[..., 0]
    h, w = depth.shape
    if window.mode == "crop":
        x0 = int(round(window.x0 * w))
        x1 = max(x0 + 1, int(round((window.x0 + window.span) * w)))
        return cv2.resize(depth[:, x0:x1], (out_w, out_h), interpolation=cv2.INTER_AREA)
    if window.mode == "pad":
        inner = max(1, int(round(window.span * out_w)))
        left = (out_w - inner) // 2
        body = cv2.resize(depth, (inner, out_h), interpolation=cv2.INTER_AREA)
        return cv2.copyMakeBorder(body, 0, 0, left, out_w - inner - left, cv2.BORDER_REPLICATE)
    return cv2.resize(depth, (out_w, out_h), interpolation=cv2.INTER_AREA)


def depth_rgb(depth: np.ndarray) -> np.ndarray:
    return np.repeat(np.asarray(depth, np.uint8)[..., None], 3, axis=2)


def composite(pose: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """'both' for one-image ControlNets: the depth map with every skeleton pixel drawn over it."""
    out = depth_rgb(depth) if np.asarray(depth).ndim == 2 else np.asarray(depth, np.uint8).copy()
    drawn = np.asarray(pose).max(axis=2) > 0
    out[drawn] = np.asarray(pose)[drawn]
    return out


def control_images(kind: str, pose: np.ndarray, depth: np.ndarray, both_controls: str) -> list[tuple[str, Image.Image]]:
    """[(control name, RGB image)] for one render. Native 'both' gives two images, composite gives one."""
    if kind not in CONTROL_TYPES:
        raise ValueError(f"control must be one of {CONTROL_TYPES}, got {kind!r}")
    if kind == "pose":
        return [("pose", Image.fromarray(np.asarray(pose, np.uint8)))]
    if kind == "depth":
        return [("depth", Image.fromarray(depth_rgb(depth)))]
    if both_controls == "native":
        return [("pose", Image.fromarray(np.asarray(pose, np.uint8))), ("depth", Image.fromarray(depth_rgb(depth)))]
    return [("both", Image.fromarray(composite(pose, depth)))]


# --- one shot, and a whole story --------------------------------------------------------------

def load_poses(path: Path) -> dict[str, list[dict]]:
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[r["ref_id"]] = r["people"]
    return out


def shot_structure(shot: dict, ref_id: str, ref_size: tuple[int, int], people: list[dict], depth: np.ndarray,
                   out_w: int = WIDTH, out_h: int = HEIGHT) -> dict:
    """Everything one shot needs: pose and depth images in the output frame, and the record behind them."""
    window = frame_window(*ref_size, out_w, out_h, main_center_x(people))
    kept, stats = clean_people(people, shot["scale"], window, out_w, out_h)
    pose = pose_image(kept, out_w, out_h)
    record = {"shot_id": shot["id"], "scale": shot["scale"], "ref_id": ref_id,
              "reference_size": list(ref_size), "output_size": [out_w, out_h], "window": window.as_dict(),
              "people": kept, "pose_empty": not kept, **stats}
    return {"record": record, "pose": pose, "depth": depth_to_output(depth, window, out_w, out_h)}


def references_for(slug: str, path: Path | None = None) -> dict[str, str]:
    """shot_id -> top-1 ref_id, from retrieval's outputs (or the references.json at path)."""
    story_refs = Path(path) if path else STORIES / slug / "references.json"
    if story_refs.exists():
        return {sid: r["ref_id"] for sid, r in json.loads(story_refs.read_text()).items()}
    queries = OUTPUTS / f"reference_{slug}_queries.json"
    if queries.exists():
        return {s["shot_id"]: s["refs"][0]["ref_id"] for s in json.loads(queries.read_text())["shots"]}
    raise FileNotFoundError(f"no retrieval results for {slug!r}: run scripts.reference.find_reference first")


def story_path(slug: str) -> Path:
    return EVAL_STORY if slug == "eval" else STORIES / slug / "story.json"


def build(slug: str, story: dict, refs: dict[str, str], reference_dir: Path = REFERENCE_DIR,
          out_dir: Path = STRUCTURE_DIR, out_w: int = WIDTH, out_h: int = HEIGHT) -> dict:
    """Write <out_dir>/<slug>/<shot_id>_pose.png, _depth.png and structure.json. Returns the records."""
    import pandas as pd

    index = pd.read_parquet(reference_dir / "index.parquet").set_index("ref_id")
    poses = load_poses(reference_dir / "poses.jsonl")
    dest = Path(out_dir) / slug
    dest.mkdir(parents=True, exist_ok=True)
    records = {}
    for shot in story["shots"]:
        ref_id = refs[shot["id"]]
        row = index.loc[ref_id]
        depth = np.asarray(Image.open(reference_dir / "depth" / f"{ref_id}.png").convert("L"))
        s = shot_structure(shot, ref_id, (int(row.width), int(row.height)), poses.get(ref_id, []), depth, out_w, out_h)
        Image.fromarray(s["pose"]).save(dest / f"{shot['id']}_pose.png")
        Image.fromarray(s["depth"]).save(dest / f"{shot['id']}_depth.png")
        records[shot["id"]] = s["record"]
    (dest / "structure.json").write_text(json.dumps({"slug": slug, "shots": records}, indent=1))
    return records


def load_records(slug: str, root: Path = STRUCTURE_DIR) -> dict[str, dict]:
    return json.loads((Path(root) / slug / "structure.json").read_text())["shots"]


def load_maps(slug: str, shot_id: str, root: Path = STRUCTURE_DIR) -> tuple[np.ndarray, np.ndarray]:
    """(pose RGB, depth gray) for one shot, as saved by build()."""
    d = Path(root) / slug
    return (np.asarray(Image.open(d / f"{shot_id}_pose.png").convert("RGB")),
            np.asarray(Image.open(d / f"{shot_id}_depth.png").convert("L")))


def summarize(records: dict[str, dict]) -> dict:
    rs = list(records.values())
    return {"shots": len(rs), "pose_empty": sum(r["pose_empty"] for r in rs),
            "windows": {m: sum(r["window"]["mode"] == m for r in rs) for m in ("crop", "pad", "none")},
            "dropped_people": sum(r["dropped_people"] for r in rs),
            "dropped_out_of_frame": sum(r["dropped_out_of_frame"] for r in rs),
            "dropped_close_up_lower_body": sum(r["dropped_close_up_lower_body"] for r in rs),
            "people_drawn": sum(r["people_drawn"] for r in rs)}


def main(argv=None):
    from scripts.stills.shot_list import load_story

    ap = argparse.ArgumentParser(description="Control images from each shot's reference frame")
    ap.add_argument("--slug", required=True, help="'eval' or a folder under stories/")
    ap.add_argument("--reference-dir", type=Path, default=REFERENCE_DIR,
                    help="the reference index folder (index.parquet, poses.jsonl, depth/); lets another checkout "
                         "or worktree build from the main checkout's index")
    ap.add_argument("--references", type=Path, help="retrieval's references.json (default stories/<slug>/references.json)")
    a = ap.parse_args(argv)
    story = load_story(story_path(a.slug))
    records = build(a.slug, story, references_for(a.slug, a.references), reference_dir=a.reference_dir)
    print(json.dumps(summarize(records), indent=1))


if __name__ == "__main__":
    main()
