"""
The video bake-off runner: for every shot in a shot list and both render styles, turn that shot's
still into a clip with ONE model (or tier) per run, and record how long each clip took.

One model per run because each video model is a 10 to 60 GB download and a Colab session holds one
at a time (docs/decisions.md). The Ken Burns and flow_interp tiers run through the same code on CPU,
so all five rows of the results table come out of one pipeline.

Inputs
  shot list   JSON, either a list of shots or {"shots": [...]}. Each shot needs an id ("shot_id" or
              "id"), a camera move ("camera_move", "move" or "camera"), and a description
              ("video_prompt", "prompt", "description", "beat" or "text"). An optional "prompts"
              dict keyed by style overrides the description per style. --subset picks a list of
              shot ids stored in the same file (data/examples/eval_shots.json keeps the 20 video
              bake-off shots under "video_subset").
  stills      a directory; the still for a shot is found with still_pattern, by default
              "{style}/{shot_id}.png" (also tried as .jpg, .jpeg, .webp).

Camera control
  Wan2.2 and HunyuanVideo-1.5 get the move as one sentence of prompt text. LTX-2 gets the same text
  plus its official camera LoRA when one exists (static, dolly in/out/left/right, jib up/down);
  pan and tilt have no LoRA and fall back to the prompt alone. Each clip's JSON records which.

Clip length
  Each video model gets the frames for the shot's duration_s (at least 3 s) at its own fps and frame
  rule (clip_length.py). The two CPU tiers get the frame plan of the model they are compared with,
  so every tier of a shot covers the same seconds.

Reduced bake-off (Shreya, 2026-12-19): pick_reduced_shots() takes 10 of the 20 video_subset shots,
the same 10 in both modes, so the mode comparison is paired. See its docstring for the rule.

Outputs, per clip: <out>/<model>/<style>/<shot_id>.mp4 and <shot_id>.json (model, style, move,
graded class, camera control, prompt, seed, seconds, frames, size, codec, memory plan). The JSON is
written last, so a clip counts as done only when both files exist. Re-running skips done clips, and
the model is not even loaded if nothing is left to do.

Seeds are fixed per shot (base seed + crc32 of the shot id), so every model and both styles start
from the same seed for the same shot.

Usage:
    python -m scripts.animate.bakeoff --model ltx2-19b --shots data/examples/eval_shots.json \\
        --subset video_subset --stills <stills dir> --out <clips dir> [--styles live_action anime]
"""

import argparse
import json
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from scripts.animate.camera_moves import CAMERA_PROMPT, GRADED_CLASS, GRADED_CLASSES, normalize_move
from scripts.animate.clip_length import plan_for
from scripts.animate.clips import clip_codec, to_uint8_frames, write_clip
from scripts.animate.flow_interp import keyframe_clip
from scripts.animate.ken_burns import ken_burns_frames, seconds_for_frames
from scripts.animate.models import CLIP_FPS, CLIP_FRAMES, CLIP_SIZE, VIDEO_MODELS, accepts_num_frames

STYLES = ("live_action", "anime")
STYLE_PROMPT = {
    "live_action": "Live-action film footage, natural cinematic lighting.",
    "anime": "Anime style, hand-drawn 2D cel animation.",
}
TIERS = ("ken_burns", "flow_interp")
DEFAULT_STILL_PATTERN = "{style}/{shot_id}.png"
_STILL_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


# --- shot list ------------------------------------------------------------------------------

@dataclass
class Shot:
    shot_id: str
    move: str
    text: str
    prompts: dict = field(default_factory=dict)
    duration_s: float | None = None
    scale: str | None = None
    characters: tuple = ()
    people_in_frame: int | None = None
    scene_id: str | None = None


def _first(d: dict, keys: tuple[str, ...], default=None):
    for k in keys:
        if d.get(k) not in (None, ""):
            return d[k]
    return default


def load_shots(path, subset: str | None = None) -> list[Shot]:
    """Shots from a shot list file. subset names a list of shot ids stored in the same file (the
    frozen eval set keeps its 20 video bake-off shots under "video_subset")."""
    data = json.loads(Path(path).read_text())
    rows = data["shots"] if isinstance(data, dict) else data
    if subset:
        ids = data.get(subset) if isinstance(data, dict) else None
        if ids is None:
            raise ValueError(f"{path} has no {subset!r} list of shot ids")
        keep = {str(i) for i in ids}
        rows = [r for r in rows if str(_first(r, ("shot_id", "id"))) in keep]
        if len(rows) != len(keep):
            raise ValueError(f"{subset!r} names {len(keep)} shots but {len(rows)} were found")
    shots = []
    for i, r in enumerate(rows):
        sid = _first(r, ("shot_id", "id"))
        move = _first(r, ("camera_move", "move", "camera"))
        if sid is None or move is None:
            raise ValueError(f"shot {i} in {path} needs an id and a camera move: {r}")
        shots.append(Shot(str(sid), normalize_move(move),
                          str(_first(r, ("video_prompt", "prompt", "description", "beat", "text"), "")),
                          dict(r.get("prompts") or {}),
                          duration_s=r.get("duration_s"), scale=r.get("scale"),
                          characters=tuple(r.get("characters") or ()),
                          people_in_frame=r.get("people_in_frame"), scene_id=r.get("scene_id")))
    return shots


def select_shots(shots: list[Shot], n: int | None) -> list[Shot]:
    """First n shots, taken round-robin over graded classes so every class is covered."""
    if n is None or n >= len(shots):
        return list(shots)
    queues = {c: [s for s in shots if GRADED_CLASS[s.move] == c] for c in GRADED_CLASSES}
    picked = []
    while len(picked) < n:
        for c in GRADED_CLASSES:
            if queues[c] and len(picked) < n:
                picked.append(queues[c].pop(0))
    order = {s.shot_id: i for i, s in enumerate(shots)}
    return sorted(picked, key=lambda s: order[s.shot_id])


def pick_reduced_shots(shots: list[Shot], n: int = 10, per_scale: int | None = 2) -> list[Shot]:
    """The reduced bake-off's shots: a deterministic greedy pick, returned in file order.

    At each step, among shots whose scale still has room (at most per_scale per scale; the
    video_subset has 4 per scale, so 2 per scale keeps every scale), take the shot whose graded
    camera class has been picked the fewest times so far; ties go to a shot with a character in it
    (character identity is one of the metrics), then to the earlier shot in the file. So every
    graded class is covered before any repeats, every scale gets exactly per_scale shots, and the
    camera classes stay as balanced as the subset allows.
    """
    if n >= len(shots):
        return list(shots)
    order = {s.shot_id: i for i, s in enumerate(shots)}
    picked: list[Shot] = []
    per_class = {c: 0 for c in GRADED_CLASSES}
    per_scale_n: dict = {}
    left = list(shots)
    while len(picked) < n:
        open_ = [s for s in left if per_scale is None or per_scale_n.get(s.scale, 0) < per_scale]
        if not open_:  # quotas exhausted before n: fill in file order
            open_ = left
        best = min(open_, key=lambda s: (per_class[GRADED_CLASS[s.move]], 0 if s.characters else 1,
                                         order[s.shot_id]))
        picked.append(best)
        left.remove(best)
        per_class[GRADED_CLASS[best.move]] += 1
        per_scale_n[best.scale] = per_scale_n.get(best.scale, 0) + 1
    return sorted(picked, key=lambda s: order[s.shot_id])


def probe_shot(shots: list[Shot]) -> Shot:
    """The timing probe's shot: the first shot (file order) with a character and a camera move,
    so the probe times the case the bake-off is about; else the first shot."""
    for s in shots:
        if s.characters and s.move != "static":
            return s
    return shots[0]


def video_prompt(shot: Shot, style: str) -> str:
    text = shot.prompts.get(style) or shot.text
    return " ".join(p for p in (text.strip(), CAMERA_PROMPT[shot.move], STYLE_PROMPT.get(style, ""))
                    if p)


def clip_seed(shot_id: str, base_seed: int = 0) -> int:
    return (int(base_seed) + zlib.crc32(shot_id.encode("utf-8"))) % (2 ** 31)


def find_still(stills_dir, style: str, shot_id: str, pattern: str = DEFAULT_STILL_PATTERN):
    base = Path(stills_dir) / pattern.format(style=style, shot_id=shot_id)
    for cand in (base, *(base.with_suffix(s) for s in _STILL_SUFFIXES)):
        if cand.exists():
            return cand
    return None


def clip_paths(out_dir, model_key: str, style: str, shot_id: str) -> tuple[Path, Path]:
    d = Path(out_dir) / model_key / style
    return d / f"{shot_id}.mp4", d / f"{shot_id}.json"


# --- the two CPU tiers, behind the same generator interface as the video models --------------

class KenBurnsGenerator:
    """Naive tier: geometric pan/zoom of the keyframe (ken_burns.py). fps and size are set to the
    compared model's, so the tiers differ only in how motion is made."""
    name = "ken_burns"
    memory_plan = "cpu"

    def __init__(self, fps=CLIP_FPS, num_frames=CLIP_FRAMES, size=CLIP_SIZE):
        self.fps, self.num_frames, self.size = fps, num_frames, size

    def camera_control(self, move: str) -> dict:
        return {"mode": "geometry", "lora_repo": None, "lora_weight": None}

    def generate(self, image, prompt: str, move: str, seed: int, num_frames: int | None = None):
        return ken_burns_frames(image, move, fps=self.fps, size=self.size,
                                seconds=seconds_for_frames(num_frames or self.num_frames, self.fps))


class FlowInterpGenerator(KenBurnsGenerator):
    """Classical tier: optical-flow interpolation between keyframes (flow_interp.py)."""
    name = "flow_interp"

    def generate(self, image, prompt: str, move: str, seed: int, num_frames: int | None = None):
        return keyframe_clip(image, move, fps=self.fps, size=self.size,
                             seconds=seconds_for_frames(num_frames or self.num_frames, self.fps))


def default_generator_loader(model_key: str, moves: set[str], memory_plan: str | None = None, prompts=None):
    """prompts: every prompt the generator will be asked for; only the two_gpus plan needs them up front."""
    if model_key == "ken_burns":
        return KenBurnsGenerator()
    if model_key == "flow_interp":
        return FlowInterpGenerator()
    if memory_plan == "two_gpus":
        from scripts.animate.two_small_gpus import TwoCardGenerator
        return TwoCardGenerator.load(VIDEO_MODELS[model_key], list(prompts or []))
    from scripts.animate.models import DiffusersVideoGenerator

    return DiffusersVideoGenerator.load(VIDEO_MODELS[model_key], moves=moves, memory_plan=memory_plan)


# --- the run --------------------------------------------------------------------------------

def default_frame_plan(model_key: str):
    """shot -> frame plan for a video model; None for the tiers (they get one passed in)."""
    if model_key not in VIDEO_MODELS:
        return None
    spec = VIDEO_MODELS[model_key]
    return lambda shot: plan_for(spec, shot.duration_s)


def run_bakeoff(model_key: str, shots: list[Shot], stills_dir, out_dir, *, styles=STYLES,
                base_seed: int = 0, still_pattern: str = DEFAULT_STILL_PATTERN,
                load_generator=default_generator_loader, log=print, codec: str = "mp4v",
                frame_plan=None) -> dict:
    """Generate every missing clip for one model. Returns counts: generated, skipped, missing_still.

    load_generator(model_key, moves) -> generator is injectable so tests can pass a fake. It is
    called at most once, and only if at least one clip still has to be made.
    frame_plan(shot) -> {"num_frames", "seconds", "capped"} sets each clip's length; by default a
    video model's own plan (clip_length.plan_for). Generators whose generate() takes no
    num_frames make their own length.
    """
    if model_key not in VIDEO_MODELS and model_key not in TIERS:
        raise ValueError(f"unknown model {model_key!r}; choose from {list(VIDEO_MODELS) + list(TIERS)}")
    todo, counts = [], {"generated": 0, "skipped": 0, "missing_still": 0}
    for style in styles:
        for shot in shots:
            mp4, meta = clip_paths(out_dir, model_key, style, shot.shot_id)
            if mp4.exists() and meta.exists():
                counts["skipped"] += 1
                continue
            still = find_still(stills_dir, style, shot.shot_id, still_pattern)
            if still is None:
                counts["missing_still"] += 1
                log(f"[{model_key}] no still for {style}/{shot.shot_id}, skipping")
                continue
            todo.append((style, shot, still, mp4, meta))
    if not todo:
        log(f"[{model_key}] nothing to generate ({counts})")
        return counts

    from PIL import Image

    frame_plan = frame_plan or default_frame_plan(model_key)
    t_load = time.time()
    gen = load_generator(model_key, {shot.move for _, shot, _, _, _ in todo})
    log(f"[{model_key}] generator ready in {time.time() - t_load:.1f}s, {len(todo)} clips to make")
    takes_frames = accepts_num_frames(gen)
    used_codec = clip_codec(codec)
    for style, shot, still, mp4, meta in todo:
        prompt = video_prompt(shot, style)
        seed = clip_seed(shot.shot_id, base_seed)
        plan = frame_plan(shot) if frame_plan else None
        with Image.open(still) as im:
            image = im.convert("RGB")
        t0 = time.time()
        if plan and takes_frames:
            out = gen.generate(image, prompt, shot.move, seed, num_frames=plan["num_frames"])
        else:
            out = gen.generate(image, prompt, shot.move, seed)
        frames = to_uint8_frames(out)
        seconds = time.time() - t0
        fps = getattr(gen, "fps", CLIP_FPS)
        write_clip(frames, mp4, fps, codec=codec)
        record = {
            "model": model_key, "style": style, "shot_id": shot.shot_id, "move": shot.move,
            "graded_class": GRADED_CLASS[shot.move], "camera_control": gen.camera_control(shot.move),
            "prompt": prompt, "seed": seed, "base_seed": base_seed, "seconds": round(seconds, 3),
            "num_frames": int(frames.shape[0]), "fps": fps,
            "width": int(frames.shape[2]), "height": int(frames.shape[1]),
            "planned_frames": plan["num_frames"] if plan else None,
            "clip_seconds": round(frames.shape[0] / float(fps), 3),
            "capped": bool(plan and plan["capped"]), "duration_s": shot.duration_s,
            "codec": used_codec, "memory_plan": getattr(gen, "memory_plan", None),
            "characters": list(shot.characters), "people_in_frame": shot.people_in_frame,
            "scale": shot.scale, "still": str(still), "clip": mp4.name,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        tmp = meta.with_name(meta.stem + ".partial.json")
        tmp.write_text(json.dumps(record, indent=2))
        tmp.replace(meta)
        counts["generated"] += 1
        log(f"[{model_key}] {style}/{shot.shot_id} {shot.move} {seconds:.1f}s")
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate bake-off clips for one model or tier")
    ap.add_argument("--model", required=True, choices=[*VIDEO_MODELS, *TIERS])
    ap.add_argument("--shots", required=True, help="shot list JSON")
    ap.add_argument("--stills", required=True, help="directory of input stills")
    ap.add_argument("--out", required=True, help="clip output directory")
    ap.add_argument("--styles", nargs="+", default=list(STYLES))
    ap.add_argument("--subset", default=None, help='e.g. "video_subset"')
    ap.add_argument("--max-shots", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--still-pattern", default=DEFAULT_STILL_PATTERN)
    ap.add_argument("--reduced", type=int, default=None,
                    help="pick_reduced_shots(n) instead of --max-shots (the 2026-12-19 bake-off: 10)")
    ap.add_argument("--codec", default="h264", choices=["h264", "mp4v"])
    args = ap.parse_args(argv)
    shots = load_shots(args.shots, args.subset)
    shots = pick_reduced_shots(shots, args.reduced) if args.reduced else select_shots(shots, args.max_shots)
    counts = run_bakeoff(args.model, shots, args.stills, args.out, styles=args.styles,
                         base_seed=args.seed, still_pattern=args.still_pattern, codec=args.codec)
    print(counts)


if __name__ == "__main__":
    main()
