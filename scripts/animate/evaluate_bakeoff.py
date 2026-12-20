"""
Scores bake-off clips, per model and render style, with the same code for every tier and model.

Metrics, and why each one:
  - camera_accuracy: share of clips whose graded class (camera_grader.py) matches the requested
    move's graded class. This is the planned-camera-move question the project asks.
  - camera_macro_f1: shot lists are not balanced across moves, so accuracy alone can hide a class
    the model never gets right (course practice: macro-F1 over accuracy under imbalance).
  - confusion: requested class (rows) vs graded class (columns), for the error analysis.
  - accuracy_by_control: for LTX-2, accuracy split by LoRA-driven moves vs prompt-only moves
    (pan and tilt have no LoRA), which is the cleanest read on what the LoRAs buy.
  - temporal_consistency_ssim: mean SSIM between consecutive frames. High means no flicker or
    morphing. A static clip scores near 1, so read it next to camera accuracy, not alone.
  - temporal_consistency_ssim_8fps: the same on frames resampled to one every 1/8 s. Consecutive
    frames at 24 fps are closer together than at 16 fps (Wan2.1), so plain SSIM would favor the
    24 fps models; on a shared time grid it does not.
  - identity_to_keyframe, identity_min (identity.py): CLIP similarity of the main subject's crop
    to the first frame, over clips whose shot has a character and where a person was found;
    n_identity says how many clips that is.
  - clip_temporal_consistency (optional, Colab): the same idea with CLIP embeddings, closer to
    "is it still the same scene" than pixel structure is.
  - seconds_per_clip: wall-clock generation time per clip (model load excluded), and
    seconds_per_video_second, which compares models with different fps and clip lengths.

Winner per mode (pick_winners): highest camera accuracy on that mode's clips; ties go to the higher
identity_to_keyframe, then to the faster model. The planned move is the product, so camera
accuracy leads; identity and speed only break ties.

Grader thresholds come from data/outputs/animate_grader_check.json when it exists (the instrument
check), else from the built-in defaults; the results JSON records which.

Caveat for the tier rows: the grader's thresholds are tuned on synthetic Ken Burns clips, so the
naive tier's camera accuracy is close to guaranteed. Its weakness (no parallax, nothing in the
scene moves) is not something this metric sees.

Usage:
    python -m scripts.animate.evaluate_bakeoff --model ltx2-19b --clips <clips dir>
    python -m scripts.animate.evaluate_bakeoff --tiers --shots data/examples/eval_shots.json \\
        --subset video_subset --stills <dir> --clips <dir>
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from scripts.animate.bakeoff import (
    DEFAULT_STILL_PATTERN, STYLES, TIERS, load_shots, run_bakeoff, select_shots,
)
from scripts.animate.camera_grader import (
    ANALYSIS_WIDTH, Thresholds, clip_temporal_consistency, confusion, grade_clip, load_thresholds,
    temporal_consistency,
)
from scripts.animate.camera_moves import GRADED_CLASSES
from scripts.animate.clips import read_clip
from scripts.animate.models import VIDEO_MODELS
from src.almighty import runlog

CODE_FILES = [
    "scripts/animate/evaluate_bakeoff.py", "scripts/animate/bakeoff.py",
    "scripts/animate/camera_grader.py", "scripts/animate/camera_moves.py",
    "scripts/animate/ken_burns.py", "scripts/animate/flow_interp.py",
    "scripts/animate/models.py", "scripts/animate/clips.py", "scripts/animate/identity.py",
    "scripts/animate/clip_length.py",
]
CONSISTENCY_FPS = 8.0
TIER_ORDER = ("ken_burns", "flow_interp")


def resample_to_fps(frames: np.ndarray, fps: float, target: float = CONSISTENCY_FPS) -> np.ndarray:
    """Frames at t = 0, 1/target, 2/target, ... (nearest frame), so clips at different frame rates
    are compared on the same time grid."""
    if not fps or fps <= target:
        return frames
    idx = np.unique(np.round(np.arange(0, len(frames) / fps, 1.0 / target) * fps).astype(int))
    return frames[idx[idx < len(frames)]]


def collect_clips(clips_dir, model_key: str) -> list[tuple[dict, Path]]:
    """(clip record, mp4 path) for every finished clip of one model."""
    out = []
    for meta in sorted((Path(clips_dir) / model_key).glob("*/*.json")):
        if meta.name.endswith(".partial.json"):
            continue
        mp4 = meta.with_suffix(".mp4")
        if mp4.exists():
            out.append((json.loads(meta.read_text()), mp4))
    return out


def evaluate_clip(record: dict, mp4: Path, thresholds: Thresholds, *, clip_embed=None,
                  identity_fn=None) -> dict:
    """Score one clip. identity_fn(frames) -> identity.clip_identity dict (Colab: YOLOX + CLIP);
    it only runs when the clip's shot has a character."""
    frames, file_fps = read_clip(mp4)
    fps = float(record.get("fps") or file_fps or 24)
    graded = grade_clip(frames, thresholds)
    secs = record.get("seconds")
    clip_s = len(frames) / fps
    row = {
        "model": record.get("model"),
        "style": record["style"], "shot_id": record["shot_id"], "move": record["move"],
        "requested": record["graded_class"], "predicted": graded["predicted"],
        "correct": graded["predicted"] == record["graded_class"],
        "control": (record.get("camera_control") or {}).get("mode", "prompt"),
        "tx": graded["tx"], "ty": graded["ty"], "zoom": graded["zoom"],
        "tx_median": graded["tx_median"], "ty_median": graded["ty_median"],
        "ssim": temporal_consistency(frames),
        "ssim_8fps": temporal_consistency(resample_to_fps(frames, fps)),
        "seconds": secs, "num_frames": int(frames.shape[0]), "fps": fps,
        "clip_seconds": round(clip_s, 3),
        "seconds_per_video_second": round(secs / clip_s, 3) if secs is not None else None,
        "characters": record.get("characters") or [], "scale": record.get("scale"),
        "identity_to_keyframe": None, "identity_min": None, "identity_pairwise": None,
    }
    if identity_fn is not None and row["characters"]:
        ident = identity_fn(frames)
        row.update({k: ident.get(k) for k in ("identity_to_keyframe", "identity_min",
                                              "identity_pairwise", "n_with_person")})
    if clip_embed is not None:
        row["clip_consistency"] = clip_temporal_consistency(frames, embed=clip_embed)
    return row


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"n_clips": 0}
    req = [r["requested"] for r in rows]
    pred = [r["predicted"] for r in rows]
    present = [c for c in GRADED_CLASSES if c in req]
    secs = [r["seconds"] for r in rows if r.get("seconds") is not None]
    out = {
        "n_clips": len(rows),
        "camera_accuracy": float(np.mean([r["correct"] for r in rows])),
        "camera_macro_f1": float(f1_score(req, pred, labels=present, average="macro", zero_division=0)),
        "confusion": confusion(req, pred),
        "accuracy_by_control": {
            c: {"n": sum(r["control"] == c for r in rows),
                "accuracy": float(np.mean([r["correct"] for r in rows if r["control"] == c]))}
            for c in sorted({r["control"] for r in rows})},
        "temporal_consistency_ssim": float(np.mean([r["ssim"] for r in rows])),
        "temporal_consistency_ssim_8fps": float(np.mean([r["ssim_8fps"] for r in rows]))
        if all("ssim_8fps" in r for r in rows) else None,
        "seconds_per_clip": float(np.mean(secs)) if secs else None,
        "seconds_per_clip_median": float(np.median(secs)) if secs else None,
    }
    spvs = [r["seconds_per_video_second"] for r in rows if r.get("seconds_per_video_second") is not None]
    out["seconds_per_video_second"] = float(np.mean(spvs)) if spvs else None
    ident = [r for r in rows if r.get("identity_to_keyframe") is not None]
    out["n_identity"] = len(ident)
    out["n_with_character"] = sum(bool(r.get("characters")) for r in rows)
    out["identity_to_keyframe"] = float(np.mean([r["identity_to_keyframe"] for r in ident])) if ident else None
    out["identity_min"] = float(np.mean([r["identity_min"] for r in ident])) if ident else None
    if all("clip_consistency" in r for r in rows):
        out["clip_temporal_consistency"] = float(np.mean([r["clip_consistency"] for r in rows]))
    return out


def evaluate_model(model_key: str, clips_dir, *, thresholds: Thresholds | None = None,
                   split: str = "eval_shots", clip_embed=None, save: bool = True, identity_fn=None,
                   only: set | None = None, name: str | None = None) -> dict:
    """Score every finished clip of one model, per style and overall, and save the results JSON.

    only: a set of (style, shot_id) to keep, so every row of a table covers the same clips.
    name: results file name (default animate_bakeoff_<model>).
    """
    t0 = time.time()
    source = "passed in"
    if thresholds is None:
        thresholds, source = load_thresholds()
    clips = collect_clips(clips_dir, model_key)
    if only is not None:
        clips = [(rec, mp4) for rec, mp4 in clips if (rec["style"], rec["shot_id"]) in only]
    if not clips:
        raise FileNotFoundError(f"no finished clips for {model_key} under {clips_dir}")
    rows = [evaluate_clip(rec, mp4, thresholds, clip_embed=clip_embed, identity_fn=identity_fn)
            for rec, mp4 in clips]
    styles = sorted({r["style"] for r in rows})
    metrics = {s: summarize([r for r in rows if r["style"] == s]) for s in styles}
    metrics["overall"] = summarize(rows)
    seeds = {rec.get("base_seed") for rec, _ in clips}
    result = {"metrics": metrics, "per_clip": rows}
    if save:
        result["path"] = str(runlog.save_results(
            name or f"animate_bakeoff_{model_key}", stage="animate", model=model_key, split=split,
            n={"clips": len(rows), "shots": len({r["shot_id"] for r in rows}),
               **{f"clips_{s}": metrics[s]["n_clips"] for s in styles}},
            metrics=metrics, code_files=CODE_FILES,
            config={"thresholds": {"translate": thresholds.translate, "zoom": thresholds.zoom},
                    "thresholds_source": source, "analysis_width": ANALYSIS_WIDTH,
                    "clips_dir": str(clips_dir), "identity": identity_fn is not None,
                    "consistency_fps": CONSISTENCY_FPS,
                    "model_card": VIDEO_MODELS[model_key].card_url if model_key in VIDEO_MODELS else None},
            seed=next(iter(seeds)) if len(seeds) == 1 else None, seconds=time.time() - t0,
            extra={"per_clip": rows},
        ))
    return result


def _key(m: dict) -> tuple:
    """Sort key for the winner: camera accuracy, then identity, then speed (all higher is better)."""
    ident = m.get("identity_to_keyframe")
    spvs = m.get("seconds_per_video_second")
    return (m["camera_accuracy"], -1.0 if ident is None else ident, -(spvs if spvs is not None else 1e9))


def pick_winners(results: dict[str, dict], styles=STYLES) -> dict:
    """{style: {"winner", "ranking"}} from evaluate_model results keyed by model."""
    out = {}
    for style in styles:
        scored = {m: r["metrics"][style] for m, r in results.items() if style in r["metrics"]}
        ranking = sorted(scored, key=lambda m: _key(scored[m]), reverse=True)
        out[style] = {"winner": ranking[0] if ranking else None, "ranking": [
            {"model": m, "camera_accuracy": scored[m]["camera_accuracy"],
             "identity_to_keyframe": scored[m].get("identity_to_keyframe"),
             "seconds_per_video_second": scored[m].get("seconds_per_video_second"),
             "n_clips": scored[m]["n_clips"]} for m in ranking]}
    return out


def tiers_table(winners: dict, clips_dir, *, thresholds: Thresholds | None = None, identity_fn=None,
                split: str = "eval_shots/reduced_bakeoff", save: bool = True) -> dict:
    """Naive (Ken Burns), classical (flow interpolation) and the winning video model, per mode, on
    exactly the same clips. Raises if a tier is missing a clip the others have."""
    t0 = time.time()
    table, per_clip = {}, {}
    for style, w in winners.items():
        model = w["winner"]
        keys = {(rec["style"], rec["shot_id"]) for rec, _ in collect_clips(clips_dir, model)
                if rec["style"] == style}
        for tier in (*TIER_ORDER, model):
            have = {(rec["style"], rec["shot_id"]) for rec, _ in collect_clips(clips_dir, tier)
                    if rec["style"] == style}
            if not keys <= have:
                raise ValueError(f"{tier} is missing {sorted(keys - have)} for {style}; every tier "
                                 "must cover the same shots")
            res = evaluate_model(tier, clips_dir, thresholds=thresholds, identity_fn=identity_fn,
                                 only=keys, save=False)
            label = "deep_learning" if tier == model else tier
            table.setdefault(style, {})[label] = {"model": tier, **res["metrics"][style]}
            per_clip.setdefault(style, {})[label] = res["per_clip"]
    out = {"table": table, "per_clip": per_clip}
    if save:
        out["path"] = str(runlog.save_results(
            "animate_tiers", stage="animate", model="ken_burns/flow_interp/" + "/".join(
                sorted({w["winner"] for w in winners.values()})), split=split,
            n={s: len(per_clip[s]["ken_burns"]) for s in per_clip},
            metrics=table, code_files=CODE_FILES,
            config={"winners": {s: w["winner"] for s, w in winners.items()},
                    "identity": identity_fn is not None},
            seconds=time.time() - t0, extra={"per_clip": per_clip}))
    return out


def _suggest_cause(row: dict) -> str:
    """A first guess from the numbers, to be checked by watching the clip."""
    if not row["correct"]:
        if row["predicted"] == "static":
            return ("graded static: total motion stayed under the grader's thresholds, so the model "
                    "may have ignored the camera sentence or moved too little in the clip length")
        if row["requested"] == "static":
            return ("asked for a locked-off shot but the frame moved: subject motion or a drifting "
                    "camera counts as camera motion in mean optical flow")
        return (f"moved {row['predicted']} instead of {row['requested']}: wrong direction or a "
                "subject moving across frame dominated the flow")
    if row.get("identity_to_keyframe") is not None:
        return ("camera right; among the lowest identity scores in this set, so check whether the "
                "subject drifts away from the keyframe")
    return "camera right; among the lowest frame-to-frame consistency here (flicker or morphing?)"


def mispredictions(rows: list[dict], k: int = 5) -> list[dict]:
    """The k clips to study: camera misses first, then the lowest identity, then the lowest
    consistency. Cause and mitigation are left for Shreya to write after watching each clip; the
    suggested cause is only a reading of the numbers."""
    misses = sorted([r for r in rows if not r["correct"]], key=lambda r: (r["style"], r["shot_id"]))
    rest = [r for r in rows if r["correct"]]
    rest.sort(key=lambda r: (r["identity_to_keyframe"] if r.get("identity_to_keyframe") is not None
                             else 1e9, r.get("ssim_8fps", r["ssim"])))
    out = []
    for r in (misses + rest)[:k]:
        out.append({
            "model": r.get("model"), "style": r["style"], "shot_id": r["shot_id"], "move": r["move"],
            "requested": r["requested"], "predicted": r["predicted"],
            "signals": {k2: r.get(k2) for k2 in ("tx", "ty", "zoom", "ssim_8fps", "identity_to_keyframe",
                                                 "identity_min")},
            "suggested_cause": _suggest_cause(r),
            "cause": "", "mitigation": "",
        })
    return out


def save_mispredictions(items: list[dict], clips_dir, strips_dir=None) -> str:
    """Save the template, with a first / middle / last frame strip per clip for looking at."""
    import cv2

    strips_dir = Path(strips_dir or runlog.OUTPUTS / "media" / "animate" / "mispredictions")
    strips_dir.mkdir(parents=True, exist_ok=True)
    for it in items:
        frames, _ = read_clip(Path(clips_dir) / it["model"] / it["style"] / f"{it['shot_id']}.mp4")
        strip = np.concatenate([frames[0], frames[len(frames) // 2], frames[-1]], axis=1)
        p = strips_dir / f"{it['model']}_{it['style']}_{it['shot_id']}.jpg"
        cv2.imwrite(str(p), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
        it["strip"] = str(p.relative_to(runlog.ROOT)) if p.is_relative_to(runlog.ROOT) else str(p)
    return str(runlog.save_results(
        "animate_mispredictions", stage="animate", model="+".join(sorted({i["model"] for i in items})),
        split="eval_shots/reduced_bakeoff", n={"items": len(items)},
        metrics={"items": len(items)}, code_files=CODE_FILES,
        config={"rule": "camera misses first, then lowest identity, then lowest consistency",
                "to_do": "watch each clip, then write cause and mitigation"},
        extra={"items": items}))


def evaluate_tiers(shots_path, stills_dir, clips_dir, *, styles=STYLES, subset: str | None = None,
                   max_shots: int | None = None, base_seed: int = 0,
                   still_pattern: str = DEFAULT_STILL_PATTERN, **kw) -> dict:
    """Make the Ken Burns and flow_interp clips on CPU, then score them like any model."""
    shots = select_shots(load_shots(shots_path, subset), max_shots)
    out = {}
    for tier in TIERS:
        run_bakeoff(tier, shots, stills_dir, clips_dir, styles=styles, base_seed=base_seed,
                    still_pattern=still_pattern)
        out[tier] = evaluate_model(tier, clips_dir, **kw)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score bake-off clips per model and style")
    ap.add_argument("--model", choices=[*VIDEO_MODELS, *TIERS])
    ap.add_argument("--tiers", action="store_true", help="generate and score ken_burns + flow_interp")
    ap.add_argument("--clips", required=True)
    ap.add_argument("--shots")
    ap.add_argument("--stills")
    ap.add_argument("--subset", default=None, help='e.g. "video_subset"')
    ap.add_argument("--max-shots", type=int, default=None)
    ap.add_argument("--still-pattern", default=DEFAULT_STILL_PATTERN)
    ap.add_argument("--clip", action="store_true", help="also CLIP consistency (needs torch)")
    args = ap.parse_args(argv)
    embed = None
    if args.clip:
        from scripts.animate.camera_grader import load_clip_embedder

        embed = load_clip_embedder()
    if args.tiers:
        if not (args.shots and args.stills):
            ap.error("--tiers needs --shots and --stills")
        res = evaluate_tiers(args.shots, args.stills, args.clips, subset=args.subset,
                             max_shots=args.max_shots, still_pattern=args.still_pattern,
                             clip_embed=embed)
        for tier, r in res.items():
            print(tier, json.dumps(r["metrics"]["overall"], indent=1)[:400], r.get("path"))
    elif args.model:
        r = evaluate_model(args.model, args.clips, clip_embed=embed)
        print(json.dumps(r["metrics"]["overall"], indent=1)[:600], r.get("path"))
    else:
        ap.error("pick --model or --tiers")


if __name__ == "__main__":
    main()
