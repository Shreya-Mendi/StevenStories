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
  - clip_temporal_consistency (optional, Colab): the same idea with CLIP embeddings, closer to
    "is it still the same scene" than pixel structure is.
  - seconds_per_clip: wall-clock generation time per clip (model load excluded).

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
    "scripts/animate/models.py", "scripts/animate/clips.py",
]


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


def evaluate_clip(record: dict, mp4: Path, thresholds: Thresholds, *, clip_embed=None) -> dict:
    frames, _ = read_clip(mp4)
    graded = grade_clip(frames, thresholds)
    row = {
        "style": record["style"], "shot_id": record["shot_id"], "move": record["move"],
        "requested": record["graded_class"], "predicted": graded["predicted"],
        "correct": graded["predicted"] == record["graded_class"],
        "control": (record.get("camera_control") or {}).get("mode", "prompt"),
        "tx": graded["tx"], "ty": graded["ty"], "zoom": graded["zoom"],
        "tx_median": graded["tx_median"], "ty_median": graded["ty_median"],
        "ssim": temporal_consistency(frames),
        "seconds": record.get("seconds"), "num_frames": int(frames.shape[0]),
    }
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
        "seconds_per_clip": float(np.mean(secs)) if secs else None,
        "seconds_per_clip_median": float(np.median(secs)) if secs else None,
    }
    if all("clip_consistency" in r for r in rows):
        out["clip_temporal_consistency"] = float(np.mean([r["clip_consistency"] for r in rows]))
    return out


def evaluate_model(model_key: str, clips_dir, *, thresholds: Thresholds | None = None,
                   split: str = "eval_shots", clip_embed=None, save: bool = True) -> dict:
    """Score every finished clip of one model, per style and overall, and save the results JSON."""
    t0 = time.time()
    source = "passed in"
    if thresholds is None:
        thresholds, source = load_thresholds()
    clips = collect_clips(clips_dir, model_key)
    if not clips:
        raise FileNotFoundError(f"no finished clips for {model_key} under {clips_dir}")
    rows = [evaluate_clip(rec, mp4, thresholds, clip_embed=clip_embed) for rec, mp4 in clips]
    styles = sorted({r["style"] for r in rows})
    metrics = {s: summarize([r for r in rows if r["style"] == s]) for s in styles}
    metrics["overall"] = summarize(rows)
    seeds = {rec.get("base_seed") for rec, _ in clips}
    result = {"metrics": metrics, "per_clip": rows}
    if save:
        result["path"] = str(runlog.save_results(
            f"animate_bakeoff_{model_key}", stage="animate", model=model_key, split=split,
            n={"clips": len(rows), "shots": len({r["shot_id"] for r in rows}),
               **{f"clips_{s}": metrics[s]["n_clips"] for s in styles}},
            metrics=metrics, code_files=CODE_FILES,
            config={"thresholds": {"translate": thresholds.translate, "zoom": thresholds.zoom},
                    "thresholds_source": source, "analysis_width": ANALYSIS_WIDTH,
                    "clips_dir": str(clips_dir),
                    "model_card": VIDEO_MODELS[model_key].card_url if model_key in VIDEO_MODELS else None},
            seed=next(iter(seeds)) if len(seeds) == 1 else None, seconds=time.time() - t0,
            extra={"per_clip": rows},
        ))
    return result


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
