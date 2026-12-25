"""
The timing probe: one clip per video model on one shot, before any bake-off clip is made.

Why: the three models differ by ~2x in size (34.6 to 75.1 GB of weights) and in how they fit a
40 GB A100 (model offload vs sequential offload), and nothing on a card says how long a clip takes
on our card. The probe measures it, then the bake-off runs only the 2 fastest models that fit
(Shreya's cut, 2026-12-19), and the A100 time of the bake-off is projected from measured numbers,
not guessed.

Per model the probe records: seconds to load, seconds per clip (load excluded), frames, fps, size,
seconds of compute per second of video, peak GPU memory (torch.cuda.max_memory_allocated and
max_memory_reserved), peak CPU memory of the process (ru_maxrss), and which memory plan worked.

Memory plans (models.MEMORY_PLANS) are tried in the order the model lists them: when a clip runs
out of GPU memory, the model is unloaded and loaded again with the next plan (for example model
offload, then sequential offload). Any other error stops that model and is recorded.

Every model gets the same shot (bakeoff.probe_shot), the same mode (live_action), the same seed and
a minimum-length clip (MIN_CLIP_S at the model's fps and frame rule), so the times compare.

Pick rule: among models whose clip finished (they fit), the k=2 with the fewest seconds of compute
per second of video. Per second of video, not per clip, because Wan2.1 runs at 16 fps and the others
at 24, so a "clip" is not the same amount of work. Ties go to the lineup order.
"""

import resource
import sys
import time

from scripts.animate.bakeoff import Shot, video_prompt, clip_seed
from scripts.animate.clip_length import plan_for
from scripts.animate.clips import clip_codec, to_uint8_frames, write_clip
from scripts.animate.models import LINEUP, VIDEO_MODELS, accepts_num_frames
from src.almighty import runlog

PROBE_NAME = "animate_timing_probe"
PROBE_STYLE = "live_action"
CARD_GB = 40.0
CODE_FILES = ["scripts/animate/timing_probe.py", "scripts/animate/models.py",
              "scripts/animate/clip_length.py", "scripts/animate/bakeoff.py",
              "scripts/animate/clips.py"]


def is_oom(exc: BaseException) -> bool:
    """CUDA out of memory, from torch's own class or the message (RuntimeError on older torch)."""
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except ImportError:
        pass
    return "out of memory" in str(exc).lower()


def _cuda():
    try:
        import torch

        return torch if torch.cuda.is_available() else None
    except ImportError:
        return None


def reset_gpu_peak() -> None:
    torch = _cuda()
    if torch is not None:
        torch.cuda.empty_cache()
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)


def gpu_peak() -> dict:
    torch = _cuda()
    if torch is None:
        return {"gpu": None, "gpu_total_gb": None, "peak_allocated_gb": None, "peak_reserved_gb": None}
    _, total = torch.cuda.mem_get_info()
    cards = torch.cuda.device_count()
    each = {"peak_allocated_gb_by_card": [round(torch.cuda.max_memory_allocated(i) / 1e9, 2)
                                          for i in range(cards)]} if cards > 1 else {}
    return {"gpu": torch.cuda.get_device_name(0), "gpu_total_gb": round(total / 1e9, 2),
            "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2), **each}


def peak_rss_gb() -> float:
    """Peak resident memory of this process (ru_maxrss is KB on Linux, bytes on macOS)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1e9 if sys.platform == "darwin" else 1e6), 2)


def cpu_ram_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        return None


def _unload(gen) -> None:
    if gen is not None and hasattr(gen, "unload"):
        gen.unload()
    import gc

    gc.collect()
    torch = _cuda()
    if torch is not None:
        torch.cuda.empty_cache()


def probe_model(model_key: str, shot: Shot, image, out_dir, *, load, style: str = PROBE_STYLE,
                base_seed: int = 0, codec: str = "h264", plans=None, keyframe_source: str = "stills",
                log=print) -> dict:
    """One clip with one model. load(model_key, memory_plan) -> generator.

    Returns the probe record; record["fits"] is False when no memory plan finished a clip.
    """
    spec = VIDEO_MODELS[model_key]
    plan = plan_for(spec, None)  # minimum-length clip, the same seconds for every model
    prompt = video_prompt(shot, style)
    seed = clip_seed(shot.shot_id, base_seed)
    record = {"model": model_key, "repo_id": spec.repo_id, "shot_id": shot.shot_id, "style": style,
              "move": shot.move, "prompt": prompt, "seed": seed, "keyframe_source": keyframe_source,
              "planned_frames": plan["num_frames"], "fps": spec.fps, "plans_tried": [],
              "fits": False, "error": None, "cpu_ram_total_gb": cpu_ram_gb()}
    for mem in plans or spec.memory_plans:
        gen = None
        try:
            t0 = time.time()
            gen = load(model_key, mem)
            load_s = time.time() - t0
            reset_gpu_peak()
            t1 = time.time()
            if accepts_num_frames(gen):
                out = gen.generate(image, prompt, shot.move, seed, num_frames=plan["num_frames"])
            else:
                out = gen.generate(image, prompt, shot.move, seed)
            frames = to_uint8_frames(out)
            gen_s = time.time() - t1
            peak = gpu_peak()
            fps = getattr(gen, "fps", spec.fps)
            mp4 = write_clip(frames, f"{out_dir}/{model_key}/{style}/{shot.shot_id}.mp4", fps,
                             codec=codec)
            clip_s = frames.shape[0] / float(fps)
            record.update({
                "fits": True, "memory_plan": mem, "load_seconds": round(load_s, 1),
                "seconds_per_clip": round(gen_s, 2), "num_frames": int(frames.shape[0]),
                "clip_seconds": round(clip_s, 3), "width": int(frames.shape[2]),
                "height": int(frames.shape[1]),
                "seconds_per_video_second": round(gen_s / clip_s, 2), **peak,
                "fits_40gb_card": (peak["peak_reserved_gb"] is None
                                   or peak["peak_reserved_gb"] <= CARD_GB),
                "peak_rss_gb": peak_rss_gb(), "clip": str(mp4), "codec": clip_codec(codec)})
            record["plans_tried"].append({"plan": mem, "outcome": "ok"})
            log(f"[probe {model_key}] {mem}: {gen_s:.1f}s for {frames.shape[0]} frames "
                f"({record['seconds_per_video_second']} s per video second), peak {peak}")
            _unload(gen)
            return record
        except Exception as e:  # noqa: BLE001 (recorded, then the next plan or the next model)
            oom = is_oom(e)
            record["plans_tried"].append({"plan": mem, "outcome": "oom" if oom else "error",
                                          "error": f"{type(e).__name__}: {str(e)[:300]}"})
            log(f"[probe {model_key}] {mem}: {'OUT OF MEMORY' if oom else 'ERROR'} {e}")
            _unload(gen)
            if not oom:
                record["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                break
    record["peak_rss_gb"] = peak_rss_gb()
    return record


def pick_models(records: list[dict], k: int = 2, order=LINEUP) -> dict:
    """The k fastest models that fit (seconds of compute per second of video), with reasons."""
    rank = {m: i for i, m in enumerate(order)}
    ok = [r for r in records if r.get("fits") and r.get("fits_40gb_card", True)]
    ok.sort(key=lambda r: (r["seconds_per_video_second"], rank.get(r["model"], 99)))
    picked = [r["model"] for r in ok[:k]]
    reasons = {}
    for r in records:
        if r["model"] in picked:
            reasons[r["model"]] = f"picked: {r['seconds_per_video_second']} s per video second"
        elif not r.get("fits"):
            reasons[r["model"]] = f"dropped: no memory plan finished a clip ({r.get('error') or 'OOM'})"
        elif not r.get("fits_40gb_card", True):
            reasons[r["model"]] = f"dropped: peak {r['peak_reserved_gb']} GB exceeds a 40 GB card"
        else:
            reasons[r["model"]] = f"dropped: slower ({r['seconds_per_video_second']} s per video second)"
    return {"picked": picked, "reasons": reasons, "rule": f"{k} fastest that fit, s per video second"}


def project_minutes(records: list[dict], models, shots: list[Shot], n_modes: int = 2) -> dict:
    """Projected bake-off minutes per model: clips x seconds per clip, scaled linearly by each
    shot's frame count relative to the probe clip. Attention cost grows faster than linearly in
    frames, so for shots longer than the probe clip this is a lower bound."""
    by = {r["model"]: r for r in records}
    out = {}
    for m in models:
        r, spec = by[m], VIDEO_MODELS[m]
        per_frame = r["seconds_per_clip"] / r["num_frames"]
        secs = sum(per_frame * plan_for(spec, s.duration_s)["num_frames"] for s in shots) * n_modes
        out[m] = {"clips": len(shots) * n_modes, "minutes": round(secs / 60, 1),
                  "seconds_per_clip_probe": r["seconds_per_clip"]}
    out["total_minutes"] = round(sum(v["minutes"] for v in out.values()), 1)
    return out


def save_probe(records: list[dict], pick: dict, projection: dict | None = None,
               seconds: float | None = None):
    return runlog.save_results(
        PROBE_NAME, stage="animate", model="+".join(r["model"] for r in records),
        split="eval_shots/probe_shot", n={"models": len(records), "clips": sum(r["fits"] for r in records)},
        metrics={r["model"]: {k: r.get(k) for k in ("fits", "memory_plan", "seconds_per_clip",
                                                     "seconds_per_video_second", "load_seconds",
                                                     "peak_reserved_gb", "num_frames", "width",
                                                     "height", "fps")} for r in records},
        code_files=CODE_FILES,
        config={"card_gb": CARD_GB, "style": PROBE_STYLE, "pick_rule": pick["rule"]},
        seed=records[0]["seed"] if records else None, seconds=seconds,
        extra={"records": records, "pick": pick, "projection": projection})
