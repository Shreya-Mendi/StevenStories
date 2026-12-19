"""
Image bake-off: one image per (shot x style x prompt tier) for ONE model per run.

One model per run because Colab's disk cannot hold every candidate's weights at once. Images land in
    <out>/<model_key>/<style>/<tier>/<shot_id>.png
and every render's seconds, seed and prompt go to <out>/<model_key>/timings.json next to them.

Rules:
  - Fixed seeds. A shot's seed depends only on its id, so naive and cinematic renders of the same
    shot start from the same noise (a paired comparison) and reruns give the same image.
  - Resumable. An image that already exists is skipped, and if nothing is missing the model is
    never loaded. Images are written to a temp file and renamed, so a dropped Colab session cannot
    leave a half-written PNG that would be skipped later.
  - The renderer is injected (renderer_factory), so tests run the whole loop with a fake and no torch.

CLI:
    python -m scripts.stills.bakeoff --model z_image_turbo --out /content/drive/MyDrive/almighty-steven-outputs/stills_bakeoff
"""

import argparse
import inspect
import json
import os
import time
import zlib
from pathlib import Path

from scripts.stills.models import MODELS, ImageModel, get_model
from scripts.stills.prompts import STYLES, TIERS, build_prompt
from scripts.stills.shot_list import ROOT, load_story

BASE_SEED = 540
DEFAULT_OUT = ROOT / "data" / "processed" / "stills_bakeoff"
TIMINGS = "timings.json"


def seed_for(shot_id: str, base_seed: int = BASE_SEED) -> int:
    """Same shot, same seed, across models, styles, tiers and reruns."""
    return (base_seed * 1_000_003 + zlib.crc32(shot_id.encode())) % (2**31 - 1)


def image_relpath(style: str, tier: str, shot_id: str) -> str:
    return f"{style}/{tier}/{shot_id}.png"


def plan_jobs(model: ImageModel, story: dict, *, shot_ids=None, styles=None, tiers=TIERS,
              base_seed: int = BASE_SEED) -> list[dict]:
    """Every render this model owes, shot-major so a cut-short run still has paired tiers."""
    styles = [s for s in (styles or STYLES) if s in model.styles]
    shots = [s for s in story["shots"] if shot_ids is None or s["id"] in set(shot_ids)]
    jobs = []
    for shot in shots:
        for style in styles:
            for tier in tiers:
                p = build_prompt(shot, style, tier, model.prompt_format, model.uses_negative_prompt, story)
                jobs.append({"shot_id": shot["id"], "style": style, "tier": tier,
                             "seed": seed_for(shot["id"], base_seed),
                             "relpath": image_relpath(style, tier, shot["id"]), **p})
    return jobs


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def _done(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


# --- the real renderer (Colab only) -----------------------------------------------------------

def accepted_kwargs(fn, kwargs: dict) -> tuple[dict, list[str]]:
    """Keep the kwargs fn accepts; return (kept, dropped). A **kwargs signature keeps everything."""
    params = inspect.signature(fn).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs), []
    kept = {k: v for k, v in kwargs.items() if k in params}
    return kept, sorted(set(kwargs) - set(kept))


class DiffusersRenderer:
    """Wraps a loaded diffusers pipeline as render(prompt, negative_prompt, seed) -> PIL image."""

    def __init__(self, model: ImageModel, pipe, device: str = "cuda"):
        self.model, self.pipe, self.device = model, pipe, device
        self.dropped_kwargs: list[str] = []

    def __call__(self, prompt: str, negative_prompt: str | None, seed: int):
        import torch

        kwargs = {"prompt": prompt, "num_inference_steps": self.model.steps,
                  "width": self.model.width, "height": self.model.height,
                  "generator": torch.Generator(device=self.device).manual_seed(seed),
                  **self.model.guidance}
        if negative_prompt is not None:
            kwargs["negative_prompt"] = negative_prompt
        kwargs, dropped = accepted_kwargs(self.pipe.__call__, kwargs)
        self.dropped_kwargs = sorted(set(self.dropped_kwargs) | set(dropped))
        image = self.pipe(**kwargs).images[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return image


def load_renderer(model: ImageModel, device: str = "cuda", placement: str | None = None):
    """Load the model's diffusers pipeline as on its card. Needs torch and diffusers (Colab)."""
    import diffusers
    import torch

    cls = getattr(diffusers, model.pipeline_class)
    pipe = cls.from_pretrained(model.repo_id, torch_dtype=getattr(torch, model.dtype), **model.load_kwargs)
    if model.scheduler:
        pipe.scheduler = getattr(diffusers, model.scheduler).from_config(pipe.scheduler.config)
    placement = placement or model.placement
    if placement == "cuda":
        pipe.to(device)
    elif placement == "model_cpu_offload":
        pipe.enable_model_cpu_offload()
    elif placement == "group_offload":
        # Fallback for a transformer that does not fit: stream its layers from CPU, keep the rest on GPU.
        pipe.transformer.enable_group_offload(onload_device=torch.device(device),
                                              offload_device=torch.device("cpu"),
                                              offload_type="leaf_level", use_stream=True)
        for name in ("text_encoder", "vae"):
            if getattr(pipe, name, None) is not None:
                getattr(pipe, name).to(device)
    else:
        raise ValueError(f"unknown placement {placement!r}")
    return DiffusersRenderer(model, pipe, device)


# --- the loop ---------------------------------------------------------------------------------

def run_bakeoff(model_key: str, out_root: str | Path = DEFAULT_OUT, *, story: dict | None = None,
                shot_ids=None, styles=None, tiers=TIERS, base_seed: int = BASE_SEED, limit: int | None = None,
                renderer_factory=None, device: str = "cuda", placement: str | None = None,
                log=print) -> dict:
    """Render every missing image for one model. Returns counts for this run."""
    model = get_model(model_key)
    story = story or load_story()
    model_dir = Path(out_root) / model.key
    model_dir.mkdir(parents=True, exist_ok=True)
    timings_path = model_dir / TIMINGS
    timings = _read_json(timings_path) or {"model": model.key, "repo_id": model.repo_id,
                                           "eval_set_version": story["version"], "images": {}, "runs": []}

    jobs = plan_jobs(model, story, shot_ids=shot_ids, styles=styles, tiers=tiers, base_seed=base_seed)
    missing = [j for j in jobs if not _done(model_dir / j["relpath"])]
    already = len(jobs) - len(missing)
    todo = missing if limit is None else missing[:limit]
    run = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "device": device,
           "placement": placement or model.placement, "planned": len(jobs), "already_done": already,
           "rendered": 0, "load_seconds": None, "dropped_kwargs": []}
    log(f"[{model.key}] {len(jobs)} images planned, {already} already done, {len(todo)} to render")
    if not todo:
        return {"planned": len(jobs), "rendered": 0, "already_done": already}

    factory = renderer_factory or load_renderer
    t0 = time.perf_counter()
    renderer = factory(model, device=device, placement=placement)
    run["load_seconds"] = round(time.perf_counter() - t0, 2)

    for i, job in enumerate(todo):
        path = model_dir / job["relpath"]
        path.parent.mkdir(parents=True, exist_ok=True)
        t = time.perf_counter()
        image = renderer(job["prompt"], job["negative_prompt"], job["seed"])
        seconds = time.perf_counter() - t
        tmp = path.with_name(path.stem + ".tmp.png")
        image.save(tmp)
        os.replace(tmp, path)
        timings["images"][job["relpath"]] = {
            "shot_id": job["shot_id"], "style": job["style"], "tier": job["tier"], "seed": job["seed"],
            "seconds": round(seconds, 3), "warmup": i == 0, "prompt": job["prompt"],
            "negative_prompt": job["negative_prompt"], "width": model.width, "height": model.height,
            "steps": model.steps, "guidance": model.guidance,
        }
        run["rendered"] += 1
        run["dropped_kwargs"] = list(getattr(renderer, "dropped_kwargs", []))
        _write_json(timings_path, {**timings, "runs": timings["runs"] + [run]})
        log(f"  {job['relpath']}  {seconds:.1f}s")

    timings["runs"].append(run)
    _write_json(timings_path, timings)
    return {"planned": len(jobs), "rendered": run["rendered"], "already_done": already}


def main():
    ap = argparse.ArgumentParser(description="Image bake-off, one model per run")
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--styles", nargs="*", choices=STYLES)
    ap.add_argument("--tiers", nargs="*", choices=TIERS, default=list(TIERS))
    ap.add_argument("--shots", nargs="*", help="shot ids; default all 50")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=BASE_SEED)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--placement", choices=["cuda", "model_cpu_offload", "group_offload"])
    a = ap.parse_args()
    run_bakeoff(a.model, a.out, shot_ids=a.shots, styles=a.styles, tiers=a.tiers, base_seed=a.seed,
                limit=a.limit, device=a.device, placement=a.placement)


if __name__ == "__main__":
    main()
