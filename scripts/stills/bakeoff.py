"""
Rendering stills for one candidate: the bake-off and every later arm (tiers, focused experiment).

An ARM is one render recipe: prompt tier, control type and strength, and whether the character
reference image and the character LoRAs are on. The same loop renders every arm, so arms differ only
in what their recipe says.

    bakeoff        cinematic prompt + reference depth at the card's strength. Depth, because every shot
                   has a depth map, while a pose is empty for shots without people and unreliable on
                   close-ups (DWPose invents shoulders, 2026-12-19). No character reference: only the
                   SDXL family could take one, and the bake-off compares base models on equal terms.
    tier_naive     raw beat text (prompts.naive_prompt), no control             (the model before tuning)
    tier_middle    bakeoff + the character reference image                       (conditioned, no training)
    tier_deep      tier_middle + per-character LoRA and its trigger word          (fine-tuned)
    exp_*          the focused experiment: control type and strength (see experiment_arms)

Layout:  <out>/<slug>/<candidate>/<mode>/<arm>/<shot_id>.png
         <out>/<slug>/<candidate>/renders.json   seconds, peak VRAM, seed, prompt, recipe per image

Rules:
  - Fixed seeds: a shot's seed depends only on its id, so every arm and model starts from the same
    noise for that shot (paired comparisons) and reruns give the same image.
  - Resumable: an image that exists is skipped, and if nothing is missing the model is never loaded.
    Images go to a temp file and are renamed, so a dropped session cannot leave half a PNG.
  - An arm whose recipe resolves to one already rendered (Qwen-Image's middle tier is the bake-off,
    since its control pipeline takes no reference image) copies those images instead of re-rendering.
  - The renderer is injected (renderer_factory), so tests run everything with renderers.FakeRenderer.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from scripts.stills import structure
from scripts.stills.models import CANDIDATES, Candidate, get_candidate
from scripts.stills.prompts import build_prompt
from scripts.stills.shot_list import ROOT, load_story

BASE_SEED = 540
DEFAULT_OUT = ROOT / "data" / "processed" / "stills"
RENDERS = "renders.json"
LORA_WEIGHT = 1.0           # each character LoRA at full strength (alpha = rank, so scale 1)


@dataclass(frozen=True)
class Arm:
    prompt_tier: str = "cinematic"          # prompts.TIERS
    control: str | None = "depth"           # None, or one of structure.CONTROL_TYPES
    strength: float | None = None           # None: the candidate's card value
    character_reference: bool = False
    character_lora: bool = False

    def resolve(self, cand: Candidate) -> dict:
        """The recipe as it will actually run on this candidate (used to spot identical arms)."""
        return {"prompt_tier": self.prompt_tier, "control": self.control,
                "strength": None if self.control is None else (self.strength if self.strength is not None
                                                               else cand.default_strength),
                "character_reference": self.character_reference and cand.character_reference is not None,
                "character_lora": self.character_lora}


BAKEOFF = {"bakeoff": Arm()}
TIER_ARMS = {"tier_naive": Arm("naive", None), "tier_middle": Arm(character_reference=True),
             "tier_deep": Arm(character_reference=True, character_lora=True)}
EXPERIMENT_STRENGTHS = (0.5, 0.75, 1.0)


def experiment_arms(stage: str, kind: str | None = None) -> dict[str, Arm]:
    """The focused experiment, in two stages to keep it to 6 arms instead of a 10-arm grid.

    Stage a: which structure helps? text only vs pose vs depth vs both, all at strength 0.75.
    Stage b: how hard to push it? the stage-a winner at 0.5 and 1.0 (0.75 is reused from stage a)."""
    if stage == "a":
        return {"exp_text": Arm(control=None), **{f"exp_{k}_0.75": Arm(control=k, strength=0.75)
                                                   for k in structure.CONTROL_TYPES}}
    if kind not in structure.CONTROL_TYPES:
        raise ValueError(f"stage b needs a control type from stage a, got {kind!r}")
    return {f"exp_{kind}_{s}": Arm(control=kind, strength=s) for s in EXPERIMENT_STRENGTHS if s != 0.75}


def seed_for(shot_id: str, base_seed: int = BASE_SEED) -> int:
    """Same shot, same seed, across models, arms and reruns."""
    return (base_seed * 1_000_003 + zlib.crc32(shot_id.encode())) % (2**31 - 1)


def image_relpath(mode: str, arm: str, shot_id: str) -> str:
    return f"{mode}/{arm}/{shot_id}.png"


def candidate_dir(out_root, slug: str, cand_key: str) -> Path:
    return Path(out_root) / slug / cand_key


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def _done(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def plan_jobs(cand: Candidate, mode: str, arms: dict[str, Arm], story: dict, *, shot_ids=None,
              triggers: dict | None = None, base_seed: int = BASE_SEED) -> list[dict]:
    """Every render the arms owe, shot-major, so a cut-short run still has paired arms per shot."""
    if mode not in cand.modes:
        raise ValueError(f"{cand.key} is not a {mode} candidate")
    keep = None if shot_ids is None else set(shot_ids)
    jobs = []
    for shot in story["shots"]:
        if keep is not None and shot["id"] not in keep:
            continue
        for name, arm in arms.items():
            recipe = arm.resolve(cand)
            trig = {c: t for c, t in (triggers or {}).items() if c in shot["characters"]} if arm.character_lora else {}
            p = build_prompt(shot, mode, arm.prompt_tier, cand.prompt_format, cand.uses_negative_prompt, story,
                             triggers=trig or None)
            jobs.append({"shot_id": shot["id"], "mode": mode, "arm": name, "seed": seed_for(shot["id"], base_seed),
                         "relpath": image_relpath(mode, name, shot["id"]), "characters": list(shot["characters"]),
                         "recipe": recipe, "triggers": trig, **p})
    return jobs


def _vram():
    """(reset, peak_gb) on CUDA, else None. Peak is torch's allocator high-water mark for the render."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return torch.cuda.reset_peak_memory_stats, lambda: round(torch.cuda.max_memory_allocated() / 1e9, 2)


def release() -> None:
    """Drop a finished model before the next one loads (two Qwen-Image pipelines do not fit at once)."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def resolve_path(p) -> Path:
    """Paths saved in step results are relative to the project root, so they survive a new runtime."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def build_request(job: dict, cand: Candidate, slug: str, structure_root, char_refs: dict | None) -> dict:
    recipe = job["recipe"]
    request = {"prompt": job["prompt"], "negative_prompt": job["negative_prompt"], "seed": job["seed"]}
    if recipe["control"]:
        pose, depth = structure.load_maps(slug, job["shot_id"], structure_root)
        request["control"] = {"kind": recipe["control"], "strength": recipe["strength"],
                              "images": structure.control_images(recipe["control"], pose, depth, cand.both_controls)}
    if recipe["character_reference"]:
        request["character_refs"] = [Image.open(resolve_path(char_refs[c])).convert("RGB")
                                     for c in job["characters"] if c in (char_refs or {})]
    return request


def run_arms(cand_key: str, mode: str, arms: dict[str, Arm], *, story: dict | None = None, slug: str = "eval",
             out_root=DEFAULT_OUT, structure_root=structure.STRUCTURE_DIR, shot_ids=None,
             char_refs: dict | None = None, char_loras: dict | None = None, triggers: dict | None = None,
             renderer_factory=None, device: str = "cuda", memory_mode: str | None = None,
             base_seed: int = BASE_SEED, limit: int | None = None, log=print) -> dict:
    """Render every missing image of these arms for one candidate and mode. Returns counts."""
    cand = get_candidate(cand_key)
    story = story or load_story()
    cdir = candidate_dir(out_root, slug, cand.key)
    cdir.mkdir(parents=True, exist_ok=True)
    renders_path = cdir / RENDERS
    renders = _read_json(renders_path) or {"candidate": cand.key, "slug": slug, "story_version": story.get("version"),
                                           "images": {}, "runs": []}
    if any(a.character_lora for a in arms.values()) and not char_loras:
        raise ValueError("a LoRA arm needs char_loras {character: lora file}")

    jobs = plan_jobs(cand, mode, arms, story, shot_ids=shot_ids, triggers=triggers, base_seed=base_seed)
    missing = [j for j in jobs if not _done(cdir / j["relpath"])]
    counts = {"planned": len(jobs), "already_done": len(jobs) - len(missing), "copied": 0, "rendered": 0}

    # Same recipe and prompt already on disk under another arm: copy, do not render again.
    on_disk = {}
    for relpath, rec in renders["images"].items():
        if _done(cdir / relpath):
            on_disk.setdefault((rec["shot_id"], rec.get("mode"), json.dumps(rec.get("recipe"), sort_keys=True),
                                rec.get("prompt")), relpath)
    todo = []
    for j in missing:
        src = on_disk.get((j["shot_id"], mode, json.dumps(j["recipe"], sort_keys=True), j["prompt"]))
        if src:
            (cdir / j["relpath"]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cdir / src, cdir / j["relpath"])
            renders["images"][j["relpath"]] = {**renders["images"][src], "arm": j["arm"], "copied_from": src}
            counts["copied"] += 1
        else:
            todo.append(j)
    todo = todo if limit is None else todo[:limit]
    log(f"[{cand.key} {mode} {slug}] {counts['planned']} planned, {counts['already_done']} done, "
        f"{counts['copied']} copied from an identical arm, {len(todo)} to render")
    if counts["copied"]:
        _write_json(renders_path, renders)
    if not todo:
        return counts

    from scripts.stills.renderers import load_renderer
    factory = renderer_factory or load_renderer
    vram = _vram()
    groups: dict[bool, list[dict]] = {}
    for j in todo:
        groups.setdefault(j["recipe"]["character_reference"], []).append(j)
    for char_ref, group in groups.items():
        # LoRA jobs sorted by their character set, so each set of LoRAs is switched in once.
        group.sort(key=lambda j: (j["recipe"]["character_lora"], sorted(j["triggers"]), j["shot_id"]))
        renderer = None
        release()
        t0 = time.perf_counter()
        renderer = factory(cand, device=device, memory_mode=memory_mode, character_reference=char_ref, log=log)
        run = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mode": mode, "arms": sorted({j["arm"] for j in group}),
               "device": device, "memory_mode": memory_mode or cand.memory_mode, "character_reference": char_ref,
               "load_seconds": round(time.perf_counter() - t0, 2), "rendered": 0}
        for i, job in enumerate(group):
            loras = (sorted((str(resolve_path(char_loras[c])), LORA_WEIGHT) for c in job["triggers"])
                     if job["recipe"]["character_lora"] else [])
            if hasattr(renderer, "use_loras"):
                renderer.use_loras(loras)
            request = build_request(job, cand, slug, structure_root, char_refs)
            path = cdir / job["relpath"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if vram:
                vram[0]()
            t = time.perf_counter()
            image = renderer(request)
            seconds = time.perf_counter() - t
            tmp = path.with_name(path.stem + ".tmp.png")
            image.save(tmp)
            os.replace(tmp, path)
            renders["images"][job["relpath"]] = {
                "shot_id": job["shot_id"], "mode": mode, "arm": job["arm"], "seed": job["seed"],
                "recipe": job["recipe"], "prompt": job["prompt"], "negative_prompt": job["negative_prompt"],
                "triggers": job["triggers"], "loras": [Path(p).parent.name for p, _ in loras],
                "character_refs": len(request.get("character_refs") or []),
                "prompt_tokens": request.get("prompt_tokens"), "prompt_chunks": request.get("prompt_chunks"),
                "prompt_cut": request.get("prompt_cut"), "seconds": round(seconds, 3),
                "peak_vram_gb": vram[1]() if vram else None, "warmup": i == 0,
                "width": cand.width, "height": cand.height, "steps": cand.steps, "guidance": cand.guidance}
            run["rendered"] += 1
            counts["rendered"] += 1
            _write_json(renders_path, {**renders, "runs": renders["runs"] + [run]})
            log(f"  {job['relpath']}  {seconds:.1f}s")
        renders["runs"].append(run)
        _write_json(renders_path, renders)
    renderer = None
    release()
    return counts


def main():
    ap = argparse.ArgumentParser(description="Render one candidate's arms (bake-off by default)")
    ap.add_argument("--candidate", required=True, choices=sorted(CANDIDATES))
    ap.add_argument("--mode", required=True, choices=["live_action", "anime"])
    ap.add_argument("--slug", default="eval")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--shots", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--memory-mode")
    a = ap.parse_args()
    story = load_story(structure.story_path(a.slug))
    run_arms(a.candidate, a.mode, BAKEOFF, story=story, slug=a.slug, out_root=a.out, shot_ids=a.shots,
             limit=a.limit, memory_mode=a.memory_mode)


if __name__ == "__main__":
    main()
