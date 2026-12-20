"""
A writer's story to one still per shot: the first real film of round-one (asked for 2026-12-19, before
the full bake-off).

One model, no bake-off: Animagine XL 4.0 + xinsir ControlNet Union ProMax (models.ANIMAGINE_XL_4), anime
mode, 1344 x 768, SEEDS seeds per shot, then one pick per shot.

  - prompt: the cinematic tier in Animagine's tag order (prompts.animagine_tags). Each character's tags
    are word for word the same in every shot: in this version character consistency comes from the
    prompt alone (no reference image, no LoRA). Long prompts are encoded in chunks (renderers.py).
  - control: ControlNet conditioning, a trainable copy of the UNet's encoder that reads the control
    image and joins the frozen UNet through zero convolutions. The union model takes several control
    images at once, each with its type id. Every shot gets its reference's depth map; it also gets the
    reference's pose (main people only, structure.py) when a person was drawn AND the shot has a human
    character. Round-one's knitted doll drawn over a human skeleton would come out human-sized, so
    shots with only the doll get depth alone.
  - pick: framing first, then prompt match. Framing is the anime shotcheck ResNet-50 (transfer
    learning, our own grader) at 3 classes, close / medium / wide, compared with the planned size.
    Prompt match is CLIPScore between the still and the shot's beat (CLIP ViT-L/14). If no seed's
    framing matches, the best CLIPScore wins and the pick is flagged `framing_matched: false`.

Every step is resumable through scripts.colab_run.StageRun (HubStore on Colab, a folder in tests):
    store (HubStore prefix runs/a100):  <slug>/stills/{render_<shot>,grade,pick}.done, run_log.txt,
                                        artifacts/<path in repo> for every file below
    local:  data/processed/stills/<slug>/film/
                stills/<shot>_s<k>.png   all SEEDS x shots renders
                renders.json             prompt, seed, control, seconds, peak VRAM per render
                grades.json              shot size (3 classes + confidence), CLIPScore per render
                picks.json               the pick per shot with every seed's scores
                picked/<shot>.png        the picked still, ready for the animate stage
                contact_sheet.jpg        one row per shot: the beat, the seeds, the pick marked
            data/outputs/stills_<slug>_film.json   the run record (seed, git hash, n, timing)

On Colab:
    from scripts.stills.story_stills import run_story_stills
    run_story_stills(STORE)            # STORE = HubStore('ShreyaMendi/almighty-steven-runs', token=...)
CPU smoke run (fake renderer, stand-in graders, a folder store, run twice):
    python -m scripts.stills.story_stills --smoke
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from scripts.stills import bakeoff, structure
from scripts.stills.graders import SHOT_SIZE_CHECKPOINTS, clip_scores, planned_label, shot_size_match
from scripts.stills.models import get_candidate
from scripts.stills.prompts import build_prompt, is_human
from scripts.stills.shot_list import ROOT, load_story

SLUG = "round-one"
CANDIDATE = "animagine_xl_4"
MODE = "anime"
SEEDS = 4
# sha256 of the two shotcheck checkpoints, computed with shasum on the Mac 2026-12-19. A file pulled from
# the store must match, so a wrong or half-uploaded checkpoint stops the run before it grades anything.
CHECKPOINT_SHA256 = {
    "models/shotcheck_anime_resnet50_full_la_lr9e-05.pt":
        "9dc18d3d3df13309886facaf6102f1588fc755d6f5fa1e3ba86a88d3f4ad91ba",
    "models/shotcheck_resnet50_full.pt": "36c001561547dea10410936b60980c489f509a953fd92f95e3e3b4dbe50f5a57",
}
CODE_FILES = ["scripts/stills/story_stills.py", "scripts/stills/prompts.py", "scripts/stills/renderers.py",
              "scripts/stills/structure.py", "scripts/stills/graders.py", "scripts/stills/models.py"]
TESTS = ["tests/test_stills.py"]
PICK_RULE = ("framing first (anime shotcheck ResNet-50, 3 classes, equal to the planned close/medium/wide), "
             "then CLIPScore of the still against the beat; no framing match -> best CLIPScore, flagged")


def film_dir(slug: str = SLUG) -> Path:
    return bakeoff.DEFAULT_OUT / slug / "film"


def rel(p: Path) -> str:
    """Project-relative when under the project (saved paths survive a new runtime), else absolute."""
    p = Path(p).resolve()
    return p.relative_to(ROOT.resolve()).as_posix() if p.is_relative_to(ROOT.resolve()) else str(p)


def seeds_for(shot_id: str, n: int = SEEDS) -> list[int]:
    """Seed k of a shot; seed 0 is the one the bake-off uses for the same shot."""
    return [bakeoff.seed_for(shot_id, bakeoff.BASE_SEED + k) for k in range(n)]


def control_kind(shot: dict, story: dict, record: dict) -> str:
    """'both' (depth + pose) when the reference has a drawn person and a human is in the shot, else 'depth'."""
    humans = [c for c in shot["characters"] if is_human(story["characters"][c])]
    return "both" if record.get("people_drawn", 0) > 0 and humans else "depth"


def plan(story: dict, records: dict, cand_key: str = CANDIDATE, seeds: int = SEEDS, shot_ids=None) -> list[dict]:
    """Every render the film owes, shot-major."""
    cand = get_candidate(cand_key)
    jobs = []
    for shot in story["shots"]:
        if shot_ids is not None and shot["id"] not in shot_ids:
            continue
        p = build_prompt(shot, MODE, "cinematic", cand.prompt_format, cand.uses_negative_prompt, story)
        kind = control_kind(shot, story, records[shot["id"]])
        for k, seed in enumerate(seeds_for(shot["id"], seeds)):
            jobs.append({"shot_id": shot["id"], "k": k, "seed": seed, "control": kind,
                         "strength": cand.default_strength, "relpath": f"stills/{shot['id']}_s{k}.png", **p})
    return jobs


def _read(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


# --- 1. render ---------------------------------------------------------------------------------

def render_shot(jobs: list[dict], out: Path, slug: str, get_renderer, structure_root=structure.STRUCTURE_DIR,
                log=print) -> dict:
    """Render the missing seeds of one shot. Returns {rendered, already_done}."""
    cand = get_candidate(CANDIDATE)
    renders_path = out / "renders.json"
    renders = _read(renders_path) or {"candidate": cand.key, "label": cand.label, "slug": slug, "images": {}}
    todo = [j for j in jobs if not (out / j["relpath"]).exists()]
    if todo:
        renderer = get_renderer()
        state = get_renderer.__dict__.setdefault("renders", {"n": 0})     # warmup = this load's first render
        vram = bakeoff._vram()
        pose, depth = structure.load_maps(slug, todo[0]["shot_id"], structure_root)
        for job in todo:
            request = {"prompt": job["prompt"], "negative_prompt": job["negative_prompt"], "seed": job["seed"],
                       "control": {"kind": job["control"], "strength": job["strength"],
                                   "images": structure.control_images(job["control"], pose, depth,
                                                                      cand.both_controls)}}
            if vram:
                vram[0]()
            t = time.perf_counter()
            image = renderer(request)
            seconds = time.perf_counter() - t
            path = out / job["relpath"]
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + ".tmp.png")
            image.save(tmp)
            os.replace(tmp, path)
            renders["images"][job["relpath"]] = {
                **{k: job[k] for k in ("shot_id", "k", "seed", "control", "strength", "prompt", "negative_prompt")},
                "prompt_tokens": request.get("prompt_tokens"), "prompt_chunks": request.get("prompt_chunks"),
                "seconds": round(seconds, 3), "peak_vram_gb": vram[1]() if vram else None,
                "warmup": state["n"] == 0,
                "width": cand.width, "height": cand.height, "steps": cand.steps, "guidance": cand.guidance}
            state["n"] += 1
            _write(renders_path, renders)
            log(f"  {job['relpath']}  {seconds:.1f}s  control={job['control']}")
    return {"rendered": len(todo), "already_done": len(jobs) - len(todo)}


# --- 2. grade ----------------------------------------------------------------------------------

def fetch_from_store(store, relpath: str, root: Path = ROOT, sha256: str | None = None, log=print) -> Path:
    """Put a file the code needs (a grader checkpoint) at root/relpath, from the store if it is not here.

    Looks at the store path as given and under the store's prefix (HubStore: runs/a100/<path>), since a
    file can be uploaded either way. Checks sha256 when one is known."""
    dest = Path(root) / relpath
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(store, "repo_id"):                                     # HubStore
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import EntryNotFoundError
            for path_in_repo in (relpath, store._p(relpath)):
                try:
                    shutil.copy2(hf_hub_download(store.repo_id, path_in_repo, token=store.token, repo_type="model"),
                                 dest)
                    log(f"{relpath}: pulled from {store.repo_id}/{path_in_repo}")
                    break
                except EntryNotFoundError:
                    continue
        else:                                                             # LocalStore
            src = Path(store.root) / relpath
            if src.exists():
                shutil.copy2(src, dest)
                log(f"{relpath}: copied from {src}")
        if not dest.exists():
            raise FileNotFoundError(f"{relpath} is neither in the code zip nor in the store {store.describe()}")
    if sha256:
        import hashlib
        h = hashlib.sha256()
        with open(dest, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        got = h.hexdigest()
        if got != sha256:
            dest.unlink()
            raise ValueError(f"{relpath} has sha256 {got[:12]}..., expected {sha256[:12]}...; removed it")
    return dest


def grade(out: Path, story: dict, graders, log=print) -> dict:
    """Shot size (3 classes) and CLIPScore for every render not graded yet."""
    shots = {s["id"]: s for s in story["shots"]}
    renders = _read(out / "renders.json").get("images", {})
    grades = _read(out / "grades.json") or {"images": {}}
    todo = sorted(r for r in renders if r not in grades["images"] and (out / r).exists())
    log(f"[grade] {len(todo)} stills")
    if todo:
        paths = [out / r for r in todo]
        sizes = graders.shot_size(MODE)(paths)
        clip = clip_scores(graders.embedder.images(paths),
                           graders.embedder.texts([shots[renders[r]["shot_id"]]["beat"] for r in todo]))
        for r, size, c in zip(todo, sizes, clip):
            shot = shots[renders[r]["shot_id"]]
            grades["images"][r] = {"shot_id": shot["id"], "k": renders[r]["k"], "seed": renders[r]["seed"],
                                   "planned": shot["scale"], "planned_label": planned_label(shot["scale"], MODE),
                                   "seen": size["pred"], "confidence": round(float(size["confidence"]), 3),
                                   "seen5": size.get("pred5"), "match": shot_size_match(shot["scale"], size, MODE),
                                   "clip_score": round(float(c), 3)}
    grades["graders"] = graders.describe()
    _write(out / "grades.json", grades)
    return {"graded": len(todo), "total": len(grades["images"])}


# --- 3. pick + contact sheet -------------------------------------------------------------------

def pick(out: Path, story: dict, seeds: int = SEEDS, shot_ids=None) -> dict:
    """One still per shot: framing match first, then CLIPScore. Writes picks.json and picked/<shot>.png."""
    renders = _read(out / "renders.json")
    grades = _read(out / "grades.json")
    shots_out = []
    for shot in story["shots"]:
        if shot_ids is not None and shot["id"] not in shot_ids:
            continue
        rows = sorted((dict(g, path=rel(out / r)) for r, g in grades["images"].items() if g["shot_id"] == shot["id"]),
                      key=lambda g: g["k"])
        if len(rows) != seeds:
            raise ValueError(f"{shot['id']}: {len(rows)} graded stills, expected {seeds}")
        best = max(rows, key=lambda g: (g["match"], g["clip_score"], -g["k"]))
        picked = out / "picked" / f"{shot['id']}.png"
        picked.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bakeoff.resolve_path(best["path"]), picked)
        any_render = renders["images"][f"stills/{shot['id']}_s0.png"]
        shots_out.append({"shot_id": shot["id"], "beat": shot["beat"], "planned": shot["scale"],
                          "planned_label": best["planned_label"], "control": any_render["control"],
                          "pick": rel(picked), "picked_from": best["path"], "picked_seed": best["seed"],
                          "framing_matched": best["match"], "seeds": rows})
    picks = {"slug": renders["slug"], "candidate": renders["candidate"], "label": renders["label"],
             "seeds_per_shot": seeds, "rule": PICK_RULE, "graders": grades.get("graders"), "shots": shots_out,
             "summary": {"shots": len(shots_out),
                         "framing_matched": sum(s["framing_matched"] for s in shots_out),
                         "seeds_with_framing_match": sum(g["match"] for s in shots_out for g in s["seeds"]),
                         "mean_clip_picked": round(statistics.mean(
                             next(g["clip_score"] for g in s["seeds"] if g["path"] == s["picked_from"])
                             for s in shots_out), 3) if shots_out else None,
                         "mean_clip_all": round(statistics.mean(
                             g["clip_score"] for s in shots_out for g in s["seeds"]), 3) if shots_out else None}}
    _write(out / "picks.json", picks)
    return picks


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                       # Pillow before 10.1: one bitmap size only
        return ImageFont.load_default()


def contact_sheet(out: Path, picks: dict, thumb_w: int = 336, text_w: int = 440) -> Path:
    """One row per shot: id, planned size, control and the beat; then every seed, the pick boxed in green
    (orange when no seed's framing matched); under each seed what the grader saw and its CLIPScore."""
    first = Image.open(bakeoff.resolve_path(picks["shots"][0]["seeds"][0]["path"]))
    thumb_h = round(thumb_w * first.height / first.width)
    gap, cap, pad, head = 8, 24, 14, 56
    n = picks["seeds_per_shot"]
    width = text_w + n * (thumb_w + gap) + gap
    row_h = thumb_h + cap + pad
    sheet = Image.new("RGB", (width, head + row_h * len(picks["shots"])), "white")
    draw = ImageDraw.Draw(sheet)
    big, small = _font(22), _font(15)
    s = picks["summary"]
    draw.text((gap, 14), f"{picks['slug']}: {picks['label']}, {n} seeds per shot. Framing matched on "
                         f"{s['framing_matched']} of {s['shots']} picks. Green box: pick. Orange: pick without a "
                         f"framing match.", fill="black", font=big)
    for i, shot in enumerate(picks["shots"]):
        y = head + i * row_h
        draw.line([(0, y - pad // 2), (width, y - pad // 2)], fill=(210, 210, 210))
        draw.text((gap, y), f"{shot['shot_id']}  {shot['planned']} ({shot['planned_label']})", fill="black", font=big)
        draw.text((gap, y + 30), f"control: {'depth + pose' if shot['control'] == 'both' else 'depth'}",
                  fill=(90, 90, 90), font=small)
        for j, line in enumerate(textwrap.wrap(shot["beat"], 54)[:8]):
            draw.text((gap, y + 54 + j * 19), line, fill="black", font=small)
        for k, g in enumerate(shot["seeds"]):
            x = text_w + gap + k * (thumb_w + gap)
            sheet.paste(Image.open(bakeoff.resolve_path(g["path"])).convert("RGB").resize((thumb_w, thumb_h), Image.LANCZOS), (x, y))
            if g["path"] == shot["picked_from"]:
                color = (30, 170, 60) if shot["framing_matched"] else (235, 140, 20)
                draw.rectangle([x - 4, y - 4, x + thumb_w + 3, y + thumb_h + 3], outline=color, width=5)
            mark = "match" if g["match"] else "miss"
            draw.text((x, y + thumb_h + 4), f"seed {g['k']}: sees {g['seen']} {g['confidence']:.2f} ({mark}), "
                                            f"CLIP {g['clip_score']:.1f}", fill="black", font=small)
    path = out / "contact_sheet.jpg"
    sheet.save(path, quality=88)
    return path


# --- the whole step ----------------------------------------------------------------------------

def run_story_stills(store, slug: str = SLUG, seeds: int = SEEDS, smoke: bool = False, renderer_factory=None,
                     graders=None, device: str | None = None, shot_ids=None, run_tests_first: bool | None = None) -> dict:
    """Render, grade and pick the stills of one story. Rerun after a disconnect: finished steps are skipped
    and their files pulled back from the store. Returns the picks summary."""
    from scripts.colab_run import StageRun, run_tests
    from scripts.stills.graders import Graders

    device = device or ("cpu" if smoke else "cuda")
    run = StageRun(store, f"{slug}/stills")
    run.log(f"=== {slug} stills, one model (smoke={smoke}); {run.restore()} files restored from "
            f"{run.store.describe()}")
    if run_tests_first if run_tests_first is not None else not smoke:
        run_tests(run, TESTS)
    story = load_story(structure.story_path(slug))
    try:
        records = structure.load_records(slug)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"no control images for {slug!r} in {structure.STRUCTURE_DIR / slug}. Build them on the Mac and "
            f"rebuild the code zip: python -m scripts.stills.structure --slug {slug} --reference-dir "
            "<main checkout>/data/processed/reference --references <main checkout>/stories/<slug>/references.json; "
            "python scripts/colab_bundle.py") from None
    out = film_dir(slug)
    out.mkdir(parents=True, exist_ok=True)
    jobs = plan(story, records, seeds=seeds, shot_ids=shot_ids)
    cand = get_candidate(CANDIDATE)
    held = {}

    def get_renderer():
        if "r" not in held:
            from scripts.stills.renderers import load_renderer
            t = time.perf_counter()
            held["r"] = (renderer_factory or load_renderer)(cand, device=device, character_reference=False,
                                                           log=run.log)
            run.log(f"{cand.label} loaded in {time.perf_counter() - t:.0f}s")
        return held["r"]

    t0 = time.time()
    for sid in dict.fromkeys(j["shot_id"] for j in jobs):
        run.step(f"render_{sid}",
                 lambda sid=sid: render_shot([j for j in jobs if j["shot_id"] == sid], out, slug, get_renderer,
                                             log=run.log),
                 [f"{rel(out)}/stills/{sid}_s*.png", f"{rel(out)}/renders.json"])
    held.clear()
    get_renderer.__dict__.pop("renders", None)
    bakeoff.release()

    def grade_all():
        ckpt = SHOT_SIZE_CHECKPOINTS[MODE]                   # the smoke run's store holds a dummy file
        fetch_from_store(run.store, ckpt, sha256=None if smoke else CHECKPOINT_SHA256.get(ckpt), log=run.log)
        return grade(out, story, graders or Graders(stand_in=smoke, device=device), log=run.log)

    run.step("grade", grade_all, [f"{rel(out)}/grades.json"])

    def pick_all():
        picks = pick(out, story, seeds, shot_ids)
        contact_sheet(out, picks)
        renders = _read(out / "renders.json")["images"]
        timed = [r["seconds"] for r in renders.values() if not r.get("warmup")] or [r["seconds"] for r in renders.values()]
        from src.almighty.runlog import save_results
        save_results(f"stills_{slug}_film", stage="stills", model=cand.label, split=slug,
                     n={"shots": picks["summary"]["shots"], "stills": len(renders)},
                     metrics={**picks["summary"], "median_seconds_per_still": round(statistics.median(timed), 3),
                              "peak_vram_gb": max((r["peak_vram_gb"] for r in renders.values()
                                                   if r.get("peak_vram_gb") is not None), default=None)},
                     code_files=CODE_FILES, seed=bakeoff.BASE_SEED, seconds=time.time() - t0,
                     config={"candidate": cand.key, "mode": MODE, "seeds_per_shot": seeds, "steps": cand.steps,
                             "guidance": cand.guidance, "width": cand.width, "height": cand.height,
                             "control_strength": cand.default_strength, "rule": PICK_RULE, "smoke": smoke},
                     extra={"picks": rel(out / "picks.json"), "contact_sheet": rel(out / "contact_sheet.jpg"),
                            "graders": picks["graders"]})
        return picks["summary"]

    summary = run.step("pick", pick_all, [f"{rel(out)}/picks.json", f"{rel(out)}/picked/*.png",
                                          f"{rel(out)}/contact_sheet.jpg", f"data/outputs/stills_{slug}_film.json"])
    run.log(f"=== {slug} stills done: {summary}; picks in {rel(out / 'picks.json')}, store {run.store.describe()}")
    return summary


# --- CPU smoke run -----------------------------------------------------------------------------

def smoke(workdir: str | Path | None = None, slug: str = SLUG) -> dict:
    """Copy the code and the real story to a temp folder, build control images from a made-up reference,
    run the step twice on a CPU (the second time on a 'fresh runtime') and report what happened."""
    from scripts.stills.colab_stills import _synthetic_reference

    tmp = Path(workdir or tempfile.mkdtemp(prefix="story_stills_smoke_"))
    for item in ["scripts", "src", "tests", "setup.py", f"stories/{slug}/story.json"]:
        src, dst = ROOT / item, tmp / item
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    story = load_story(tmp / "stories" / slug / "story.json")
    refs = _synthetic_reference(tmp / "reference", {slug: story})
    structure.build(slug, story, refs[slug], reference_dir=tmp / "reference",
                    out_dir=tmp / "data" / "processed" / "stills" / "structure")
    store = tmp / "store"
    ckpt = SHOT_SIZE_CHECKPOINTS[MODE]
    (store / ckpt).parent.mkdir(parents=True, exist_ok=True)
    (store / ckpt).write_bytes(b"not a real checkpoint")
    code = ("from scripts.stills.story_stills import run_story_stills\n"
            "from scripts.stills.renderers import fake_factory\n"
            f"run_story_stills({str(store)!r}, slug={slug!r}, smoke=True, renderer_factory=fake_factory())\n")
    env = {**os.environ, "PYTHONPATH": str(tmp), "HF_HUB_OFFLINE": "1"}
    seconds, copied = [], None
    for attempt in (1, 2):
        if attempt == 2:      # a reconnect lands on a fresh runtime: only the code zip is there
            for d in ["runs", "models", "data/outputs", f"data/processed/stills/{slug}"]:
                shutil.rmtree(tmp / d, ignore_errors=True)
        t0 = time.time()
        res = subprocess.run([sys.executable, "-c", code], cwd=tmp, env=env, capture_output=True, text=True)
        seconds.append(round(time.time() - t0, 1))
        if res.returncode != 0:
            raise RuntimeError(f"smoke run {attempt} failed:\n{res.stdout[-4000:]}\n{res.stderr[-4000:]}")
        copied = copied if copied is not None else (tmp / ckpt).read_bytes() == (store / ckpt).read_bytes()
    log = (tmp / "runs" / slug / "stills" / "run_log.txt").read_text()
    second = log.split(f"=== {slug} stills, one model")[-1]
    out = tmp / "data" / "processed" / "stills" / slug / "film"
    return {"workdir": str(tmp), "seconds": seconds, "log": log, "second_run": second,
            "restored_on_rerun": int(second.split("; ")[1].split(" files restored")[0]),
            "done_markers": sorted(p.name for p in (store / slug / "stills").glob("*.done")),
            "store_files": sorted(p.relative_to(store).as_posix() for p in store.rglob("*") if p.is_file()),
            "picks": json.loads((out / "picks.json").read_text()), "film_dir": str(out),
            "checkpoint_copied": copied}


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        r = smoke()
        print(f"smoke runs took {r['seconds']} s in {r['workdir']}\n{r['log']}")
        print(json.dumps(r["picks"]["summary"], indent=1))
