"""
The animate stage on a Colab A100: timing probe, reduced bake-off, tiers, evaluation. One call,
resumable, every step pushed to the private Hugging Face store the moment it finishes.

It follows scripts/colab_run.py (StageRun steps with .done markers, HubStore, a zip and a download
at the end) and lives in its own file so the other stages' drivers are untouched.

Storage (Shreya, 2026-12-19): no Google Drive. What a run keeps goes to her PRIVATE Hugging Face repo
through HubStore, under runs/a100/animate/: result JSONs, the timing probe, the generated clips
(H.264 at the model's native size) and the misprediction strips. Never pushed: base model weights
(they re-download from their own repos) and any trailer or anime frame (nothing here reads them).

Steps, in order (a step that finished in an earlier session is skipped and its outputs pulled back):
  look                    the reduced shot list: 10 of the 20 video_subset shots (bakeoff.
                          pick_reduced_shots), their moves, scales, characters and frames per model;
                          which keyframes are there; a contact sheet of the keyframes
  probe_<model> (x3)      one ~3 s clip per model on the probe shot (timing_probe.py)
  pick                    the 2 fastest models that fit, and the projected bake-off minutes
  bakeoff_<model>_<mode>_p<k>   5 shots per step, so a disconnect loses at most 5 clips
  evaluate_<model>        camera grader, consistency, character identity, speed
  winners                 the best model per mode (camera accuracy, then identity, then speed)
  tiers_<mode>            Ken Burns and flow interpolation on the same shots at the winner's fps,
                          size and frame counts (CPU)
  tiers_table             naive / classical / deep learning, same clips, same n
  mispredictions          the 5 clips to study, with a frame strip each

smoke=True runs every step on CPU with fake video models (fakes.py), placeholder keyframes and a fake
detector and embedder, against a LocalStore, and no network (HF_HUB_OFFLINE=1 in smoke()).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from scripts.animate import bakeoff, keyframes as kf
from scripts.animate.bakeoff import (
    FlowInterpGenerator, KenBurnsGenerator, load_shots, pick_reduced_shots, probe_shot, run_bakeoff,
)
from scripts.animate.clip_length import plan_for
from scripts.animate.models import LINEUP, VIDEO_MODELS
from src.almighty.runlog import OUTPUTS, ROOT

STAGE = "animate"
CLIPS_REL = "data/outputs/media/animate/clips"
PROBE_REL = "data/outputs/media/animate/probe"
KEYFRAMES_REL = "data/processed/animate/keyframes"
PLACEHOLDER_REL = "data/processed/animate/placeholder_keyframes"
SHOTS_DEFAULT = "data/examples/eval_shots.json"
SUBSET_DEFAULT = "video_subset"
PART_SIZE = 5
DISK_MARGIN_GB = 30
ANIMATE_TESTS = ["tests/test_animate.py", "tests/test_animate_lineup.py",
                 "tests/test_animate_pipeline.py"]


def weights_root() -> Path:
    return Path("/content/weights") if Path("/content").exists() else ROOT / "weights"


# --- loading video models ----------------------------------------------------------------------

class GeneratorCache:
    """Keeps one loaded video model, so the bake-off steps of a model share one load."""

    def __init__(self, load):
        self.load, self.key, self.gen = load, None, None

    def get(self, model_key: str, memory_plan: str):
        if self.key != (model_key, memory_plan):
            self.clear()
            self.gen = self.load(model_key, memory_plan)
            self.key = (model_key, memory_plan)
        return self.gen

    def clear(self) -> None:
        if self.gen is not None and hasattr(self.gen, "unload"):
            self.gen.unload()
        self.gen, self.key = None, None
        from scripts import colab_session as cs

        cs.free_gpu()


def ensure_weights(model_key: str, run, token=None) -> str:
    """Download exactly the files the pipeline needs (model_files.download_needed). Colab only."""
    from scripts.animate.model_files import download_needed

    spec = VIDEO_MODELS[model_key]
    local = weights_root() / model_key
    t0 = time.time()
    download_needed(spec.repo_id, spec.folders, str(local), token=token)
    gb = sum(f.stat().st_size for f in local.rglob("*") if f.is_file()) / 1e9
    run.log(f"{model_key}: weights ready in {local} ({gb:.1f} GB, {time.time() - t0:.0f} s)")
    return str(local)


def release_weights(model_key: str, next_needed_gb: float, run) -> None:
    """Delete a model's local weights only when the disk cannot hold the next model as well."""
    local = weights_root() / model_key
    if not local.exists():
        return
    free = shutil.disk_usage(local).free / 1e9
    if free < next_needed_gb + DISK_MARGIN_GB:
        shutil.rmtree(local, ignore_errors=True)
        run.log(f"{model_key}: weights deleted ({free:.0f} GB free < {next_needed_gb:.0f} + "
                f"{DISK_MARGIN_GB} GB needed next)")


def real_loader(run, token=None):
    from scripts.animate.models import DiffusersVideoGenerator

    def load(model_key: str, memory_plan: str):
        source = ensure_weights(model_key, run, token)
        return DiffusersVideoGenerator.load(VIDEO_MODELS[model_key], memory_plan=memory_plan,
                                            source=source)

    return load


# --- identity tools ------------------------------------------------------------------------------

def identity_tools(smoke: bool):
    """identity_fn(frames) for evaluate_model, loaded once."""
    from scripts.animate.identity import clip_identity

    if smoke:
        from scripts.animate.fakes import fake_embed, fake_person_boxes

        return lambda frames: clip_identity(frames, fake_person_boxes, fake_embed)
    from scripts.animate.identity import PersonBoxes, clip_crop_embedder

    detect, embed = PersonBoxes(), clip_crop_embedder()
    return lambda frames: clip_identity(frames, detect, embed)


# --- steps ---------------------------------------------------------------------------------------

def data_look(shots, keyframes_dir: Path, modes, lineup) -> dict:
    """The reduced shot list, frames per model, keyframes found; saved and printed."""
    from collections import Counter

    from scripts.animate.camera_moves import GRADED_CLASS
    from src.almighty import runlog

    rows = [{"shot_id": s.shot_id, "scale": s.scale, "move": s.move, "graded": GRADED_CLASS[s.move],
             "characters": list(s.characters), "people_in_frame": s.people_in_frame,
             "duration_s": s.duration_s, "text": s.text,
             "frames": {m: plan_for(VIDEO_MODELS[m], s.duration_s)["num_frames"] for m in lineup}}
            for s in shots]
    found = kf.check_keyframes(keyframes_dir, [s.shot_id for s in shots], modes)
    summary = {"n_shots": len(rows), "graded": dict(Counter(r["graded"] for r in rows)),
               "scales": dict(Counter(r["scale"] for r in rows)),
               "with_character": sum(bool(r["characters"]) for r in rows),
               "keyframes": {m: v["found"] for m, v in found.items()},
               "probe_shot": probe_shot(shots).shot_id}
    sheet = contact_sheet(shots, keyframes_dir, modes)
    runlog.save_results("animate_shotlist", stage="animate", model="none",
                        split="eval_shots/reduced_bakeoff", n={"shots": len(rows)}, metrics=summary,
                        code_files=["scripts/animate/bakeoff.py", "scripts/animate/clip_length.py"],
                        config={"rule": "bakeoff.pick_reduced_shots(n=10, per_scale=2)"},
                        extra={"shots": rows, "keyframes_missing": {m: v["missing"] for m, v in found.items()},
                               "contact_sheet": sheet})
    return summary


def contact_sheet(shots, keyframes_dir: Path, modes, thumb=(208, 120)) -> str | None:
    """Keyframes side by side, one row per mode (our own generated stills only)."""
    import numpy as np
    from PIL import Image

    rows = []
    for mode in modes:
        tiles = []
        for s in shots:
            p = kf.keyframe_path(keyframes_dir, mode, s.shot_id)
            im = Image.open(p).convert("RGB").resize(thumb) if p else Image.new("RGB", thumb, (40, 40, 40))
            tiles.append(np.asarray(im))
        rows.append(np.concatenate(tiles, axis=1))
    out = OUTPUTS / "media" / "animate" / "keyframes_sheet.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(out, quality=85)
    return str(out.relative_to(ROOT))


def _probe_step(run, model_key, shot, keyframes_dir, load, retry: bool, smoke: bool):
    from PIL import Image

    from scripts.animate import timing_probe as tp
    from src.almighty import runlog

    def fn():
        started = run.store.read_text(f"{STAGE}/probe_{model_key}.started")
        if started and not retry:
            rec = {"model": model_key, "fits": False, "plans_tried": [],
                   "error": f"started {started} but never finished (runtime crash, likely CPU RAM, or a "
                            "disconnect); rerun with retry_probes=True to try again"}
        else:
            run.store.commit({}, {f"{STAGE}/probe_{model_key}.started": time.strftime("%Y-%m-%d %H:%M:%S")},
                             f"{STAGE}: probe {model_key} started")
            path = kf.keyframe_path(keyframes_dir, tp.PROBE_STYLE, shot.shot_id)
            source = "stills"
            if path is None:  # timing does not depend on the picture; the record says so
                ph = ROOT / PLACEHOLDER_REL
                kf.placeholder_keyframes([{"id": shot.shot_id, "scale": shot.scale,
                                           "characters": list(shot.characters),
                                           "people_in_frame": shot.people_in_frame}], ph,
                                         modes=(tp.PROBE_STYLE,))
                path, source = kf.keyframe_path(ph, tp.PROBE_STYLE, shot.shot_id), "placeholder"
            with Image.open(path) as im:
                image = im.convert("RGB")
            rec = tp.probe_model(model_key, shot, image, ROOT / PROBE_REL, load=load,
                                 keyframe_source=source, log=run.log)
            if not smoke:
                release_weights(model_key, max(VIDEO_MODELS[m].needed_gb or 0 for m in LINEUP), run)
        runlog.OUTPUTS.mkdir(parents=True, exist_ok=True)
        (runlog.OUTPUTS / f"animate_probe_{model_key}.json").write_text(json.dumps(rec, indent=1))
        return {k: rec.get(k) for k in ("fits", "memory_plan", "seconds_per_clip",
                                        "seconds_per_video_second", "peak_reserved_gb", "error")}

    return run.step(f"probe_{model_key}", fn, [f"data/outputs/animate_probe_{model_key}.json",
                                                f"{PROBE_REL}/{model_key}/**/*"])


def _chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def _winner_size(model_key: str, mode: str, clips_dir: Path) -> tuple[int, int]:
    """(width, height) of the winner's clips in this mode, so the tiers render at the same size."""
    metas = sorted(p for p in (clips_dir / model_key / mode).glob("*.json")
                   if not p.name.endswith(".partial.json"))
    rec = json.loads(metas[0].read_text())
    return int(rec["width"]), int(rec["height"])


def run_animate(store, *, keyframes: str | Path | None = None, shots_path: str = SHOTS_DEFAULT,
                subset: str = SUBSET_DEFAULT, n_shots: int = 10, modes=kf.MODES, lineup=LINEUP,
                k: int = 2, smoke: bool = False, token: str | None = None,
                retry_probes: bool = False, pull_keyframes: str | None = None,
                stop_after: str | None = None) -> dict:
    """The whole animate stage. keyframes: a folder in the keyframes.py layout (default
    data/processed/animate/keyframes). pull_keyframes: a store path whose files are laid out as
    <mode>/<shot_id>.png, pulled into that folder first (for example where the stills run pushed
    its keyframes). stop_after="pick" ends after the probe and the pick, so the projected bake-off
    minutes can be read before the bake-off is started."""
    from scripts import colab_session as cs
    from scripts.animate import evaluate_bakeoff as ev
    from scripts.animate import timing_probe as tp
    from scripts.colab_run import StageRun, run_tests, zip_and_download

    run = StageRun(store, STAGE)
    run.log(f"=== {STAGE} stage (smoke={smoke}); {run.restore()} files restored from {run.store.describe()}")
    keyframes_dir = Path(keyframes) if keyframes else ROOT / KEYFRAMES_REL
    clips_dir = ROOT / CLIPS_REL
    if pull_keyframes:
        run.log(f"keyframes: {run.store.pull(pull_keyframes, keyframes_dir)} files pulled from {pull_keyframes}")
    shots = pick_reduced_shots(load_shots(ROOT / shots_path, subset), n_shots)
    if smoke:
        from scripts.animate.fakes import fake_loader

        load = fake_loader()
        raw = json.loads((ROOT / shots_path).read_text())["shots"]
        keep = {s.shot_id for s in shots}
        kf.placeholder_keyframes([r for r in raw if r["id"] in keep], keyframes_dir, modes)
    else:
        run.log(f"GPU: {cs.require_a100()}")
        run_tests(run, ANIMATE_TESTS)
        load = real_loader(run, token)

    look = run.step("look", lambda: data_look(shots, keyframes_dir, modes, lineup),
                    ["data/outputs/animate_shotlist.json", "data/outputs/media/animate/keyframes_sheet.jpg"])
    run.log(f"data look: {look}")

    # 1. timing probe, one clip per model
    pshot = probe_shot(shots)
    for m in lineup:
        _probe_step(run, m, pshot, keyframes_dir, load, retry_probes, smoke)

    def pick():
        records = [json.loads((OUTPUTS / f"animate_probe_{m}.json").read_text()) for m in lineup]
        chosen = tp.pick_models(records, k=k, order=lineup)
        proj = tp.project_minutes(records, chosen["picked"], shots, n_modes=len(modes))
        tp.save_probe(records, chosen, proj)
        run.log(f"pick: {chosen['picked']}; projected bake-off {proj['total_minutes']} min; "
                f"{chosen['reasons']}")
        return {"picked": chosen["picked"], "projected_minutes": proj["total_minutes"]}

    chosen = run.step("pick", pick, ["data/outputs/animate_timing_probe.json"])
    picked = chosen["picked"]
    if len(picked) < 1:
        raise RuntimeError("no video model finished a probe clip; read animate_timing_probe.json")
    if stop_after == "pick":
        run.log(f"stopped after pick: {chosen}")
        run.push(message="stopped after pick")
        return {"picked": picked, "projected_minutes": chosen["projected_minutes"]}

    # 2. reduced bake-off: picked models x modes x shots
    missing = {m: v["missing"] for m, v in kf.check_keyframes(
        keyframes_dir, [s.shot_id for s in shots], modes).items() if v["missing"]}
    steps_left = [f"bakeoff_{m}_{mode}_p{i}" for m in picked for mode in modes
                  for i in range(len(_chunks(shots, PART_SIZE)))]
    if missing and any(run.done(s) is None for s in steps_left):
        raise RuntimeError(f"keyframes missing for the bake-off: {missing}. Put them in {keyframes_dir} "
                           "as <mode>/<shot_id>.png (keyframes.py) and rerun; finished steps are skipped.")
    cache = GeneratorCache(load)
    for m in picked:
        plan = json.loads((OUTPUTS / f"animate_probe_{m}.json").read_text())["memory_plan"]
        for mode in modes:
            for i, part in enumerate(_chunks(shots, PART_SIZE)):
                def make(m=m, mode=mode, part=part, plan=plan):
                    return run_bakeoff(m, part, keyframes_dir, clips_dir, styles=[mode],
                                       load_generator=lambda key, moves: cache.get(key, plan),
                                       log=run.log, codec="h264")
                run.step(f"bakeoff_{m}_{mode}_p{i}", make,
                         [f"{CLIPS_REL}/{m}/{mode}/{s.shot_id}.*" for s in part])
        cache.clear()
        if not smoke:
            release_weights(m, max(VIDEO_MODELS[x].needed_gb or 0 for x in picked), run)

    # 3. evaluate each picked model on exactly the reduced shots
    only = {(mode, s.shot_id) for mode in modes for s in shots}
    ident = {}

    def identity_fn(frames):
        if "fn" not in ident:
            ident["fn"] = identity_tools(smoke)
        return ident["fn"](frames)

    for m in picked:
        def evaluate(m=m):
            r = ev.evaluate_model(m, clips_dir, identity_fn=identity_fn, only=only,
                                  split="eval_shots/reduced_bakeoff")
            return {s: {k2: r["metrics"][s].get(k2) for k2 in ("n_clips", "camera_accuracy",
                                                              "identity_to_keyframe", "seconds_per_clip")}
                    for s in r["metrics"]}
        run.step(f"evaluate_{m}", evaluate, [f"data/outputs/animate_bakeoff_{m}.json"])

    def winners():
        from src.almighty import runlog

        results = {m: json.loads((OUTPUTS / f"animate_bakeoff_{m}.json").read_text()) for m in picked}
        w = ev.pick_winners(results, styles=modes)
        runlog.save_results("animate_bakeoff_winners", stage="animate", model="+".join(picked),
                            split="eval_shots/reduced_bakeoff", n={"models": len(picked), "shots": len(shots)},
                            metrics=w, code_files=ev.CODE_FILES,
                            config={"rule": "camera accuracy, then identity_to_keyframe, then speed"})
        return {s: v["winner"] for s, v in w.items()}

    won = run.step("winners", winners, ["data/outputs/animate_bakeoff_winners.json"])
    run.log(f"winners: {won}")

    # 4. tiers on each mode's winner, same shots, same frame counts, same fps and size
    for mode in modes:
        def tiers(mode=mode):
            spec = VIDEO_MODELS[won[mode]]
            size = _winner_size(won[mode], mode, clips_dir)
            fplan = lambda shot: plan_for(spec, shot.duration_s)  # noqa: E731
            counts = {}
            for tier, cls in (("ken_burns", KenBurnsGenerator), ("flow_interp", FlowInterpGenerator)):
                gen = cls(fps=spec.fps, num_frames=spec.num_frames, size=size)
                counts[tier] = run_bakeoff(tier, shots, keyframes_dir, clips_dir, styles=[mode],
                                           load_generator=lambda key, moves, g=gen: g, log=run.log,
                                           codec="h264", frame_plan=fplan)
            return counts
        run.step(f"tiers_{mode}", tiers, [f"{CLIPS_REL}/{t}/{mode}/*" for t in ("ken_burns", "flow_interp")])

    def table():
        w = json.loads((OUTPUTS / "animate_bakeoff_winners.json").read_text())["metrics"]
        t = ev.tiers_table(w, clips_dir, identity_fn=identity_fn)
        return {s: {tier: v["camera_accuracy"] for tier, v in rows.items()} for s, rows in t["table"].items()}

    tab = run.step("tiers_table", table, ["data/outputs/animate_tiers.json"])
    run.log(f"tiers (camera accuracy): {tab}")

    def mispred():
        t = json.loads((OUTPUTS / "animate_tiers.json").read_text())
        rows = [r for s in t["per_clip"].values() for r in s["deep_learning"]]
        items = ev.mispredictions(rows, k=5)
        ev.save_mispredictions(items, clips_dir)
        return [f"{i['model']}/{i['style']}/{i['shot_id']}" for i in items]

    run.step("mispredictions", mispred, ["data/outputs/animate_mispredictions.json",
                                         "data/outputs/media/animate/mispredictions/*"])
    z = zip_and_download(run, "animate_results", ["data/outputs/animate_*.json",
                                                  "data/outputs/media/animate/**/*", "runs/animate/*.txt"])
    run.log(f"=== {STAGE} stage finished")
    run.push(message="finished")
    return {"picked": picked, "winners": won, "tiers": tab, "zip": str(z)}


# --- CPU smoke run -------------------------------------------------------------------------------

def smoke(workdir: str | Path | None = None, n_shots: int = 2) -> dict:
    """The whole driver on CPU in a temp copy of the project, twice; the second run must restore
    every output from the store and skip every step."""
    tmp = Path(workdir or tempfile.mkdtemp(prefix="almighty_animate_smoke_"))
    for item in ["scripts", "src", "data/examples"]:
        shutil.copytree(ROOT / item, tmp / item, ignore=shutil.ignore_patterns("__pycache__"),
                        dirs_exist_ok=True)
    store = tmp / "store"
    code = ("from scripts.animate.colab_animate import run_animate\n"
            f"print(run_animate({str(store)!r}, smoke=True, n_shots={n_shots}))\n")
    env = {**os.environ, "PYTHONPATH": str(tmp), "HF_HUB_OFFLINE": "1"}
    timings, outs = [], []
    for attempt in (1, 2):
        if attempt == 2:  # a fresh machine: no local outputs, everything must come from the store
            for rel in ["runs", "data/outputs", "data/processed"]:
                shutil.rmtree(tmp / rel, ignore_errors=True)
        t0 = time.time()
        out = subprocess.run([sys.executable, "-c", code], cwd=tmp, env=env, capture_output=True, text=True)
        timings.append(round(time.time() - t0, 1))
        outs.append(out.stdout)
        if out.returncode != 0:
            raise RuntimeError(f"animate smoke run {attempt} failed:\n{out.stdout[-4000:]}\n{out.stderr[-4000:]}")
    log = (store / STAGE / "run_log.txt").read_text()
    return {"workdir": str(tmp), "seconds": timings, "log": log,
            "second_run": log.split(f"=== {STAGE} stage (smoke=True)")[-1],
            "done_markers": sorted(p.name for p in (store / STAGE).glob("*.done")),
            "outputs": tmp / "data" / "outputs", "store": store, "stdout": outs}


if __name__ == "__main__":
    r = smoke()
    print(r["seconds"], r["done_markers"])
