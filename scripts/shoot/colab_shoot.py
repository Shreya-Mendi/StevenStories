"""
One GPU session (Colab: 22 GB or more; Kaggle: two T4s) that shoots a story: stills -> speed test -> clips -> sound effects -> music.

Every step is resumable (scripts.colab_run.StageRun: a .done marker and its outputs go to the private
Hugging Face store the moment the step ends, so a lost runtime redoes at most one step). Outputs land
in the app's layout, stories/<slug>/{stills/anime, clips, effects, music}/, and the session ends with
a zip. The edit stage then cuts the film on the Mac (scripts/film/edit.py), where the voices live.

Budget: Colab charges compute units per hour of runtime. The rate is read off Colab's Resources panel
when the runtime connects and passed in as units_per_hour; before each step the driver projects what
the step costs and stops instead of starting one that would cross cap_units (Shreya: cap at 40). The
video speed test exists for this: it times one real clip, then projects the other eleven. A second
session passes what the first one spent as spent_before, so the cap covers the whole shoot. Kaggle counts
GPU hours instead of units: rate 1 per hour, unit="GPU hours" (scripts/shoot/kaggle_shoot.py).

Memory: the speed test tries the video model's memory plans in order (model offload, then the slower
sequential offload) and the clips step reuses the one that worked. Cards under 22 GB use the two_gpus plan
instead (scripts/animate/two_small_gpus.py). stop_after="speed_test" ends the
session after that one clip, with the stills and the clip in the store, so they can be looked at first.

Round-one, 2026-12-19: one model per step, no bake-off.
- stills: Animagine XL 4.0 + xinsir ControlNet Union ProMax (scripts/stills), 4 seeds per shot,
  picked by the anime framing grader then CLIP prompt match.
- video: HunyuanVideo-1.5 I2V 480p step-distilled (scripts/animate), the camera move in the prompt.
- sound effects: HunyuanVideo-Foley xxl; music: ACE-Step v1 3.5B (scripts/shoot/sound_models).

  from scripts.shoot.colab_shoot import shoot
  shoot(STORE, units_per_hour=<rate shown by Colab>, cap_units=40)
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from scripts.colab_run import ROOT, StageRun, zip_and_download
from scripts.shoot import call_sheet, sound_models

VIDEO_MODEL = "hunyuan15-i2v-480p-distilled"
STYLE = "anime"
WORK = Path("/content/shoot") if Path("/content").exists() else ROOT / "dist" / "shoot"
SMALL_CARD_GB = 22.0        # below this the video model is split over two cards
# Minutes each later step is expected to take when nothing has been measured yet (inferred, for an
# A100; an L4 or T4 is slower. The speed test replaces the clips figure with a measured one).
GUESS_MIN = {"stills": 25.0, "effects": 25.0, "music": 15.0, "pack": 3.0}


def runtime_minutes(uptime_file: str = "/proc/uptime") -> float:
    """Minutes this machine has been up. A Colab VM starts when the runtime connects, so this counts the
    connecting and install time the budget must include. 0 where there is no /proc (the Mac)."""
    try:
        return float(Path(uptime_file).read_text().split()[0]) / 60
    except (OSError, ValueError, IndexError):
        return 0.0


class BudgetStop(RuntimeError):
    """Raised instead of starting a step that would take the session past its compute-unit cap."""


class Budget:
    """Compute units spent so far, from minutes since the runtime connected times the hourly rate."""

    def __init__(self, cap_units: float, units_per_hour: float, start: float | None = None,
                 already_min: float = 0.0, clock=time.time, spent_before: float = 0.0,
                 unit: str = "compute units"):
        if units_per_hour <= 0:
            raise ValueError("units_per_hour must be the positive rate Colab shows in Resources")
        self.cap, self.rate, self.clock = float(cap_units), float(units_per_hour), clock
        self.start = clock() if start is None else start
        self.already_min, self.spent_before, self.unit = float(already_min), float(spent_before), unit

    def spent(self) -> float:
        return self.spent_before + (self.already_min + (self.clock() - self.start) / 60) / 60 * self.rate

    def check(self, label: str, minutes: float, log=print) -> None:
        projected = self.spent() + minutes / 60 * self.rate
        log(f"budget: {self.spent():.1f} {self.unit} spent; {label} ~{minutes:.0f} min -> ~{projected:.1f} of {self.cap:.0f}")
        if projected > self.cap:
            raise BudgetStop(f"{label} would take the session to ~{projected:.1f} {self.unit}, over the cap of "
                             f"{self.cap:.0f}; stopping before it starts")


def story_paths(slug: str) -> dict:
    d = ROOT / "stories" / slug
    return {"dir": d, "story": d / "story.json", "references": d / "references.json", "stills": d / "stills",
            "clips": d / "clips", "effects": d / "effects", "music": d / "music"}


def _default_render_stills(store, slug: str) -> dict:
    """The stills stage's one-model render (scripts/stills/story_stills.py: 4 seeds per shot, picked by
    the anime framing grader, then CLIPScore). It is its own resumable stage in the store under
    <slug>/stills. Returns {"picks": {shot_id: png path}, "summary": ...}."""
    from scripts.stills import story_stills
    summary = story_stills.run_story_stills(store, slug=slug)
    picked = story_stills.film_dir(slug) / "picked"
    return {"picks": {p.stem: str(p) for p in sorted(picked.glob("*.png"))}, "summary": summary}


def chosen_stills(store, slug: str) -> dict:
    """The pictures Shreya picked (stories/<slug>/chosen/<shot>.png, in the code zip): nothing is drawn again. chosen.json says
    where each came from, with its sha256."""
    import hashlib
    d = story_paths(slug)["dir"] / "chosen"
    listed = json.loads((d / "chosen.json").read_text())["shots"]
    shots = [s["id"] for s in json.loads(story_paths(slug)["story"].read_text())["shots"]]
    if sorted(listed) != sorted(shots):
        raise ValueError(f"chosen.json has {sorted(listed)}, the story has {sorted(shots)}")
    for sid, rec in listed.items():
        if hashlib.sha256((d / f"{sid}.png").read_bytes()).hexdigest() != rec["sha256"]:
            raise ValueError(f"{sid}.png is not the picture chosen.json names")
    picks = {sid: str(d / f"{sid}.png") for sid in shots}
    picks |= {extra: picks[sid] for sid, rec in listed.items() for extra in rec.get("again", ())}
    return {"picks": picks, "summary": {"chosen": len(shots)}}


def chosen_lines(slug: str) -> dict:
    """{shot id: {"motion", "light"}} from chosen.json: one line per picture on what moves in it."""
    return json.loads((story_paths(slug)["dir"] / "chosen" / "chosen.json").read_text())["shots"]


class OnceLoader:
    """The video model loads once per session even though two steps (speed test, clips) use it."""

    def __init__(self, load, plan: str | None = None, prompts=()):
        self.load, self.plan, self.prompts, self.gen = load, plan, list(prompts), None

    def __call__(self, model_key, moves):
        if self.gen is None:
            extra = {"prompts": self.prompts} if self.plan == "two_gpus" else {}
            self.gen = self.load(model_key, moves, memory_plan=self.plan, **extra)
        return self.gen

    def release(self) -> None:
        if hasattr(self.gen, "unload"):
            self.gen.unload()
        self.gen = None


def memory_plans(spec, gpu_gb: float | None) -> tuple[str, ...]:
    """The model's own plans, or the two-card split on a card too small for them. Offloading to CPU memory is
    not a fallback there: the 34.6 GB of weights are more than Kaggle's 31 GB of RAM."""
    return ("two_gpus",) if gpu_gb is not None and gpu_gb < SMALL_CARD_GB else tuple(spec.memory_plans)


def _clip_records(out_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((out_dir / VIDEO_MODEL / STYLE).glob("*.json"))
            if not p.name.endswith(".partial.json")]


def shoot(store, slug: str = "round-one", *, units_per_hour: float, cap_units: float = 40.0,
          already_min: float | None = None, spent_before: float = 0.0, stop_after: str | None = None,
          render_stills=_default_render_stills, load_generator=None, effects=sound_models, music=sound_models,
          music_seeds=(1, 2, 3), download: bool = True, unit: str = "compute units",
          take: str | None = None, drawn: dict | None = None) -> dict:
    """Shoot one story. Each step is skipped if an earlier session finished it.

    already_min: runtime minutes used before this call (connecting, installs, setup cells), so the
    budget counts them too; by default the VM's uptime. spent_before: units earlier sessions used.
    stop_after="speed_test": stop once the first clip is in the store. load_generator, effects and music
    are injectable so the CPU smoke test can run the whole flow with fakes. take: a name for a new shoot of the same story
    (new stills, so new clips); it keeps its own markers and files in the store. drawn: what each chosen picture shows and
    how it moves (chosen_lines), for the video and effects prompts.

    Every clip is saved to the store as it is made. Music comes before the clips, because it needs none of them and a
    problem shows early; a sound step that fails does not stop the clips, and is raised at the end.
    """
    from scripts.animate import bakeoff
    from scripts.animate.models import VIDEO_MODELS
    from scripts.animate.timing_probe import gpu_peak, is_oom, reset_gpu_peak
    from scripts import colab_session as cs

    if stop_after not in (None, "speed_test"):
        raise ValueError(f"stop_after can only be 'speed_test', not {stop_after!r}")

    paths = story_paths(slug)
    story = json.loads(paths["story"].read_text())
    run = StageRun(store, f"shoot/{slug}" + (f"-{take}" if take else ""))
    budget = Budget(cap_units, units_per_hour, already_min=runtime_minutes() if already_min is None else already_min,
                    spent_before=spent_before, unit=unit)
    run.log(f"=== shoot {slug}: {len(story['shots'])} shots, cap {cap_units} {unit} at {units_per_hour}/h; "
            f"{run.restore()} files restored from {run.store.describe()}")
    filmed = call_sheet.as_drawn(story, drawn) if drawn else story
    shots = call_sheet.video_shots(filmed, STYLE)
    raw_clips = WORK / "clips"
    rel = lambda p: Path(p).relative_to(ROOT).as_posix()                       # noqa: E731

    # 1. stills: one picked keyframe per shot, in the layout the animate stage reads
    def stills():
        budget.check("stills", GUESS_MIN["stills"], run.log)
        made = render_stills(run.store, slug)
        dest = paths["stills"] / STYLE
        dest.mkdir(parents=True, exist_ok=True)
        for sid, src in made["picks"].items():
            shutil.copyfile(src, dest / f"{sid}.png")
        cs.free_gpu()
        return {"picked": len(made["picks"]), **{k: v for k, v in made.items() if k != "picks"}}
    run.step("stills", stills, [f"stories/{slug}/stills/**/*"])

    gen_loader = OnceLoader(load_generator or bakeoff.default_generator_loader,
                            prompts=[bakeoff.video_prompt(s, STYLE) for s in shots])
    stills_dir = paths["stills"]

    def keep_clips():
        paths["clips"].mkdir(parents=True, exist_ok=True)
        for rec in _clip_records(raw_clips):
            shutil.copyfile(raw_clips / VIDEO_MODEL / STYLE / rec["clip"], paths["clips"] / rec["clip"])
            (paths["clips"] / f"{rec['shot_id']}.json").write_text(json.dumps(rec, indent=2))

    sound_errors = []

    def sound_step(name, fn, outputs):
        """Markers and saving as for any step, but a failure waits until the clips are done."""
        try:
            run.step(name, fn, outputs)
        except BudgetStop:
            raise
        except Exception as e:                      # noqa: BLE001 (run.step already logged it and saved the traceback)
            sound_errors.append((name, e))

    # 2. music, before the video model loads: one cue per seed, Shreya picks by ear
    def make_music():
        budget.check("music", GUESS_MIN["music"], run.log)
        env = music.setup_music(WORK / "sound", log=run.log)
        out = music.run_music(env, call_sheet.music_brief(story), paths["music"], seeds=music_seeds, log=run.log)
        return {"cues": [c["file"] for c in out["cues"]], "load_s": out["load_s"]}
    if stop_after is None and music is not None:                # pickup shots join a film that has its music
        sound_step("music", make_music, [f"stories/{slug}/music/*"])

    # 3. speed test: one real clip, timed, then the other clips projected from it. When a memory plan
    # runs out of GPU memory, the next one is tried on a fresh load of the model.
    def speed_test():
        budget.check("video speed test", 35.0 if (cs.gpu_gb() or 99) < SMALL_CARD_GB else 20.0, run.log)     # two T4s took 33.6
        t0 = time.time()
        too_big = []
        for plan in memory_plans(VIDEO_MODELS[VIDEO_MODEL], cs.gpu_gb()):
            gen_loader.plan, fits = plan, True
            reset_gpu_peak()
            try:
                bakeoff.run_bakeoff(VIDEO_MODEL, shots[:1], stills_dir, raw_clips, styles=(STYLE,),
                                    load_generator=gen_loader, log=run.log, codec="h264")
            except Exception as e:                      # noqa: BLE001 (only out-of-memory moves on)
                if not is_oom(e):
                    raise
                fits = False
                run.log(f"video: memory plan {plan!r} ran out of GPU memory")
            if fits:
                break
            too_big.append(plan)                        # outside the except, so its traceback is gone
            gen_loader.release()
            cs.free_gpu()
        else:
            raise RuntimeError(f"the video model does not fit this GPU with any memory plan: {too_big}")
        keep_clips()
        rec = _clip_records(raw_clips)[0]
        per_video_s = rec["seconds"] / max(rec["clip_seconds"], 1e-6)
        rest_s = sum(max(float(s.duration_s or 0), 3.0) for s in shots[1:])
        projected_min = per_video_s * rest_s / 60 * 1.1        # +10% for loading between clips
        return {"first_clip_s": rec["seconds"], "clip_seconds": rec["clip_seconds"],
                "seconds_per_video_second": round(per_video_s, 2), "with_load_s": round(time.time() - t0, 1),
                "projected_min_for_rest": round(projected_min, 1), "shot": rec["shot_id"],
                "memory_plan": plan, "ran_out_of_memory": too_big, "gpu_gb": cs.gpu_gb(), **gpu_peak()}
    speed = run.step("speed_test", speed_test, [f"stories/{slug}/clips/{shots[0].shot_id}.*"])
    gen_loader.plan = speed.get("memory_plan")

    if stop_after == "speed_test":
        gen_loader.release()
        cs.free_gpu()
        summary = {"slug": slug, "stopped_after": "speed_test", "spent_units_estimate": round(budget.spent(), 1),
                   "cap_units": cap_units, "speed_test": speed}
        run.log(f"stopping after the first clip, as asked: {json.dumps(summary)}")
        run.push(message="stopped after the first clip")
        return summary

    # 4. the other clips, each its own step (the loader is called once for all of them)
    raw = raw_clips / VIDEO_MODEL / STYLE

    def reuse_kept_clips():                              # on a new runtime, reuse the clips the store gave back
        raw.mkdir(parents=True, exist_ok=True)
        for kept in paths["clips"].glob("*.*"):
            if not (raw / kept.name).exists():
                shutil.copyfile(kept, raw / kept.name)

    def one_clip(shot):
        minutes = speed["seconds_per_video_second"] * max(float(shot.duration_s or 0), 3.0) / 60 * 1.1
        budget.check(f"clip {shot.shot_id}", minutes, run.log)
        counts = bakeoff.run_bakeoff(VIDEO_MODEL, [shot], stills_dir, raw_clips, styles=(STYLE,),
                                     load_generator=gen_loader, log=run.log, codec="h264")
        keep_clips()
        return counts

    def clips():
        counts = bakeoff.run_bakeoff(VIDEO_MODEL, shots, stills_dir, raw_clips, styles=(STYLE,),
                                     load_generator=gen_loader, log=run.log, codec="h264")
        keep_clips()
        gen_loader.release()
        cs.free_gpu()
        try:
            freed = cs.clear_model_cache([VIDEO_MODELS[VIDEO_MODEL].repo_id])
        except Exception as e:                                   # disk cleanup must never fail the step
            freed = f"not freed: {e}"
        return {**counts, "made": len(_clip_records(raw_clips)), "cache_freed_gb": freed}

    reuse_kept_clips()
    if run.done("clips") is None:
        for shot in shots[1:]:
            run.step(f"clip_{shot.shot_id}", lambda shot=shot: one_clip(shot), [f"stories/{slug}/clips/{shot.shot_id}.*"])
    run.step("clips", clips, [f"stories/{slug}/clips/*"])

    clip_files = {p.stem: p for p in sorted(paths["clips"].glob("*.mp4"))}

    # 5. sound effects, watched from each clip
    def make_effects():
        budget.check("sound effects", GUESS_MIN["effects"], run.log)
        env = effects.setup_effects(WORK / "sound", log=run.log)
        rows = call_sheet.effects_rows(filmed, clip_files)
        made = effects.run_effects(env, rows, paths["effects"], call_sheet.EFFECTS_NEGATIVE, log=run.log)
        (paths["effects"] / "effects_prompts.json").write_text(json.dumps(rows, indent=2))
        return {"made": len(made), "missing": sorted(set(clip_files) - set(made))}
    if effects is not None:                                    # the snip and the ringing phone are made in the edit
        sound_step("effects", make_effects, [f"stories/{slug}/effects/*.wav", f"stories/{slug}/effects/*.json",
                                             f"stories/{slug}/effects/*.csv"])
    if sound_errors:
        names = ", ".join(n for n, _ in sound_errors)
        raise RuntimeError(f"the clips are saved, but these sound steps failed: {names}") from sound_errors[0][1]

    # 6. everything in one zip (the store already has it all)
    z = zip_and_download(run, f"shoot_{slug}", [f"stories/{slug}/{d}/**/*" for d in
                                                ("stills", "clips", "effects", "music")]) if download else None
    summary = {"slug": slug, "spent_units_estimate": round(budget.spent(), 1), "cap_units": cap_units,
               "speed_test": speed, "zip": str(z) if z else None}
    run.log(f"shoot done: {json.dumps(summary)}")
    return summary
