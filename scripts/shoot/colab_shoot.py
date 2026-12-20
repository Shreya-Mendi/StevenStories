"""
One Colab GPU session (A100 or G4, 40 GB or more) that shoots a story: stills -> speed test -> clips -> sound effects -> music.

Every step is resumable (scripts.colab_run.StageRun: a .done marker and its outputs go to the private
Hugging Face store the moment the step ends, so a lost runtime redoes at most one step). Outputs land
in the app's layout, stories/<slug>/{stills/anime, clips, effects, music}/, and the session ends with
a zip. The edit stage then cuts the film on the Mac (scripts/film/edit.py), where the voices live.

Budget: Colab charges compute units per hour of runtime. The rate is read off Colab's Resources panel
when the runtime connects and passed in as units_per_hour; before each step the driver projects what
the step costs and stops instead of starting one that would cross cap_units (Shreya: cap at 40). The
video speed test exists for this: it times one real clip, then projects the other eleven.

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
# Minutes each later step is expected to take when nothing has been measured yet (inferred; the
# speed test replaces the clips figure with a measured one).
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
                 already_min: float = 0.0, clock=time.time):
        if units_per_hour <= 0:
            raise ValueError("units_per_hour must be the positive rate Colab shows in Resources")
        self.cap, self.rate, self.clock = float(cap_units), float(units_per_hour), clock
        self.start = clock() if start is None else start
        self.already_min = float(already_min)

    def spent(self) -> float:
        return (self.already_min + (self.clock() - self.start) / 60) / 60 * self.rate

    def check(self, label: str, minutes: float, log=print) -> None:
        projected = self.spent() + minutes / 60 * self.rate
        log(f"budget: {self.spent():.1f} units spent; {label} ~{minutes:.0f} min -> ~{projected:.1f} of {self.cap:.0f}")
        if projected > self.cap:
            raise BudgetStop(f"{label} would take the session to ~{projected:.1f} compute units, over the cap of "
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


class OnceLoader:
    """The video model loads once per session even though two steps (speed test, clips) use it."""

    def __init__(self, load):
        self.load, self.gen = load, None

    def __call__(self, model_key, moves):
        if self.gen is None:
            self.gen = self.load(model_key, moves)
        return self.gen

    def release(self) -> None:
        self.gen = None


def _clip_records(out_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((out_dir / VIDEO_MODEL / STYLE).glob("*.json"))
            if not p.name.endswith(".partial.json")]


def shoot(store, slug: str = "round-one", *, units_per_hour: float, cap_units: float = 40.0,
          already_min: float | None = None,
          render_stills=_default_render_stills, load_generator=None, effects=sound_models, music=sound_models,
          music_seeds=(1, 2, 3), download: bool = True) -> dict:
    """Shoot one story. Each step is skipped if an earlier session finished it.

    already_min: runtime minutes used before this call (connecting, installs, setup cells), so the
    budget counts them too; by default the VM's uptime. load_generator, effects and music are injectable so the CPU smoke test can
    run the whole flow with fakes.
    """
    from scripts.animate import bakeoff
    from scripts import colab_session as cs

    paths = story_paths(slug)
    story = json.loads(paths["story"].read_text())
    run = StageRun(store, f"shoot/{slug}")
    budget = Budget(cap_units, units_per_hour, already_min=runtime_minutes() if already_min is None else already_min)
    run.log(f"=== shoot {slug}: {len(story['shots'])} shots, cap {cap_units} units at {units_per_hour}/h; "
            f"{run.restore()} files restored from {run.store.describe()}")
    shots = call_sheet.video_shots(story, STYLE)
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

    gen_loader = OnceLoader(load_generator or bakeoff.default_generator_loader)
    stills_dir = paths["stills"]

    # 2. speed test: one real clip, timed, then the other clips projected from it
    def speed_test():
        budget.check("video speed test", 20.0, run.log)
        t0 = time.time()
        bakeoff.run_bakeoff(VIDEO_MODEL, shots[:1], stills_dir, raw_clips, styles=(STYLE,),
                            load_generator=gen_loader, log=run.log, codec="h264")
        rec = _clip_records(raw_clips)[0]
        per_video_s = rec["seconds"] / max(rec["clip_seconds"], 1e-6)
        rest_s = sum(max(float(s.duration_s or 0), 3.0) for s in shots[1:])
        projected_min = per_video_s * rest_s / 60 * 1.1        # +10% for loading between clips
        return {"first_clip_s": rec["seconds"], "clip_seconds": rec["clip_seconds"],
                "seconds_per_video_second": round(per_video_s, 2), "with_load_s": round(time.time() - t0, 1),
                "projected_min_for_rest": round(projected_min, 1), "shot": rec["shot_id"]}
    speed = run.step("speed_test", speed_test)

    # 3. the other clips (the loader is called once; the first clip is skipped because it exists)
    def clips():
        budget.check("clips", float(speed["projected_min_for_rest"]) + 3.0, run.log)
        counts = bakeoff.run_bakeoff(VIDEO_MODEL, shots, stills_dir, raw_clips, styles=(STYLE,),
                                     load_generator=gen_loader, log=run.log, codec="h264")
        paths["clips"].mkdir(parents=True, exist_ok=True)
        for rec in _clip_records(raw_clips):
            shutil.copyfile(raw_clips / VIDEO_MODEL / STYLE / rec["clip"], paths["clips"] / rec["clip"])
            (paths["clips"] / f"{rec['shot_id']}.json").write_text(json.dumps(rec, indent=2))
        gen_loader.release()
        cs.free_gpu()
        try:
            from scripts.animate.models import VIDEO_MODELS
            freed = cs.clear_model_cache([VIDEO_MODELS[VIDEO_MODEL].repo_id])
        except Exception as e:                                   # disk cleanup must never fail the step
            freed = f"not freed: {e}"
        return {**counts, "made": len(_clip_records(raw_clips)), "cache_freed_gb": freed}
    run.step("clips", clips, [f"stories/{slug}/clips/*"])

    clip_files = {p.stem: p for p in sorted(paths["clips"].glob("*.mp4"))}

    # 4. sound effects, watched from each clip
    def make_effects():
        budget.check("sound effects", GUESS_MIN["effects"], run.log)
        env = effects.setup_effects(WORK / "sound", log=run.log)
        rows = call_sheet.effects_rows(story, clip_files)
        made = effects.run_effects(env, rows, paths["effects"], call_sheet.EFFECTS_NEGATIVE, log=run.log)
        (paths["effects"] / "effects_prompts.json").write_text(json.dumps(rows, indent=2))
        return {"made": len(made), "missing": sorted(set(clip_files) - set(made))}
    run.step("effects", make_effects, [f"stories/{slug}/effects/*.wav", f"stories/{slug}/effects/*.json",
                                       f"stories/{slug}/effects/*.csv"])

    # 5. music: one cue per seed, Shreya picks by ear
    def make_music():
        budget.check("music", GUESS_MIN["music"], run.log)
        env = music.setup_music(WORK / "sound", log=run.log)
        out = music.run_music(env, call_sheet.music_brief(story), paths["music"], seeds=music_seeds, log=run.log)
        return {"cues": [c["file"] for c in out["cues"]], "load_s": out["load_s"]}
    run.step("music", make_music, [f"stories/{slug}/music/*"])

    # 6. everything in one zip (the store already has it all)
    z = zip_and_download(run, f"shoot_{slug}", [f"stories/{slug}/{d}/**/*" for d in
                                                ("stills", "clips", "effects", "music")]) if download else None
    summary = {"slug": slug, "spent_units_estimate": round(budget.spent(), 1), "cap_units": cap_units,
               "speed_test": speed, "zip": str(z) if z else None}
    run.log(f"shoot done: {json.dumps(summary)}")
    return summary
