"""The shoot driver, run on the CPU with fakes: fake stills, the animate stage's fake video model,
fake sound models. Checks the call sheet, the budget stop, the file layout the edit stage reads,
and that a second session skips every finished step."""

import csv
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scripts import colab_run, colab_session
from scripts.animate.fakes import FakeVideoGenerator

def fake_loader(loads=None, oom_plans=()):
    """What the shoot calls to load the video model, recording each memory plan it was loaded with."""
    def load(key, moves, memory_plan=None):
        if loads is not None:
            loads.append(memory_plan)
        return FakeVideoGenerator(key, memory_plan, scale=0.25, oom_plans=oom_plans)
    return load
from scripts.shoot import call_sheet, colab_shoot, sound_models

REPO = Path(__file__).resolve().parents[1]
STORY = REPO / "stories" / "round-one" / "story.json"
SHOTS = ("S01_01", "S01_08", "S01_11")


@pytest.fixture
def story():
    return json.loads(STORY.read_text())


# --- the call sheet ------------------------------------------------------------------------------

def test_video_prompts_describe_characters_instead_of_naming_them(story):
    prompts = call_sheet.video_prompts(story)
    assert set(prompts) == {s["id"] for s in story["shots"]}
    for sid, text in prompts.items():
        for c in story["characters"].values():
            assert c["name"] not in text, (sid, c["name"])
    assert "the old man in the gray cardigan" in prompts["S01_01"]
    assert "dollies in" in prompts["S01_01"]              # the camera move, from the animate stage
    assert prompts["S01_01"].endswith("Anime style, hand-drawn 2D cel animation.")


def test_effects_prompts_leave_out_voices_and_music(story):
    for s in story["shots"]:
        p = call_sheet.effects_prompt(s, story)
        assert "no speech, no music" in p
        assert "Tetsuo" not in p and "Ami" not in p.replace("Amid", "")
    assert "rain on the window" in call_sheet.effects_prompt(story["shots"][0], story)
    assert "speech" in call_sheet.EFFECTS_NEGATIVE and "music" in call_sheet.EFFECTS_NEGATIVE


def test_music_runs_the_length_of_the_film(story):
    brief = call_sheet.music_brief(story)
    assert brief["lyrics"] == "[instrumental]"
    assert brief["audio_duration"] == pytest.approx(4.5 + sum(s["duration_s"] for s in story["shots"]) + 5.0)


def test_effects_csv_has_the_columns_infer_py_reads(tmp_path, story):
    rows = call_sheet.effects_rows(story, {"S01_01": "/x/S01_01.mp4", "S01_02": "/x/S01_02.mp4"})
    path = sound_models.write_effects_csv(rows, tmp_path / "effects.csv")
    with open(path) as f:
        got = list(csv.DictReader(f))
    assert list(got[0]) == ["index", "video", "prompt"]   # infer.py reads row['video'] and row['prompt']
    assert [r["index"] for r in got] == ["0", "1"]


# --- the budget ----------------------------------------------------------------------------------

def test_budget_stops_before_a_step_that_would_cross_the_cap():
    now = [0.0]
    b = colab_shoot.Budget(cap_units=40, units_per_hour=10, start=0.0, already_min=0.0, clock=lambda: now[0])
    b.check("short step", 60, log=lambda m: None)          # 0 + 10 units, fine
    now[0] = 3 * 3600                                       # 3 h in: 30 units spent
    assert b.spent() == pytest.approx(30)
    with pytest.raises(colab_shoot.BudgetStop):
        b.check("long step", 90, log=lambda m: None)        # 30 + 15 > 40
    with pytest.raises(ValueError):
        colab_shoot.Budget(40, 0)


def test_the_cap_covers_earlier_sessions_too():
    b = colab_shoot.Budget(cap_units=40, units_per_hour=10, start=0.0, clock=lambda: 3600.0, spent_before=25.0)
    assert b.spent() == pytest.approx(35)
    with pytest.raises(colab_shoot.BudgetStop):
        b.check("another hour", 60, log=lambda m: None)


# --- the whole shoot, with fakes -----------------------------------------------------------------

def _fake_stills(calls):
    def render(store, slug):
        story_path = colab_shoot.story_paths(slug)["story"]
        out_dir = colab_shoot.WORK / "fake_stills"
        calls.append(slug)
        out_dir.mkdir(parents=True, exist_ok=True)
        picks = {}
        for i, s in enumerate(json.loads(Path(story_path).read_text())["shots"]):
            img = np.full((288, 512, 3), 40 + 60 * i, np.uint8)
            img[100:190, 200:310] = 220
            p = out_dir / f"{s['id']}.png"
            Image.fromarray(img).save(p)
            picks[s["id"]] = str(p)
        return {"picks": picks, "seeds_per_shot": 1}
    return render


def _fake_sound(calls):
    def setup_effects(root, log=print):
        calls.append("setup_effects")
        return {"python": "py", "code": "code", "weights": "w"}

    def run_effects(env, rows, out_dir, negative, log=print):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        made = {}
        for r in rows:
            assert Path(r["video"]).exists()
            p = Path(out_dir) / f"{r['shot_id']}.wav"
            p.write_bytes(b"RIFF")
            made[r["shot_id"]] = str(p)
        return made

    def setup_music(root, log=print):
        calls.append("setup_music")
        return {"python": "py", "weights": "w"}

    def run_music(env, brief, out_dir, seeds=(1,), log=print):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        cues = []
        for s in seeds:
            (Path(out_dir) / f"score_seed{s}.wav").write_bytes(b"RIFF")
            cues.append({"seed": s, "file": f"score_seed{s}.wav"})
        return {"load_s": 0.0, "cues": cues}

    return SimpleNamespace(setup_effects=setup_effects, run_effects=run_effects, setup_music=setup_music,
                           run_music=run_music)


@pytest.fixture
def studio(tmp_path, monkeypatch, story):
    root = tmp_path / "repo"
    d = root / "stories" / "round-one"
    d.mkdir(parents=True)
    story["shots"] = [s for s in story["shots"] if s["id"] in SHOTS]
    (d / "story.json").write_text(json.dumps(story))
    (d / "references.json").write_text("{}")
    for mod in (colab_run, colab_shoot):
        monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(colab_shoot, "WORK", tmp_path / "work")
    monkeypatch.setattr(colab_session, "clear_model_cache", lambda repos: 0.0)
    monkeypatch.setattr(colab_session, "gpu_gb", lambda: None)       # these runs are fake, also on a GPU machine
    return root, colab_run.LocalStore(tmp_path / "store")


def test_shoot_makes_clips_effects_and_music_in_the_app_layout(studio):
    root, store = studio
    still_calls, sound_calls = [], []
    sound = _fake_sound(sound_calls)
    kw = dict(units_per_hour=5.0, cap_units=40, render_stills=_fake_stills(still_calls),
              load_generator=fake_loader(), effects=sound, music=sound, music_seeds=(1, 2), download=False)
    out = colab_shoot.shoot(store, **kw)

    d = root / "stories" / "round-one"
    assert sorted(p.stem for p in (d / "stills" / "anime").glob("*.png")) == list(SHOTS)
    assert sorted(p.stem for p in (d / "clips").glob("*.mp4")) == list(SHOTS)
    rec = json.loads((d / "clips" / "S01_01.json").read_text())
    assert rec["model"] == colab_shoot.VIDEO_MODEL and rec["clip_seconds"] >= 3.0
    assert sorted(p.stem for p in (d / "effects").glob("*.wav")) == list(SHOTS)
    assert sorted(p.name for p in (d / "music").glob("*.wav")) == ["score_seed1.wav", "score_seed2.wav"]
    assert out["speed_test"]["shot"] == "S01_01" and out["speed_test"]["projected_min_for_rest"] >= 0
    for step in ("stills", "speed_test", "clips", "effects", "music"):
        assert (store.root / "shoot/round-one" / f"{step}.done").exists()

    # a new session on a fresh runtime: everything comes back from the store, nothing is redone
    shutil.rmtree(d / "clips")
    out2 = colab_shoot.shoot(store, **kw)
    assert len(still_calls) == 1 and sound_calls.count("setup_effects") == 1
    assert sorted(p.stem for p in (d / "clips").glob("*.mp4")) == list(SHOTS)
    assert out2["speed_test"] == out["speed_test"]


def test_shoot_stops_at_the_cap_before_spending_more(studio):
    root, store = studio
    with pytest.raises(colab_shoot.BudgetStop):
        colab_shoot.shoot(store, units_per_hour=100.0, cap_units=40, already_min=20.0,
                          render_stills=_fake_stills([]), load_generator=fake_loader(), download=False)
    assert not (store.root / "shoot/round-one" / "stills.done").exists()


def test_pausing_after_the_first_clip_then_going_on_without_redoing_it(studio, tmp_path, monkeypatch):
    root, store = studio
    still_calls, sound_calls, loads = [], [], []
    sound = _fake_sound(sound_calls)
    kw = dict(units_per_hour=2.73, cap_units=40, render_stills=_fake_stills(still_calls),
              load_generator=fake_loader(loads), effects=sound, music=sound, music_seeds=(1,), download=False)
    out = colab_shoot.shoot(store, stop_after="speed_test", **kw)
    clips = root / "stories" / "round-one" / "clips"
    assert out["stopped_after"] == "speed_test" and out["speed_test"]["memory_plan"] == "model"
    assert [p.stem for p in clips.glob("*.mp4")] == ["S01_01"] and not sound_calls
    saved = store.root / "shoot/round-one/artifacts/stories/round-one"
    assert (saved / "clips/S01_01.mp4").exists() and len(list((saved / "stills/anime").glob("*.png"))) == len(SHOTS)
    first = (clips / "S01_01.json").read_text()

    # a new runtime: nothing local but the code; the first clip comes back from the store as it was
    shutil.rmtree(clips)
    shutil.rmtree(root / "stories" / "round-one" / "stills")
    monkeypatch.setattr(colab_shoot, "WORK", tmp_path / "work2")
    colab_shoot.shoot(store, spent_before=out["spent_units_estimate"], **kw)
    assert sorted(p.stem for p in clips.glob("*.mp4")) == list(SHOTS)
    assert (clips / "S01_01.json").read_text() == first and len(still_calls) == 1
    with pytest.raises(ValueError):
        colab_shoot.shoot(store, stop_after="stills", **kw)


def _breaks_after(n_clips, loads=None):
    """A fake video model whose session dies once it has made n_clips."""
    load = fake_loader(loads)

    def broken(model_key, moves, memory_plan=None, **kw):
        gen, made = load(model_key, moves, memory_plan=memory_plan, **kw), []
        real = gen.generate

        def generate(*a, **k):
            if len(made) == n_clips:
                raise RuntimeError("the session died")
            made.append(1)
            return real(*a, **k)
        gen.generate = generate
        return gen
    return broken


def test_a_crash_keeps_every_clip_already_made(studio, tmp_path, monkeypatch):
    root, store = studio
    sound = _fake_sound([])
    kw = dict(units_per_hour=1.0, render_stills=_fake_stills([]), effects=sound, music=sound, music_seeds=(1,),
              download=False, take="final")
    with pytest.raises(RuntimeError, match="session died"):
        colab_shoot.shoot(store, load_generator=_breaks_after(len(SHOTS) - 1), **kw)
    saved = store.root / "shoot/round-one-final/artifacts/stories/round-one/clips"
    assert sorted(p.stem for p in saved.glob("*.mp4")) == list(SHOTS)[:-1]            # all but the one it died on
    assert not (store.root / "shoot/round-one").exists()                              # a new take has its own markers

    before = {p.name: p.read_text() for p in saved.glob("*.json")}
    shutil.rmtree(root / "stories/round-one/clips")
    monkeypatch.setattr(colab_shoot, "WORK", tmp_path / "work2")
    colab_shoot.shoot(store, load_generator=_breaks_after(1), **kw)                   # only one clip is left to make
    assert sorted(p.stem for p in saved.glob("*.mp4")) == list(SHOTS)
    assert all((saved / n).read_text() == text for n, text in before.items())


def test_a_sound_step_that_fails_does_not_cost_the_clips(studio):
    root, store = studio
    sound = _fake_sound([])
    bad = SimpleNamespace(**{**vars(sound), "setup_music": lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no wheel"))})
    kw = dict(units_per_hour=1.0, render_stills=_fake_stills([]), effects=sound, music_seeds=(1,), download=False)
    with pytest.raises(RuntimeError, match="clips are saved, but these sound steps failed: music"):
        colab_shoot.shoot(store, load_generator=fake_loader(), music=bad, **kw)
    done = {p.stem for p in (store.root / "shoot/round-one").glob("*.done")}
    assert {"clips", "effects"} <= done and "music" not in done
    colab_shoot.shoot(store, load_generator=_breaks_after(0), music=sound, **kw)       # the rerun makes only the music
    assert (store.root / "shoot/round-one/music.done").exists()


def test_the_final_take_uses_exactly_the_chosen_pictures(studio):
    import hashlib
    root, store = studio
    d = root / "stories/round-one/chosen"
    d.mkdir()
    rec = {}
    for i, sid in enumerate(SHOTS):
        Image.new("RGB", (64, 36), (50 * i, 9, 9)).save(d / f"{sid}.png")
        rec[sid] = {"from": f"stills/{sid}_s0.png", "sha256": hashlib.sha256((d / f"{sid}.png").read_bytes()).hexdigest()}
    (d / "chosen.json").write_text(json.dumps({"shots": rec}))
    assert sorted(colab_shoot.chosen_stills(store, "round-one")["picks"]) == list(SHOTS)
    Image.new("RGB", (64, 36), "white").save(d / f"{SHOTS[0]}.png")
    with pytest.raises(ValueError, match="not the picture"):
        colab_shoot.chosen_stills(store, "round-one")
    (d / "chosen.json").write_text(json.dumps({"shots": {SHOTS[0]: rec[SHOTS[0]]}}))
    with pytest.raises(ValueError, match="the story has"):
        colab_shoot.chosen_stills(store, "round-one")


def test_pickup_shots_get_clips_only(studio):
    root, store = studio
    colab_shoot.shoot(store, units_per_hour=1.0, render_stills=_fake_stills([]), load_generator=fake_loader(),
                      effects=None, music=None, download=False)
    d = root / "stories/round-one"
    assert len(list((d / "clips").glob("*.mp4"))) == len(SHOTS)
    assert not (d / "effects").exists() and not (d / "music").exists()


def test_a_shot_with_a_finished_clip_is_left_out_and_a_shot_can_be_filmed_twice(studio):
    root, store = studio
    drawn = {sid: {"motion": f"Cup number {i}."} for i, sid in enumerate(SHOTS)}
    drawn[SHOTS[0]]["clip_by"], drawn[SHOTS[1]]["again"] = "phone_call.py", [SHOTS[1] + "X"]
    chosen = root / "stories/round-one/chosen"
    chosen.mkdir()
    for i, sid in enumerate(SHOTS):
        Image.new("RGB", (64, 36), (i * 40, 90, 90)).save(chosen / f"{sid}.png")
        drawn[sid]["sha256"] = hashlib.sha256((chosen / f"{sid}.png").read_bytes()).hexdigest()
    (chosen / "chosen.json").write_text(json.dumps({"shots": drawn}))
    colab_shoot.shoot(store, units_per_hour=1.0, render_stills=colab_shoot.chosen_stills, load_generator=fake_loader(),
                      effects=None, music=None, download=False, drawn=colab_shoot.chosen_lines("round-one"))
    clips = {p.stem: json.loads(p.read_text()) for p in (root / "stories/round-one/clips").glob("*.json")}
    assert sorted(clips) == sorted([*SHOTS[1:], SHOTS[1] + "X"])
    one, two = clips[SHOTS[1]], clips[SHOTS[1] + "X"]
    assert one["prompt"] == two["prompt"] and one["seed"] != two["seed"]


def test_clips_and_effects_are_told_what_the_chosen_picture_shows(studio):
    root, store = studio
    sound = _fake_sound([])
    drawn = {sid: {"motion": f"Tetsuo lifts cup number {i} while Ami waves."} for i, sid in enumerate(SHOTS)}
    drawn[SHOTS[0]]["light"] = "Blue light"
    colab_shoot.shoot(store, units_per_hour=1.0, render_stills=_fake_stills([]), load_generator=fake_loader(), effects=sound,
                      music=sound, music_seeds=(1,), download=False, take="final", drawn=drawn)
    d = root / "stories/round-one"
    prompts = {sid: json.loads((d / "clips" / f"{sid}.json").read_text())["prompt"] for sid in SHOTS}
    for i, sid in enumerate(SHOTS):
        assert f"lifts cup number {i}" in prompts[sid] and "Tetsuo" not in prompts[sid] and "Ami" not in prompts[sid]
    assert "Blue light." in prompts[SHOTS[0]] and "Blue light" not in prompts[SHOTS[1]]
    assert all("lifts cup number" in r["prompt"] for r in json.loads((d / "effects/effects_prompts.json").read_text()))
    assert "cup number" not in (d / "story.json").read_text()


def test_running_out_of_memory_moves_to_the_slower_plan_and_keeps_it(studio):
    root, store = studio
    loads = []
    sound = _fake_sound([])
    kw = dict(units_per_hour=2.73, render_stills=_fake_stills([]), effects=sound, music=sound, download=False)
    out = colab_shoot.shoot(store, load_generator=fake_loader(loads, oom_plans=("model",)), **kw)
    assert loads == ["model", "sequential"]                 # one reload, then the clips step reuses it
    assert out["speed_test"]["memory_plan"] == "sequential" and out["speed_test"]["ran_out_of_memory"] == ["model"]
    recs = [json.loads(p.read_text()) for p in (root / "stories/round-one/clips").glob("*.json")]
    assert len(recs) == len(SHOTS) and {r["memory_plan"] for r in recs} == {"sequential"}


def test_a_gpu_too_small_for_every_plan_stops_with_a_clear_error(studio):
    _, store = studio
    with pytest.raises(RuntimeError, match="does not fit this GPU"):
        colab_shoot.shoot(store, units_per_hour=2.73, render_stills=_fake_stills([]), download=False,
                          load_generator=fake_loader(oom_plans=("model", "sequential")))


# --- setup details -------------------------------------------------------------------------------

@pytest.mark.parametrize("gb,offloads", [(23.7, True), (42.5, False), (None, False)])
def test_sound_effects_offload_only_on_a_small_card(tmp_path, monkeypatch, gb, offloads):
    cmds = []
    monkeypatch.setattr(sound_models, "_run", lambda cmd, log=print, **kw: cmds.append(cmd) or "")
    monkeypatch.setattr(colab_session, "gpu_gb", lambda: gb)
    env = {"python": "py", "code": "code", "weights": "w"}
    sound_models.run_effects(env, [{"index": 0, "video": "a.mp4", "prompt": "rain", "shot_id": "S01_01"}],
                             tmp_path, "speech", log=lambda m: None)
    assert ("--enable_offload" in cmds[0]) is offloads


def test_connected_minutes_come_from_the_vm_uptime(tmp_path):
    f = tmp_path / "uptime"
    f.write_text("1260.55 4000.10\n")
    assert colab_shoot.runtime_minutes(str(f)) == pytest.approx(21.009, abs=0.01)
    assert colab_shoot.runtime_minutes(str(tmp_path / "missing")) == 0.0


def test_sound_venvs_get_the_pinned_torch_first_and_packages_of_its_time(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sound_models, "_run", lambda cmd, log=print, **kw: calls.append([str(c) for c in cmd]) or "")
    monkeypatch.setattr(sound_models, "uv", lambda: "uv")
    sound_models.make_env(tmp_path / "env", ["acestep"], log=lambda m: None)
    assert calls[0][:2] == ["uv", "venv"]
    assert calls[1][-3:] == sound_models.TORCH_PINS and sound_models.TORCH_INDEX in calls[1]
    assert "--constraint" in calls[2] and calls[2][-1] == "acestep"
    assert calls[2][calls[2].index("--exclude-newer") + 1] == sound_models.AS_OF
    assert (tmp_path / "env" / "torch_constraints.txt").read_text().split() == sound_models.TORCH_PINS
    minor = int(next(p for p in sound_models.TORCH_PINS if p.startswith("torchaudio")).split("==2.")[1].split(".")[0])
    assert minor < 9                                                        # 2.9 on, saving a wav needs TorchCodec


def test_silent_and_broken_sounds_are_noticed(tmp_path):
    from scipy.io import wavfile
    t = np.linspace(0, 1, 8000)
    sounds = {"tone": np.sin(2 * np.pi * 220 * t).astype(np.float32), "nothing": np.zeros(8000, np.int16),
              "not_numbers": np.full(8000, np.nan, np.float32), "quiet_16_bit": (300 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)}
    for name, x in sounds.items():
        wavfile.write(tmp_path / f"{name}.wav", 8000, x)
    assert {n for n in sounds if sound_models.is_silent(tmp_path / f"{n}.wav")} == {"nothing", "not_numbers"}


def test_music_tries_again_with_offloading_only_when_memory_ran_out(tmp_path, monkeypatch):
    from scipy.io import wavfile
    jobs = []

    def fake(error):
        def run(cmd, log=print, **kw):
            job = json.loads(Path(cmd[-1]).read_text())
            jobs.append(job.get("offload", False))
            if not job.get("offload"):
                raise RuntimeError(error)
            wavfile.write(tmp_path / "score_seed1.wav", 8000, np.ones(80, np.float32))
            (tmp_path / "music_cues.json").write_text(json.dumps({"load_s": 1, "cues": [{"seed": 1, "file": "score_seed1.wav"}]}))
        return run

    env = {"python": "py", "weights": "w"}
    monkeypatch.setattr(sound_models, "_run", fake("CUDA out of memory. Tried to allocate"))
    assert sound_models.run_music(env, {}, tmp_path, seeds=(1,), log=lambda m: None)["cues"] and jobs == [False, True]
    monkeypatch.setattr(sound_models, "_run", fake("No module named acestep"))
    with pytest.raises(RuntimeError, match="acestep"):
        sound_models.run_music(env, {}, tmp_path, seeds=(1,), log=lambda m: None)


def test_the_notebook_installs_everything_the_stills_stage_needs():
    from scripts.stills.renderers import colab_packages
    nb = json.loads((REPO / "notebooks" / "shoot_round_one.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    pip = next(line for line in src.splitlines() if line.startswith("%pip install"))
    for pkg in colab_packages():
        assert f'"{pkg}"' in pip or f" {pkg} " in f" {pip} ", pkg
    assert "shoot(STORE" in src and "drive.mount" not in src


def test_bundle_can_leave_checkpoints_out(tmp_path, monkeypatch):
    import zipfile
    from scripts import colab_bundle
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "a.py").write_text("x = 1\n")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "g.pt").write_bytes(b"0" * 10)
    monkeypatch.setattr(colab_bundle, "ROOT", tmp_path)
    monkeypatch.setattr(colab_bundle, "INCLUDE", ["scripts", "models/g.pt"])
    monkeypatch.setattr(colab_bundle, "STILLS_REQUIRED", set())
    names = lambda z: sorted(zipfile.ZipFile(z).namelist())                    # noqa: E731
    assert names(colab_bundle.main()) == ["almighty-steven/models/g.pt", "almighty-steven/scripts/a.py"]
    assert names(colab_bundle.main(checkpoints=False)) == ["almighty-steven/scripts/a.py"]


def _fake_torch(monkeypatch, name, total_bytes):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: name)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i=0: SimpleNamespace(total_memory=total_bytes))


@pytest.mark.parametrize("name,total_bytes", [
    ("NVIDIA L4", 23_660_000_000),
    ("NVIDIA A100-SXM4-40GB", 42_505_273_344),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 101_970_000_000),
])
def test_the_shoot_takes_any_gpu_with_22_gb(monkeypatch, name, total_bytes):
    pytest.importorskip("torch")
    _fake_torch(monkeypatch, name, total_bytes)
    assert colab_session.require_gpu(min_gb=22).startswith(name)


def test_the_shoot_refuses_the_t4_colab_falls_back_to(monkeypatch):
    pytest.importorskip("torch")
    _fake_torch(monkeypatch, "Tesla T4", 15_830_000_000)
    with pytest.raises(RuntimeError, match="at least 22 GB"):
        colab_session.require_gpu(min_gb=22)


def test_the_shoot_notebook_checks_memory_and_pauses_after_one_clip():
    nb = json.loads((REPO / "notebooks" / "shoot_round_one.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "cs.require_gpu(min_gb=22)" in src and "require_a100" not in src
    assert "STOP_AFTER = 'speed_test'" in src and "stop_after=STOP_AFTER" in src


def test_the_kaggle_notebook_is_one_cell_that_runs_the_driver_and_pauses():
    nb = json.loads((REPO / "notebooks" / "shoot_round_one_kaggle.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 1 and "scripts/shoot/kaggle_shoot.py --stop-after speed_test" in code[0]
    assert "get_secret('HF_TOKEN')" in code[0] and "timeout" in code[0] and "print" not in code[0]


def test_the_final_notebook_shoots_from_the_chosen_pictures():
    nb = json.loads((REPO / "notebooks" / "shoot_final_kaggle.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 1 and "--chosen" in code[0] and "speed_test" not in code[0] and "--retakes" not in code[0]
    assert "print" not in code[0]


def test_the_chosen_pictures_are_the_whole_film_and_each_says_what_moves():
    picks = colab_shoot.chosen_stills(None, "round-one")["picks"]
    lines = colab_shoot.chosen_lines("round-one")
    story = json.loads((REPO / "stories/round-one/story.json").read_text())
    assert sorted(picks) == sorted(lines) == [s["id"] for s in story["shots"]] and all(v["motion"] for v in lines.values())
    prompts = call_sheet.video_prompts(call_sheet.as_drawn(story, lines))
    assert "doll" not in prompts["S01_08"] and "kotatsu" not in " ".join(prompts.values())      # not in those pictures
    nb = (REPO / "notebooks" / "shoot_final_kaggle.ipynb").read_text()
    assert "SPENT" not in nb.replace("--spent-before", "")
