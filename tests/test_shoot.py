"""The shoot driver, run on the CPU with fakes: fake stills, the animate stage's fake video model,
fake sound models. Checks the call sheet, the budget stop, the file layout the edit stage reads,
and that a second session skips every finished step."""

import csv
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scripts import colab_run, colab_session
from scripts.animate.fakes import FakeVideoGenerator

def fake_loader():
    """The bake-off calls load_generator(model_key, moves); the fake wants a memory plan."""
    return lambda key, moves: FakeVideoGenerator(key, "model", scale=0.25)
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


# --- setup details -------------------------------------------------------------------------------

def test_connected_minutes_come_from_the_vm_uptime(tmp_path):
    f = tmp_path / "uptime"
    f.write_text("1260.55 4000.10\n")
    assert colab_shoot.runtime_minutes(str(f)) == pytest.approx(21.009, abs=0.01)
    assert colab_shoot.runtime_minutes(str(tmp_path / "missing")) == 0.0


def test_sound_venvs_get_the_hosts_torch_build_first(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sound_models, "_run", lambda cmd, log=print, **kw: calls.append([str(c) for c in cmd]) or "")
    monkeypatch.setattr(sound_models, "uv", lambda: "uv")
    monkeypatch.setattr(sound_models, "host_torch",
                        lambda: (["torch==2.9.0", "torchaudio==2.9.0"], "https://download.pytorch.org/whl/cu126"))
    sound_models.make_env(tmp_path / "env", ["acestep"], log=lambda m: None)
    assert calls[0][:2] == ["uv", "venv"]
    assert "--index-url" in calls[1] and calls[1][-2:] == ["torch==2.9.0", "torchaudio==2.9.0"]
    assert "--constraint" in calls[2] and calls[2][-1] == "acestep"
    assert (tmp_path / "env" / "torch_constraints.txt").read_text().split() == ["torch==2.9.0", "torchaudio==2.9.0"]
    pins, index = sound_models.host_torch()       # on this Mac: a CPU build, so no CUDA index
    assert any(p.startswith("torch==") for p in pins) and "+" not in "".join(pins)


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
    ("NVIDIA A100-SXM4-40GB", 42_505_273_344),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 101_970_000_000),
])
def test_the_shoot_takes_any_gpu_with_40_gb(monkeypatch, name, total_bytes):
    pytest.importorskip("torch")
    _fake_torch(monkeypatch, name, total_bytes)
    assert colab_session.require_gpu(min_gb=40).startswith(name)


def test_the_shoot_refuses_a_small_gpu(monkeypatch):
    pytest.importorskip("torch")
    _fake_torch(monkeypatch, "NVIDIA L4", 23_660_000_000)
    with pytest.raises(RuntimeError, match="at least 40 GB"):
        colab_session.require_gpu(min_gb=40)


def test_the_shoot_notebook_checks_memory_not_the_card_name():
    nb = json.loads((REPO / "notebooks" / "shoot_round_one.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "cs.require_gpu(min_gb=40)" in src and "require_a100" not in src
