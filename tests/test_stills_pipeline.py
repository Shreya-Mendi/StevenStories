"""Stills plan v2: registry, render loop, LoRA plumbing, scoring and pick rule, character sheets,
the Colab notebook and the whole-stage CPU smoke run.

No weights, no network: renderers are renderers.FakeRenderer, graders are the stand-ins, the LoRA
trainer is a fake that writes a tiny safetensors file. diffusers / VideoX-Fun are never imported.
"""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.stills import bakeoff, character_lora, character_sheets, colab_stills, evaluate, renderers
from scripts.stills.graders import Graders
from scripts.stills.models import CANDIDATES, RUN_ORDER, candidates_for_mode, disk_plan, get_candidate
from scripts.stills.shot_list import load_story

ROOT = Path(__file__).resolve().parents[1]
STORY = load_story()
IDS = ["S01_01", "S04_02", "S04_04"]
QUIET = lambda *a, **k: None                                               # noqa: E731


# --- registry ----------------------------------------------------------------------------------

def test_registry_is_the_plan_v2_lineup():
    assert [c.key for c in candidates_for_mode("live_action")] == ["qwen_image_2_1", "z_image_turbo", "sdxl_base"]
    assert [c.key for c in candidates_for_mode("anime")] == ["qwen_image_2_1", "z_image_turbo", "animagine_xl_4"]
    assert set(RUN_ORDER) == set(CANDIDATES) and "flux2_klein_9b" not in CANDIDATES
    expected = {
        "qwen_image_2_1": ("Qwen/Qwen-Image-2.1", "alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union", 40, 1.0),
        "z_image_turbo": ("Tongyi-MAI/Z-Image-Turbo", "alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1", 8, 0.9),
        "sdxl_base": ("stabilityai/stable-diffusion-xl-base-1.0", "xinsir/controlnet-union-sdxl-1.0", 30, 1.0),
        "animagine_xl_4": ("cagliostrolab/animagine-xl-4.0", "xinsir/controlnet-union-sdxl-1.0", 28, 1.0),
    }
    for key, (base, control, steps, strength) in expected.items():
        c = get_candidate(key)
        assert (c.base.repo_id, c.control.repo_id, c.steps, c.default_strength) == (base, control, steps, strength)
        for w in (c.base, c.control, *c.extras):
            assert len(w.revision) == 40 and w.bytes > 0 and w.license and w.allow_patterns
        assert c.width % 32 == 0 and c.height % 32 == 0 and (c.width, c.height) == (1344, 768)
        assert c.loading and c.vram and c.lora_script.startswith("train_dreambooth_lora_")
    # the Fun ControlNets take one control image and no reference image; xinsir takes several
    assert {c.both_controls for c in CANDIDATES.values() if c.family.startswith("videox")} == {"composite"}
    assert {c.character_reference for c in CANDIDATES.values() if c.family == "sdxl_union"} == {"ip_adapter_plus"}
    assert get_candidate("qwen_image_2_1").control_file.endswith(".safetensors")
    assert not get_candidate("qwen_image_2_1").commercial_use and get_candidate("z_image_turbo").commercial_use
    assert disk_plan()["peak_one_at_a_time_gb"] == 40.7 and disk_plan()["all_together_gb"] == 99.6
    with pytest.raises(KeyError):
        get_candidate("flux2_klein_9b")


# --- render loop ------------------------------------------------------------------------------

@pytest.fixture
def maps(tmp_path):
    """Control images for the three test shots, as structure.build would write them."""
    d = tmp_path / "structure" / "eval"
    d.mkdir(parents=True)
    for sid in IDS:
        Image.fromarray(np.zeros((768, 1344, 3), np.uint8)).save(d / f"{sid}_pose.png")
        Image.fromarray(np.full((768, 1344), 128, np.uint8)).save(d / f"{sid}_depth.png")
    return tmp_path / "structure"


def test_plan_jobs_pairs_arms_per_shot_with_one_seed(maps):
    cand = get_candidate("animagine_xl_4")
    jobs = bakeoff.plan_jobs(cand, "anime", {**bakeoff.BAKEOFF, **bakeoff.TIER_ARMS}, STORY, shot_ids=IDS,
                             triggers={"THEO": "zqtheo"})
    assert len(jobs) == 12 and [j["shot_id"] for j in jobs[:4]] == ["S01_01"] * 4
    assert {j["seed"] for j in jobs if j["shot_id"] == "S04_02"} == {bakeoff.seed_for("S04_02")}
    deep = [j for j in jobs if j["arm"] == "tier_deep" and j["shot_id"] == "S04_04"][0]
    assert deep["triggers"] == {"THEO": "zqtheo"} and "zqtheo" in deep["prompt"]
    assert all("zqtheo" not in j["prompt"] for j in jobs if j["arm"] != "tier_deep")
    naive = [j for j in jobs if j["arm"] == "tier_naive"][0]
    assert naive["recipe"] == {"prompt_tier": "naive", "control": None, "strength": None,
                               "character_reference": False, "character_lora": False}
    with pytest.raises(ValueError):
        bakeoff.plan_jobs(cand, "live_action", bakeoff.BAKEOFF, STORY)


def test_run_arms_is_resumable_and_records_each_render(tmp_path, maps):
    made = []
    kw = dict(story=STORY, out_root=tmp_path / "out", structure_root=maps, shot_ids=IDS,
              renderer_factory=renderers.fake_factory(made), log=QUIET)
    out = bakeoff.run_arms("z_image_turbo", "live_action", bakeoff.BAKEOFF, **kw)
    assert out == {"planned": 3, "already_done": 0, "copied": 0, "rendered": 3}
    cdir = tmp_path / "out" / "eval" / "z_image_turbo"
    renders = json.loads((cdir / "renders.json").read_text())
    assert len(renders["images"]) == 3 and sum(r["warmup"] for r in renders["images"].values()) == 1
    r = renders["images"]["live_action/bakeoff/S04_02.png"]
    assert r["recipe"]["control"] == "depth" and r["recipe"]["strength"] == 0.9 and r["negative_prompt"] is None
    assert made[0].calls[0]["control"] == "depth" and made[0].calls[0]["n_control_images"] == 1
    assert bakeoff.run_arms("z_image_turbo", "live_action", bakeoff.BAKEOFF, **kw)["rendered"] == 0
    assert len(made) == 1                                                   # nothing missing: model never loaded
    (cdir / "live_action" / "bakeoff" / "S04_04.png").unlink()
    assert bakeoff.run_arms("z_image_turbo", "live_action", bakeoff.BAKEOFF, **kw)["rendered"] == 1
    assert not list(cdir.glob("**/*.tmp*"))


def test_identical_arm_is_copied_not_rendered(tmp_path, maps):
    made = []
    kw = dict(story=STORY, out_root=tmp_path / "out", structure_root=maps, shot_ids=IDS,
              renderer_factory=renderers.fake_factory(made), log=QUIET)
    bakeoff.run_arms("qwen_image_2_1", "anime", bakeoff.BAKEOFF, **kw)
    # Qwen-Image's control pipeline takes no reference image, so its middle tier IS the bake-off recipe
    out = bakeoff.run_arms("qwen_image_2_1", "anime", {"tier_middle": bakeoff.TIER_ARMS["tier_middle"]},
                           char_refs={"THEO": str(maps / "eval" / "S04_04_pose.png")}, **kw)
    assert out == {"planned": 3, "already_done": 0, "copied": 3, "rendered": 0} and len(made) == 1
    # and the experiment's depth at 1.0 equals the bake-off too (card strength 1.0)
    out = bakeoff.run_arms("qwen_image_2_1", "anime", {"exp_depth_1.0": bakeoff.Arm(control="depth", strength=1.0)}, **kw)
    assert out["copied"] == 3
    # SDXL takes the reference image, so its middle tier is a different recipe
    bakeoff.run_arms("sdxl_base", "live_action", bakeoff.BAKEOFF, **kw)
    out = bakeoff.run_arms("sdxl_base", "live_action", {"tier_middle": bakeoff.TIER_ARMS["tier_middle"]},
                           char_refs={"THEO": str(maps / "eval" / "S04_04_pose.png")}, **kw)
    assert out["rendered"] == 3 and made[-1].character_reference
    assert [c["character_refs"] for c in made[-1].calls] == [0, 1, 1]       # Theo is in S04_02 and S04_04


def test_lora_arm_switches_loras_per_character_set(tmp_path, maps):
    made = []
    kw = dict(story=STORY, out_root=tmp_path / "out", structure_root=maps, shot_ids=IDS,
              renderer_factory=renderers.fake_factory(made), log=QUIET)
    with pytest.raises(ValueError):
        bakeoff.run_arms("z_image_turbo", "anime", {"tier_deep": bakeoff.TIER_ARMS["tier_deep"]}, **kw)
    loras = {"THEO": "models/x/THEO/w.safetensors", "MARA": "models/x/MARA/w.safetensors"}
    bakeoff.run_arms("z_image_turbo", "anime", {"tier_deep": bakeoff.TIER_ARMS["tier_deep"]}, char_loras=loras,
                     triggers={"THEO": "zqtheo", "MARA": "zqmara"}, **kw)
    calls = made[0].calls
    assert [c["loras"] for c in calls] == [[], ["MARA", "THEO"], ["THEO"]]  # S01_01 has nobody; grouped by set
    assert all(("zq" in c["prompt"]) == bool(c["loras"]) for c in calls)


def test_experiment_arms_follow_the_two_stage_design():
    a = bakeoff.experiment_arms("a")
    assert list(a) == ["exp_text", "exp_pose_0.75", "exp_depth_0.75", "exp_both_0.75"]
    assert a["exp_text"].control is None and {x.strength for k, x in a.items() if k != "exp_text"} == {0.75}
    assert list(bakeoff.experiment_arms("b", "pose")) == ["exp_pose_0.5", "exp_pose_1.0"]
    with pytest.raises(ValueError):
        bakeoff.experiment_arms("b", "text")


# --- LoRA plumbing -----------------------------------------------------------------------------

def _lora_file(path, rank=4, meta=None):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    save_file({"transformer.transformer_blocks.0.attn.to_q.lora_A.weight": torch.ones(rank, 8),
               "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": torch.ones(8, rank)}, str(path),
              metadata=meta)
    return path


def test_videox_copy_strips_the_prefix_and_sets_alpha(tmp_path):
    from safetensors.torch import load_file
    out, probe = renderers.videox_lora_copy(_lora_file(tmp_path / "w.safetensors", rank=4))
    state = load_file(str(out))
    assert probe == "transformer_blocks.0.attn.to_q.lora_A.weight"
    assert float(state["transformer_blocks.0.attn.to_q.alpha"]) == 4.0          # alpha = rank: scale 1
    out, _ = renderers.videox_lora_copy(_lora_file(tmp_path / "m.safetensors", rank=4, meta={"lora_alpha": "16"}))
    assert float(load_file(str(out))["transformer_blocks.0.attn.to_q.alpha"]) == 16.0


def test_merge_guard_refuses_a_lora_that_changed_nothing(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    lora = _lora_file(tmp_path / "w.safetensors")

    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = torch.nn.Linear(8, 8)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attn()

    pipe = types.SimpleNamespace(transformer=types.SimpleNamespace(transformer_blocks=torch.nn.ModuleList([Block()])))

    def noop(p, *a, **k):
        return p

    def real(p, *a, **k):
        p.transformer.transformer_blocks[0].attn.to_q.weight.data += 1.0
        return p

    fake = types.ModuleType("videox_fun.utils")
    fake.merge_lora, fake.unmerge_lora = noop, noop
    monkeypatch.setitem(sys.modules, "videox_fun", types.ModuleType("videox_fun"))
    monkeypatch.setitem(sys.modules, "videox_fun.utils", fake)
    with pytest.raises(RuntimeError, match="did not change"):
        renderers.merge_lora_checked(pipe, lora, 1.0, "cpu", torch.float32, log=QUIET)
    fake.merge_lora = real
    assert renderers.merge_lora_checked(pipe, lora, 1.0, "cpu", torch.float32, log=QUIET) is pipe


def test_lora_training_command_per_family():
    sdxl = character_lora.command("sdxl_base", "/b", "/t", "/o", "zqtheo, x", "s.py")
    assert "--variant" in sdxl and "--lora_alpha" not in sdxl and "--pretrained_vae_model_name_or_path" in sdxl
    anim = character_lora.command("animagine_xl_4", "/b", "/t", "/o", "p", "s.py")
    assert "--variant" not in anim
    qwen = character_lora.command("qwen_image_2_1", "/b", "/t", "/o", "p", "s.py")
    for flag, value in (("--rank", "16"), ("--lora_alpha", "16"), ("--learning_rate", "0.0001"),
                        ("--max_train_steps", "500"), ("--resolution", "1024"), ("--seed", "540"),
                        ("--dataset_name", "/t"), ("--caption_column", "text")):
        assert qwen[qwen.index(flag) + 1] == value, flag
    assert {"--cache_latents", "--offload", "--gradient_checkpointing"} <= set(qwen)
    assert get_candidate("qwen_image_2_1").lora_script == "train_dreambooth_lora_qwenimage21.py"


def test_lora_train_records_sha_and_skips_when_done(tmp_path, monkeypatch):
    monkeypatch.setattr(character_lora, "LORA_DIR", tmp_path / "models")
    monkeypatch.setattr(character_lora, "OUTPUTS", tmp_path / "outputs")
    calls = []

    def runner(cmd):
        calls.append(cmd)
        colab_stills._fake_lora_trainer(cmd)

    r = character_lora.train("z_image_turbo", "anime", "eval", "THEO", tmp_path / "train", "zqtheo, x", runner=runner, log=QUIET)
    assert len(r["sha256"]) == 64 and len(calls) == 1
    log = json.loads((tmp_path / "outputs" / "stills_loras_eval_anime.json").read_text())
    assert log["loras"]["THEO"]["sha256"] == r["sha256"] and log["loras"]["THEO"]["config"]["rank"] == 16
    character_lora.train("z_image_turbo", "anime", "eval", "THEO", tmp_path / "train", "zqtheo, x", runner=runner, log=QUIET)
    assert len(calls) == 1


# --- character sheets --------------------------------------------------------------------------

def test_sheet_helpers():
    assert character_sheets.trigger_word("MARA") == "zqmara"
    theo = STORY["characters"]["THEO"]
    assert character_sheets.caption("THEO", theo, "back", "natural").startswith("zqtheo, ")
    tags = character_sheets.caption("THEO", theo, "front", "tags").split(", ")
    assert tags[:2] == ["zqtheo", "1boy"] and "facing viewer" in tags
    p = character_sheets.sheet_prompt(theo, "anime", "tags", True)
    assert "reference sheet" in p["prompt"] and p["negative_prompt"]
    rgb = np.zeros((90, 300, 3), np.uint8)
    assert [x.shape for x in character_sheets.split_panels(rgb, [])] == [(90, 100, 3)] * 3
    people = [{"box": [x, 0.1, x + 0.2, 0.9]} for x in (0.7, 0.05, 0.4)]
    panels = character_sheets.split_panels(rgb, people)
    assert len(panels) == 3 and panels[0].shape[1] < 100                    # boxes, sorted left to right
    sq = character_sheets.to_square(np.full((200, 100, 3), 7, np.uint8), size=64)
    assert sq.size == (64, 64) and np.asarray(sq)[0, 0].tolist() == [7, 7, 7]


def test_make_sheets_keeps_one_sheet_and_writes_a_training_set(tmp_path):
    story = {**STORY, "shots": [s for s in STORY["shots"] if s["id"] in IDS]}
    out = character_sheets.make_sheets("sdxl_base", "live_action", story, Graders(stand_in=True), out_root=tmp_path,
                                       characters=["THEO"], seeds=2, renderer_factory=renderers.fake_factory(),
                                       device="cpu", log=QUIET)
    theo = out["THEO"]
    train = bakeoff.resolve_path(theo["train_dir"])
    assert theo["trigger"] == "zqtheo" and theo["kept"] in (0, 1) and len(theo["sheets"]) == 2
    lines = [json.loads(x) for x in (train / "metadata.jsonl").read_text().splitlines()]
    assert [x["file_name"] for x in lines] == ["front.png", "three-quarter.png", "back.png"]
    assert all(x["text"].startswith("zqtheo") for x in lines)
    assert Image.open(train / "front.png").size == (1024, 1024)


# --- scoring and the pick rule -----------------------------------------------------------------

def row(name, match, clip, sec, n=50, identity=None, complete=True):
    return {"candidate": name, "arm": name, "shot_size_match": match, "clip_score": clip, "median_seconds": sec,
            "n": n, "complete": complete, "identity": identity}


def test_pick_applies_floor_then_match_then_speed():
    rows = [row("a", 0.80, 20.0, 30.0), row("b", 0.78, 26.0, 4.0), row("c", 0.90, 22.0, 6.0),
            row("d", 0.99, 30.0, 1.0, complete=False)]
    d = evaluate.pick(rows)
    # best complete CLIPScore 26 -> floor 23.4: a and c fail it; b wins alone
    assert d["floor"] == pytest.approx(23.4) and d["passed"] == ["b"] and d["winner"] == "b"
    assert d["left_out_incomplete"] == ["d"]
    rows = [row("a", 0.80, 25.0, 30.0), row("b", 0.79, 26.0, 4.0), row("c", 0.70, 25.5, 1.0)]
    d = evaluate.pick(rows)
    assert d["tied"] == ["a", "b"] and d["winner"] == "b"                  # 0.01 apart is within one shot (0.02)
    rows = [row("a", 0.80, 25.0, 3.0, identity=60.0), row("b", 0.80, 25.0, 4.0, identity=70.0)]
    assert evaluate.pick(rows, tie_break="identity")["winner"] == "b"
    with pytest.raises(ValueError):
        evaluate.pick([row("x", 0.5, 20.0, 1.0, complete=False)])


def test_grade_score_and_mispredictions_on_fake_renders(tmp_path, maps, monkeypatch):
    story = {**STORY, "shots": [s for s in STORY["shots"] if s["id"] in IDS]}
    kw = dict(story=story, out_root=tmp_path / "out", structure_root=maps, renderer_factory=renderers.fake_factory(),
              log=QUIET)
    bakeoff.run_arms("animagine_xl_4", "anime", bakeoff.BAKEOFF, **kw)
    cdir = tmp_path / "out" / "eval" / "animagine_xl_4"
    records = {s["id"]: {"people": []} for s in story["shots"]}
    g = evaluate.grade_candidate(cdir, story, "anime", Graders(stand_in=True), records, log=QUIET)
    assert len(g["images"]) == 3
    again = evaluate.grade_candidate(cdir, story, "anime", Graders(stand_in=True), records, log=QUIET)
    assert again == g                                                       # nothing graded twice
    (r,) = evaluate.summarize(tmp_path / "out", "eval", story, "anime", ["animagine_xl_4"])
    assert r["arm"] == "bakeoff" and r["n"] == 3 and r["complete"] and r["n_pose"] == 0 and r["pose_pck"] is None
    assert 0 <= r["shot_size_match"] <= 1 and r["median_seconds"] is not None and sum(r["framing"].values()) == 3
    m = evaluate.mispredictions(tmp_path / "out", "eval", story, "animagine_xl_4", "anime", "bakeoff", k=2)
    assert len(m["items"]) == 2 and all(i["cause"] == "" and i["mitigation"] == "" for i in m["items"])
    assert len({i["shot_id"] for i in m["items"]}) == 2


def test_results_record_the_code_that_made_them():
    from src.almighty import runlog
    assert len(runlog.code_hash(evaluate.CODE_FILES)) == 64


# --- notebook, bundle, smoke run ---------------------------------------------------------------

def test_notebook_uses_the_hub_store_and_holds_no_model_code():
    nb = json.loads((ROOT / "notebooks" / "stills_bakeoff.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    text = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "drive" not in code.lower()                                      # no Google Drive anywhere
    assert "drive.mount" not in text and "MyDrive" not in text
    assert "HubStore('ShreyaMendi/almighty-steven-runs', token=userdata.get('HF_TOKEN'))" in code
    assert "cs.require_a100()" in code
    for part in ("bakeoff", "experiment", "tiers", "round_one", "pack"):
        assert f"run_stills(STORE, parts=['{part}'])" in code
    for banned in ("from_pretrained", "import diffusers", "def ", "class ", "torch.Generator", "input("):
        assert banned not in code, banned
    pip_line = next(line for line in code.splitlines() if line.startswith("%pip install"))
    assert pip_line.split()[3:] == [f'"{p}"' if any(c in p for c in "<>=") else p for p in renderers.colab_packages()]


def test_code_bundle_carries_the_stills_inputs_but_no_frames():
    from scripts import colab_bundle
    for item in ("models/shotcheck_resnet50_full.pt", "models/shotcheck_anime_resnet50_full_la_lr9e-05.pt",
                 "data/processed/stills/structure", "stories/round-one"):
        assert item in colab_bundle.INCLUDE
    assert not any("trailershotscale" in i.lower() or "data/raw" in i or "reference/" in i for i in colab_bundle.INCLUDE)


def test_whole_stage_smoke_run_resumes_from_the_store(tmp_path):
    r = colab_stills.smoke(tmp_path / "smoke")
    assert "pick_bakeoff.done" in r["done_markers"] and "round_one_table.done" in r["done_markers"]
    assert {"stills_bakeoff_live_action.json", "stills_bakeoff_anime.json", "stills_experiment_anime.json",
            "stills_tiers_live_action.json", "stills_mispredictions_anime.json", "stills_round-one.json"} <= set(r["outputs"])
    second = r["second_run"]
    assert r["restored_on_rerun"] > 0 and ": start" not in second           # every step skipped on the rerun
    assert second.count("done in an earlier session, skipped") == len(r["done_markers"])
    bake = json.loads((tmp_path / "smoke" / "data" / "outputs" / "stills_bakeoff_anime.json").read_text())
    assert bake["metrics"]["pick"]["winner"] in {"qwen_image_2_1", "z_image_turbo", "animagine_xl_4"}
    assert bake["git_commit"] is None or len(bake["git_commit"]) == 40
    assert len(bake["code_sha256"]) == 64 and bake["seed"] == 540
