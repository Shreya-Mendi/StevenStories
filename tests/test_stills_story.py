"""The first film's stills step (story_stills.py) and the two renderer changes it needs: the xinsir
ProMax folder and long prompts in chunks. CPU only, no weights: fake renderer, stand-in graders,
fake pipelines."""

import hashlib
import json
import sys
import types

import numpy as np
import pytest
from PIL import Image

from scripts.colab_run import LocalStore
from scripts.shoot import kaggle_shoot
from scripts.stills import bakeoff, renderers, story_stills
from scripts.stills.prompts import WEATHER_TAGS, build_prompt
from scripts.stills.models import XINSIR_UNION, Weights, get_candidate
from scripts.stills.shot_list import ROOT, load_story

STORY = load_story(ROOT / "stories" / "round-one" / "story.json")
QUIET = lambda *a, **k: None                                               # noqa: E731


# --- plan ---------------------------------------------------------------------------------------

def test_pose_joins_depth_only_when_a_person_is_drawn_and_a_human_is_in_frame():
    by_id = {s["id"]: s for s in STORY["shots"]}
    drawn, none = {"people_drawn": 1}, {"people_drawn": 0}
    assert story_stills.control_kind(by_id["S01_01"], STORY, drawn) == "both"      # Tetsuo
    assert story_stills.control_kind(by_id["S01_07"], STORY, drawn) == "depth"     # the doll alone
    assert story_stills.control_kind(by_id["S01_05"], STORY, drawn) == "both"      # Tetsuo and the doll
    assert story_stills.control_kind(by_id["S01_01"], STORY, none) == "depth"


def test_plan_is_four_seeds_per_shot_with_one_prompt_per_shot():
    records = {s["id"]: {"people_drawn": 1} for s in STORY["shots"]}
    jobs = story_stills.plan(STORY, records)
    assert len(jobs) == 48 and len({j["relpath"] for j in jobs}) == 48
    for sid in {j["shot_id"] for j in jobs}:
        mine = [j for j in jobs if j["shot_id"] == sid]
        assert [j["k"] for j in mine] == [0, 1, 2, 3] and len({j["seed"] for j in mine}) == 4
        assert mine[0]["seed"] == bakeoff.seed_for(sid)                     # seed 0 is the bake-off's seed
        assert len({(j["prompt"], j["negative_prompt"], j["control"]) for j in mine}) == 1
    assert all(j["negative_prompt"] and j["strength"] == 1.0 for j in jobs)
    assert story_stills.plan(STORY, records, shot_ids={"S01_09"}, seeds=2)[1]["relpath"] == "stills/S01_09_s1.png"


def _tags(prompt):
    return [t.strip() for t in prompt.split(",")]


def test_retakes_draw_every_shot_without_control_and_at_half_strength_on_the_first_seeds():
    records = {s["id"]: {"people_drawn": 1} for s in STORY["shots"]}
    first, again = story_stills.plan(STORY, records), story_stills.plan(STORY, records, takes=story_stills.RETAKES)
    assert len(again) == 48 and len({j["relpath"] for j in again}) == 48
    for sid in {j["shot_id"] for j in again}:
        old, new = ([j for j in jobs if j["shot_id"] == sid] for jobs in (first, again))
        assert [j["seed"] for j in new] == [old[0]["seed"], old[1]["seed"]] * 2          # paired by seed across strengths
        assert [(j["control"], j["strength"]) for j in new] == [(None, None)] * 2 + [(old[0]["control"], 0.5)] * 2
        assert len({j["prompt"] for j in new}) == 1 and "rain" not in _tags(new[0]["prompt"])


def test_only_the_bare_weather_tag_leaves_an_indoor_prompt():
    prompt = lambda shot, bare: _tags(build_prompt(shot, "anime", "cinematic", "tags", True, STORY, bare_weather=bare)["prompt"])
    for shot in STORY["shots"]:
        old, new = prompt(shot, True), prompt(shot, False)
        assert "rain" in old and [t for t in old if t not in WEATHER_TAGS] == new
    assert "rain" in prompt({**STORY["shots"][0], "int_ext": "EXT"}, False)


def test_fixes_draw_only_the_shots_with_their_own_line_and_nothing_else_of_the_scene():
    records = {s["id"]: {"people_drawn": 1} for s in STORY["shots"]}
    sheet = story_stills.shot_sheet("round-one")
    by_id = {s["id"]: s for s in STORY["shots"]}
    jobs = story_stills.plan(STORY, records, takes=story_stills.FIXES, sheet=sheet)
    assert sheet and set(sheet) <= set(by_id) and len(jobs) == len(sheet) * len(story_stills.FIXES)
    assert all(j["control"] is None and j["strength"] is None for j in jobs)
    for j in jobs:
        entry, tags = sheet[j["shot_id"]], _tags(j["prompt"])
        assert tags[:3] == [entry["count"], "original", "safe"] and tags[-1] == "absurdres"
        assert "laundry basket" not in tags and len(tags) == len(set(tags))
        people = by_id[j["shot_id"]]["people_in_frame"]
        assert entry["count"] == ("1boy" if people else "no humans")
        if {"AMI", "TETSUO"} <= set(by_id[j["shot_id"]]["characters"]):       # one of the two looks per frame, never both
            assert ("button eyes" in tags) != ("old man" in tags)


def test_the_first_fixes_run_draws_the_doll_alone_and_only_the_shots_without_her(tmp_path):
    sheet = story_stills.without(story_stills.shot_sheet(), STORY, "AMI")
    assert set(sheet) == {"S01_01", "S01_09", "S01_12"}
    designs, calls = story_stills.shot_sheet(part="designs"), []

    def renderer(request):
        calls.append(request)
        return Image.new("RGB", (32, 18))
    made = story_stills.render_designs(designs, tmp_path, lambda: renderer)
    assert made == {"designs": 8} and len({c["seed"] for c in calls}) == 8
    assert all(c["control"] is None and "no humans" in _tags(c["prompt"]) for c in calls)
    assert len(list((tmp_path / "designs").glob("AMI_*.png"))) == 8
    story_stills.render_designs(designs, tmp_path, lambda: renderer)
    assert len(calls) == 8                                                    # a rerun draws nothing again


# --- pick and contact sheet ---------------------------------------------------------------------

def _film(tmp_path, grades_by_shot):
    """A film folder with renders.json, grades.json and tiny stills, as the render and grade steps leave it."""
    out = tmp_path / "film"
    (out / "stills").mkdir(parents=True)
    renders, grades = {}, {}
    for sid, rows in grades_by_shot.items():
        for k, (seen, match, clip) in enumerate(rows):
            r = f"stills/{sid}_s{k}.png"
            Image.new("RGB", (64, 36), (40 * k, 80, 120)).save(out / r)
            renders[r] = {"shot_id": sid, "k": k, "seed": 100 + k, "control": "depth", "seconds": 1.0}
            grades[r] = {"shot_id": sid, "k": k, "seed": 100 + k, "planned": "MS", "planned_label": "medium",
                         "seen": seen, "confidence": 0.7, "match": match, "clip_score": clip}
    (out / "renders.json").write_text(json.dumps({"slug": "round-one", "candidate": "animagine_xl_4",
                                                  "label": "Animagine", "images": renders}))
    (out / "grades.json").write_text(json.dumps({"images": grades, "graders": {"clip": "stand-in"}}))
    return out


def test_pick_takes_framing_first_then_clip_and_flags_a_miss(tmp_path):
    story = {"shots": [{"id": "A", "beat": "a", "scale": "MS"}, {"id": "B", "beat": "b", "scale": "MS"}]}
    out = _film(tmp_path, {
        "A": [("wide", False, 30.0), ("medium", True, 22.0), ("medium", True, 25.0), ("close", False, 29.0)],
        "B": [("wide", False, 20.0), ("close", False, 27.0), ("wide", False, 21.0), ("close", False, 27.0)]})
    picks = story_stills.pick(out, story)
    a, b = picks["shots"]
    assert a["picked_seed"] == 102 and a["framing_matched"]                # a framing match beats CLIP 30
    assert b["picked_seed"] == 101 and not b["framing_matched"]            # no match: best CLIP, first on a tie
    assert picks["summary"] == {"shots": 2, "framing_matched": 1, "seeds_with_framing_match": 2,
                                "mean_clip_picked": 26.0, "mean_clip_all": 25.125}
    assert (out / "picked" / "A.png").read_bytes() == (out / "stills" / "A_s2.png").read_bytes()
    assert json.loads((out / "picks.json").read_text())["shots"][0]["seeds"][1]["clip_score"] == 22.0
    sheet = Image.open(story_stills.contact_sheet(out, picks, thumb_w=64, text_w=100))
    assert sheet.width == 100 + 4 * (64 + 8) + 8 and sheet.height > 2 * 36
    with pytest.raises(ValueError, match="4 graded stills, expected 3"):
        story_stills.pick(out, story, seeds=3)


# --- grader checkpoint from the store -----------------------------------------------------------

def test_checkpoint_comes_from_the_store_and_is_hash_checked(tmp_path):
    store = LocalStore(tmp_path / "store")
    (tmp_path / "store" / "models").mkdir()
    (tmp_path / "store" / "models" / "g.pt").write_bytes(b"weights")
    root = tmp_path / "runtime"
    sha = "4d2a3b6e4f3d9e3f3f7f8c2d6c9a3b1e8c8c4f7e0d8a2b1c6e5f4a3b2c1d0e9f"
    with pytest.raises(ValueError, match="expected"):
        story_stills.fetch_from_store(store, "models/g.pt", root=root, sha256=sha, log=QUIET)
    assert not (root / "models" / "g.pt").exists()                       # a bad file is not left behind
    import hashlib
    good = hashlib.sha256(b"weights").hexdigest()
    assert story_stills.fetch_from_store(store, "models/g.pt", root=root, sha256=good, log=QUIET).read_bytes() == b"weights"
    with pytest.raises(FileNotFoundError):
        story_stills.fetch_from_store(store, "models/missing.pt", root=root, log=QUIET)


def test_checkpoint_on_the_hub_is_found_with_or_without_the_run_prefix(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    blob = tmp_path / "blob.pt"
    blob.write_bytes(b"w")
    asked = []

    def fake_download(repo_id, path, token=None, repo_type=None):
        asked.append(path)
        if path != "runs/a100/models/g.pt":
            raise EntryNotFoundError(path)
        return str(blob)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    hub = types.SimpleNamespace(repo_id="ShreyaMendi/x", token=None, _p=lambda p: f"runs/a100/{p}",
                                describe=lambda: "hub")
    story_stills.fetch_from_store(hub, "models/g.pt", root=tmp_path / "rt", log=QUIET)
    assert asked == ["models/g.pt", "runs/a100/models/g.pt"] and (tmp_path / "rt" / "models" / "g.pt").exists()


# --- renderer: ProMax folder and long prompts --------------------------------------------------

def test_promax_pair_is_linked_under_the_names_diffusers_reads(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config_promax.json").write_text('{"num_control_type": 8}')
    (snap / "diffusion_pytorch_model_promax.safetensors").write_bytes(b"w")
    out = renderers.union_folder(XINSIR_UNION, snapshot=snap, cache=tmp_path / "cache")
    assert json.loads((out / "config.json").read_text()) == {"num_control_type": 8}
    assert (out / "diffusion_pytorch_model.safetensors").read_bytes() == b"w"
    assert renderers.union_folder(XINSIR_UNION, snapshot=snap, cache=tmp_path / "cache") == out   # rerun is fine
    plain = Weights("r/x", "0" * 40, ("config.json",), 1, "MIT", True)
    assert renderers.union_folder(plain, snapshot=snap) == snap
    assert get_candidate("animagine_xl_4").control is XINSIR_UNION and "promax" in XINSIR_UNION.allow_patterns[1]


def words(text):
    return len(text.replace(",", " ,").split())


def test_long_prompts_split_at_commas_under_the_limit():
    tags = [f"tag{i} word" for i in range(40)]                             # 40 tags of 3 'tokens' with the comma
    chunks = renderers.chunk_prompt(", ".join(tags), words, limit=20)
    assert all(words(c) <= 20 for c in chunks) and len(chunks) > 1
    assert ", ".join(chunks).split(", ") == tags                           # nothing lost, order kept, no tag cut
    long_piece = " ".join(f"w{i}" for i in range(50))
    parts = renderers.chunk_prompt(long_piece, words, limit=20)
    assert all(words(p) <= 20 for p in parts) and " ".join(parts).split() == long_piece.split()
    assert renderers.chunk_prompt("short, prompt", words) == ["short, prompt"]


def test_union_renderer_sends_joined_embeddings_not_the_cut_prompt():
    torch = pytest.importorskip("torch")
    calls = {}

    class Tok:
        def __call__(self, text, add_special_tokens=True):
            n = words(text) + (2 if add_special_tokens else 0)
            return types.SimpleNamespace(input_ids=list(range(n)))

    class Pipe:
        tokenizer = Tok()

        def encode_prompt(self, prompt, negative_prompt, **kw):
            calls.setdefault("chunks", []).append((prompt, negative_prompt))
            tag = float(len(calls["chunks"]))
            return (torch.full((1, 77, 8), tag), torch.zeros(1, 77, 8), torch.full((1, 4), tag), torch.zeros(1, 4))

        def __call__(self, **kw):
            calls["kwargs"] = kw
            return types.SimpleNamespace(images=[Image.new("RGB", (8, 8))])

    r = renderers.SdxlUnionRenderer.__new__(renderers.SdxlUnionRenderer)
    r.cand, r.torch, r.device, r.character_reference, r.pipe = get_candidate("animagine_xl_4"), torch, "cpu", False, Pipe()
    prompt = ", ".join(f"tag{i} word" for i in range(40))                  # 120 'tokens': 2 chunks of <= 75
    pose = Image.new("RGB", (8, 8))
    request = {"prompt": prompt, "negative_prompt": "lowres, bad hands", "seed": 7,
               "control": {"kind": "both", "strength": 1.0, "images": [("pose", pose), ("depth", pose)]}}
    r(request)
    kw = calls["kwargs"]
    assert "prompt" not in kw and "negative_prompt" not in kw
    assert kw["prompt_embeds"].shape == (1, 154, 8) and kw["negative_prompt_embeds"].shape == (1, 154, 8)
    assert float(kw["pooled_prompt_embeds"][0, 0]) == 1.0                  # pooled from the first chunk
    assert [q for _, q in calls["chunks"]] == ["lowres, bad hands", ""]    # negative padded with an empty chunk
    assert kw["control_mode"] == [0, 1] and kw["controlnet_conditioning_scale"] == 1.0
    assert request["prompt_chunks"] == 2 and request["prompt_cut"] is False


def test_a_reference_acts_only_inside_its_box(monkeypatch):
    torch = pytest.importorskip("torch")
    seen = {}

    class Masks:                                          # diffusers' processor: one [1, H, W] mask per picture, 0 or 1
        def preprocess(self, images, height, width):
            return torch.stack([torch.from_numpy(np.array(m.resize((width, height)))).float()[None] / 255 for m in images])

    class Pipe:
        tokenizer = staticmethod(lambda text, add_special_tokens=True: types.SimpleNamespace(input_ids=[0] * 5))

        def set_ip_adapter_scale(self, s):
            seen["scale"] = s

        def encode_prompt(self, **kw):
            return tuple(torch.zeros(1, 77, 8) for _ in range(2)) + tuple(torch.zeros(1, 4) for _ in range(2))

        def __call__(self, **kw):
            seen["kw"] = kw
            return types.SimpleNamespace(images=[Image.new("RGB", (8, 8))])

    monkeypatch.setitem(sys.modules, "diffusers", types.ModuleType("diffusers"))
    fake = types.ModuleType("diffusers.image_processor")
    fake.IPAdapterMaskProcessor = Masks
    monkeypatch.setitem(sys.modules, "diffusers.image_processor", fake)
    r = renderers.SdxlUnionRenderer.__new__(renderers.SdxlUnionRenderer)
    r.cand, r.torch, r.device, r.character_reference, r.pipe = get_candidate("animagine_xl_4"), torch, "cpu", True, Pipe()
    ami, box = Image.new("RGB", (64, 64), "red"), (0.25, 0.5, 0.75, 1.0)
    r({"prompt": "a", "negative_prompt": "b", "seed": 1, "control": None, "character_refs": [ami], "reference_box": box})
    mask = seen["kw"]["cross_attention_kwargs"]["ip_adapter_masks"]
    assert mask.shape == (1, 1, r.cand.height, r.cand.width) and seen["scale"] == renderers.IP_ADAPTER_SCALE
    assert seen["kw"]["ip_adapter_image"] is ami and float(mask.mean()) == pytest.approx(0.25, abs=0.01)
    assert mask[0, 0, -1, r.cand.width // 2] == 1 and mask[0, 0, 0, 0] == 0
    r({"prompt": "a", "negative_prompt": "b", "seed": 1, "control": None})        # no reference: scale 0, no mask
    assert seen["scale"] == 0.0 and "cross_attention_kwargs" not in seen["kw"]
    with pytest.raises(ValueError):
        renderers.box_mask((0.5, 0, 0.4, 1), 10, 10)


def test_a_character_picture_must_be_the_one_that_was_picked(tmp_path, monkeypatch):
    monkeypatch.setattr(story_stills.structure, "story_path", lambda slug: tmp_path / "story.json")
    d = tmp_path / "characters"
    d.mkdir()
    Image.new("RGB", (8, 8), "red").save(d / "AMI.png")
    (d / "AMI.json").write_text(json.dumps({"sha256": hashlib.sha256((d / "AMI.png").read_bytes()).hexdigest()}))
    assert story_stills.character_picture("AMI") == d / "AMI.png"
    Image.new("RGB", (8, 8), "blue").save(d / "AMI.png")
    with pytest.raises(ValueError, match="not the picture"):
        story_stills.character_picture("AMI")


# --- the whole step on a CPU, twice --------------------------------------------------------------

def test_retakes_run_beside_the_first_round_and_compare_the_strengths(tmp_path):
    r = story_stills.smoke(tmp_path / "smoke", name="retakes", takes=story_stills.RETAKES)
    assert len(r["done_markers"]) == 14 and r["second_run"].count("done in an earlier session, skipped") == 14
    assert not [f for f in r["store_files"] if "/film/" in f or f.startswith("round-one/stills/")]
    assert len([f for f in r["store_files"] if "/retakes/stills/" in f]) == 48
    assert [(g["control"], g["strength"]) for g in r["picks"]["shots"][0]["seeds"]][:3:2] == [(None, None), ("both", 0.5)]
    record = json.loads((tmp_path / "smoke" / "data" / "outputs" / "stills_round-one_retakes.json").read_text())
    s = record["metrics"]["by_strength"]
    assert {k: v["stills"] for k, v in s.items()} == {"none": 24, "0.5": 24} and s["none"]["picked"] + s["0.5"]["picked"] == 12


def test_the_retakes_notebook_draws_stills_only():
    nb = json.loads((ROOT / "notebooks" / "stills_retakes_kaggle.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 1 and "--retakes" in code[0] and "speed_test" not in code[0] and "timeout 1h" in code[0]
    assert "print" not in code[0]


def test_first_film_step_resumes_from_the_store(tmp_path):
    r = story_stills.smoke(tmp_path / "smoke")
    assert len(r["done_markers"]) == 14                                    # 12 render steps, grade, pick
    assert r["restored_on_rerun"] > 0 and ": start" not in r["second_run"]
    assert r["second_run"].count("done in an earlier session, skipped") == 14
    assert r["checkpoint_copied"]
    stills = [f for f in r["store_files"] if "/film/stills/" in f]
    picked = [f for f in r["store_files"] if "/film/picked/" in f]
    assert len(stills) == 48 and len(picked) == 12
    base = "round-one/stills/artifacts/data/processed/stills/round-one/film/"
    for name in ("picks.json", "contact_sheet.jpg", "grades.json", "renders.json"):
        assert base + name in r["store_files"], name
    assert "round-one/stills/artifacts/data/outputs/stills_round-one_film.json" in r["store_files"]
    picks = r["picks"]
    assert len(picks["shots"]) == 12 and all(len(s["seeds"]) == 4 for s in picks["shots"])
    assert {s["shot_id"]: s["control"] for s in picks["shots"]}["S01_07"] == "depth"
    assert all(s["pick"] == f"data/processed/stills/round-one/film/picked/{s['shot_id']}.png" for s in picks["shots"])
    film = json.loads((tmp_path / "smoke" / "data" / "outputs" / "stills_round-one_film.json").read_text())
    assert film["n"] == {"shots": 12, "stills": 48} and film["seed"] == 540 and len(film["code_sha256"]) == 64
    sheet = Image.open(tmp_path / "smoke" / "data" / "processed" / "stills" / "round-one" / "film" / "contact_sheet.jpg")
    assert np.asarray(sheet).mean() > 0 and sheet.width > 1344


def test_the_shots_with_her_are_drawn_from_her_picture_inside_a_box(tmp_path):
    sheet = story_stills.with_character(story_stills.shot_sheet(), STORY, "AMI")
    assert set(sheet) == {s["id"] for s in STORY["shots"] if "AMI" in s["characters"]}
    assert [k for k, line in sheet.items() if "doll_box" not in line] == ["S01_08"]      # she is only heard in it
    for line in sheet.values():
        renderers.box_mask(line.get("doll_box", (0, 0, 1, 1)), 64, 36)
    picture = tmp_path / "AMI.png"
    Image.new("RGB", (16, 16), "red").save(picture)
    sheet |= {k: story_stills.shot_sheet()[k] for k in kaggle_shoot.WITH_AMI}
    assert "doll_box" not in sheet["S01_12"] and "smartphone" in sheet["S01_12"]["tags"]
    r = story_stills.smoke(tmp_path / "smoke", name="ami", takes=story_stills.FIXES, sheet=sheet, reference=picture)
    assert len(r["done_markers"]) == 10 and len([f for f in r["store_files"] if "/ami/stills/" in f]) == 32
    record = json.loads((tmp_path / "smoke" / "data" / "outputs" / "stills_round-one_ami.json").read_text())
    assert record["config"]["reference"] == "AMI.png"


def test_her_picked_picture_is_square_and_checked():
    path = story_stills.character_picture("AMI")
    with Image.open(path) as im:
        assert im.width == im.height and im.mode == "RGB"         # CLIP's image encoder crops to a square


def test_the_ami_notebook_draws_her_shots_only():
    nb = json.loads((ROOT / "notebooks" / "stills_ami_kaggle.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 1 and "--ami --spent-before 2.2" in code[0] and "code-ami.zip" in code[0]
    assert "timeout 1h" in code[0] and "print" not in code[0]


def test_the_ami_option_hands_over_her_shots_her_picture_and_shot_12(monkeypatch):
    from scripts import colab_run, colab_session
    seen = {}
    monkeypatch.setenv("HF_TOKEN", "not a real one")
    monkeypatch.setattr(kaggle_shoot, "install", lambda: None)
    monkeypatch.setattr(kaggle_shoot, "run_tests", lambda files: seen.update(tests=files))
    monkeypatch.setattr(colab_session, "require_gpu", lambda **kw: "a T4")
    monkeypatch.setattr(colab_run, "HubStore", lambda *a, **kw: types.SimpleNamespace(describe=lambda: "nowhere"))
    monkeypatch.setattr(story_stills, "run_story_stills", lambda store, **kw: seen.update(kw) or kw)
    kaggle_shoot.main(["--ami", "--spent-before", "2.2"])
    assert seen["name"] == "ami" and seen["takes"] == story_stills.FIXES and seen["designs"] is None
    assert sorted(seen["sheet"]) == [f"S01_{n:02d}" for n in (2, 4, 5, 6, 7, 8, 10, 12)]
    assert seen["reference"].name == "AMI.png" and seen["tests"] == kaggle_shoot.RETAKE_TESTS
    kaggle_shoot.main(["--again", "S01_05", "S01_08"])
    assert seen["name"] == "again" and seen["takes"] == tuple((None, k) for k in range(6))
    assert list(seen["sheet"]) == ["S01_05", "S01_08"] and seen["reference"].name == "AMI.png"
    kaggle_shoot.main(["--again", "S01_08"])
    assert seen["reference"] is None                               # nobody to match: no 3.4 GB adapter


def test_shots_drawn_again_get_six_pictures_each(tmp_path):
    sheet = {k: story_stills.shot_sheet()[k] for k in ("S01_05", "S01_08")}
    r = story_stills.smoke(tmp_path / "smoke", name="again", takes=tuple((None, k) for k in range(6)), sheet=sheet,
                           reference=story_stills.character_picture("AMI"))
    assert len(r["done_markers"]) == 4 and len([f for f in r["store_files"] if "/again/stills/" in f]) == 12


def test_the_again_notebook_draws_shots_5_and_8_only():
    nb = json.loads((ROOT / "notebooks" / "stills_again_kaggle.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 1 and "--again S01_05 S01_08 --spent-before 2.7" in code[0] and "code-again.zip" in code[0]
    assert "timeout 1h" in code[0] and "print" not in code[0]


def test_pickup_shots_are_drawn_without_control_images(tmp_path):
    slug = kaggle_shoot.PICKUPS
    story = json.loads((ROOT / "stories" / slug / "story.json").read_text())
    sheet, designs = story_stills.shot_sheet(slug), story_stills.shot_sheet(slug, "designs")
    assert list(sheet) == [s["id"] for s in story["shots"]] == ["S01_00", "S01_09", "S01_11B"]
    assert "one single thin red string" in sheet["S01_09"]["tags"] and "blank" in sheet["S01_11B"]["tags"]
    r = story_stills.smoke(tmp_path / "smoke", slug=slug, takes=((None, 0), (None, 1)), sheet=sheet, designs=designs,
                           control_images=False)
    assert len([f for f in r["store_files"] if "/film/stills/" in f]) == 6 and len(r["picks"]["shots"]) == 3
    assert len([f for f in r["store_files"] if "/designs/" in f and f.endswith(".png")]) == 8


def test_the_pickups_option_never_touches_the_films_own_rounds(monkeypatch):
    from scripts import colab_run, colab_session
    from scripts.shoot import colab_shoot
    seen = {}
    monkeypatch.setenv("HF_TOKEN", "not a real one")
    monkeypatch.setattr(kaggle_shoot, "install", lambda: None)
    monkeypatch.setattr(kaggle_shoot, "run_tests", lambda files: seen.update(tests=files))
    monkeypatch.setattr(colab_session, "require_gpu", lambda **kw: "a T4")
    monkeypatch.setattr(colab_run, "HubStore", lambda *a, **kw: types.SimpleNamespace(describe=lambda: "nowhere"))
    monkeypatch.setattr(story_stills, "run_story_stills", lambda store, **kw: seen.update(kw) or kw)
    kaggle_shoot.main(["--pickups", "--spent-before", "7.2"])
    assert seen["slug"] == "round-one-pickups" and len(seen["takes"]) == 6 and seen["reference"] is None
    assert sorted(seen["designs"]) == ["DESK_frame", "KENJI_boy"] and seen["tests"] == kaggle_shoot.RETAKE_TESTS
    shot = {}
    monkeypatch.setattr(colab_shoot, "chosen_lines", lambda slug: {"of": slug})
    monkeypatch.setattr(colab_shoot, "shoot", lambda store, **kw: shot.update(kw))
    kaggle_shoot.main(["--pickups", "--chosen", "--spent-before", "7.7"])
    assert shot["slug"] == "round-one-pickups" and shot["music"] is shot["effects"] is None and shot["drawn"] == {"of": "round-one-pickups"}
    kaggle_shoot.main(["--chosen"])
    assert shot["take"] == "final" and shot["drawn"] == {"of": "round-one"}


def test_the_pickups_notebook_draws_pictures_only():
    nb = json.loads((ROOT / "notebooks" / "stills_pickups_kaggle.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 1 and "--pickups --spent-before" in code[0] and "--chosen" not in code[0]
    assert "code-pickups.zip" in code[0] and "timeout 1h" in code[0] and "print" not in code[0]
