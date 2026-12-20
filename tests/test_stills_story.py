"""The first film's stills step (story_stills.py) and the two renderer changes it needs: the xinsir
ProMax folder and long prompts in chunks. CPU only, no weights: fake renderer, stand-in graders,
fake pipelines."""

import json
import types

import numpy as np
import pytest
from PIL import Image

from scripts.colab_run import LocalStore
from scripts.stills import bakeoff, renderers, story_stills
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


# --- the whole step on a CPU, twice --------------------------------------------------------------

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
