"""Track C stills: frozen eval set, prompt compiler, model registry, metrics and the bake-off loop.

Expected outputs are written before running. Nothing here needs torch or model weights: the bake-off
and grading loops run with fake renderers, embedders and graders. The one diffusers check is skipped
unless diffusers is installed (Colab).
"""

import copy
import json
import re
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.stills import bakeoff, evaluate_bakeoff, graders
from scripts.stills.models import MODELS, get_model, models_for_style
from scripts.stills.prompts import (
    ANGLE_PHRASE, ANIMAGINE_NEGATIVE, ANIMAGINE_QUALITY, STYLES, TIERS, animagine_tags, build_prompt,
    cinematic_prompt, naive_prompt,
)
from scripts.stills.shot_list import (
    CAMERA_MOVES, COARSE, GRAMMAR, LENSES, ANGLES, LTX2_LORA_MOVES, SCALES, SHOT_FIELDS, load_story,
    recurring_cast, shots_by_id,
)
from src.almighty import runlog

STORY = load_story()
SHOTS = STORY["shots"]
BY_ID = shots_by_id(STORY)
ROOT = Path(__file__).resolve().parents[1]


# --- the frozen eval set ----------------------------------------------------------------------

def test_eval_set_schema():
    assert STORY["version"] == "1.0"
    assert STORY["frozen_date"] == "2026-10-15"
    assert len(STORY["description"]) > 100
    assert len(SHOTS) == 50
    assert len(STORY["scenes"]) == 10
    assert len(BY_ID) == 50                                   # ids unique
    assert Counter(s["scene_id"] for s in SHOTS) == {f"S{i:02d}": 5 for i in range(1, 11)}
    scenes = {sc["scene_id"]: sc for sc in STORY["scenes"]}
    for s in SHOTS:
        assert set(s) == set(SHOT_FIELDS), s["id"]
        assert re.fullmatch(r"S\d{2}_0[1-5]", s["id"]) and s["id"].startswith(s["scene_id"])
        assert s["scale"] in SCALES and s["coarse"] == COARSE[s["scale"]]
        assert s["angle"] in ANGLES and s["lens"] in LENSES and s["camera_move"] in CAMERA_MOVES
        assert s["grammar"] in GRAMMAR
        assert (s["int_ext"], s["time_of_day"]) == (scenes[s["scene_id"]]["int_ext"],
                                                    scenes[s["scene_id"]]["time_of_day"])
        assert all(c in STORY["characters"] for c in s["characters"])
        assert all(s[k].strip() for k in ("beat", "lighting", "composition", "mood"))
        # one sentence of story action ("Dr." is not a sentence end)
        assert s["beat"].endswith(".") and len(re.split(r"(?<!Dr)\.\s", s["beat"])) == 1, s["id"]


def test_eval_set_balance():
    assert Counter(s["scale"] for s in SHOTS) == {k: 10 for k in SCALES}
    moves = Counter(s["camera_move"] for s in SHOTS)
    assert set(moves) == set(CAMERA_MOVES)
    assert min(moves.values()) >= 2
    assert {s["int_ext"] for s in SHOTS} == {"INT", "EXT"}
    assert {s["time_of_day"] for s in SHOTS} == {"DAY", "NIGHT"}
    assert LTX2_LORA_MOVES == ("static", "dolly_in", "dolly_out", "dolly_left", "dolly_right",
                               "jib_up", "jib_down")


def test_eval_set_follows_film_grammar():
    for sc in STORY["scenes"]:
        first = BY_ID[f"{sc['scene_id']}_01"]
        assert first["grammar"] == "establishing" and first["coarse"] == "wide", sc["scene_id"]
    by_grammar = {}
    for s in SHOTS:
        by_grammar.setdefault(s["grammar"], []).append(s)
    assert any(s["coarse"] == "close" for s in by_grammar["clue"])
    assert by_grammar["red_herring"]
    assert any(s["scale"] == "CS" and s["characters"] for s in by_grammar["reveal"])
    shot, rev = by_grammar["interrogation_shot"][0], by_grammar["interrogation_reverse"][0]
    assert shot["scene_id"] == rev["scene_id"] and shot["scale"] == rev["scale"]
    assert set(shot["characters"]) == set(rev["characters"]) and len(shot["characters"]) == 2
    assert "over-the-shoulder" in shot["composition"] and "over-the-shoulder" in rev["composition"]


def test_recurring_cast_supports_consistency():
    cast = recurring_cast(STORY)
    assert 3 <= len(cast) <= 4
    descriptions = [STORY["characters"][c]["description"] for c in cast]
    assert len(set(descriptions)) == len(cast) and all(len(d) > 40 for d in descriptions)
    for c in cast:
        assert STORY["characters"][c]["anime_tags"]
        qualifying = [s for s in SHOTS if c in s["characters"] and s["scale"] in graders.CONSISTENCY_SCALES]
        assert len(qualifying) >= 4, c
        assert len({s["scene_id"] for s in SHOTS if c in s["characters"]}) >= 2, c


def test_beats_hold_no_camera_words():
    camera = re.compile(r"\b(close-?up|shot|camera|angle|lens|dolly|pan|tilt|zoom|frame[ds]?|wide|"
                        r"establishing|jib|crane|pov|overhead)\b", re.I)
    for s in SHOTS:
        assert not camera.search(s["beat"]), (s["id"], s["beat"])


def test_video_subset_spans_scales_and_moves():
    sub = STORY["video_subset"]
    assert len(sub) == 20 and len(set(sub)) == 20
    assert all(i in BY_ID for i in sub)
    assert {BY_ID[i]["scale"] for i in sub} == set(SCALES)
    assert {BY_ID[i]["camera_move"] for i in sub} == set(CAMERA_MOVES)


# --- prompt compiler --------------------------------------------------------------------------

def test_prompts_are_deterministic():
    fresh = copy.deepcopy(STORY)
    for s in SHOTS:
        for style in STYLES:
            for tier in TIERS:
                a = build_prompt(s, style, tier, "natural", True, STORY)
                assert a == build_prompt(s, style, tier, "natural", True, STORY)
                assert a == build_prompt(copy.deepcopy(s), style, tier, "natural", True, fresh)
        assert animagine_tags(s, STORY) == animagine_tags(s, fresh)


def test_cinematic_has_lens_angle_lighting_and_naive_does_not():
    for s in SHOTS:
        for style in STYLES:
            cine, naive = cinematic_prompt(s, style, STORY), naive_prompt(s, style, STORY)
            for needle in (s["lens"], ANGLE_PHRASE[s["angle"]], s["lighting"]):
                assert needle in cine, (s["id"], style, needle)
                assert needle not in naive, (s["id"], style, needle)
            assert s["beat"] in naive and s["beat"] in cine
            for c in s["characters"]:
                assert STORY["characters"][c]["name"] in naive
    assert naive_prompt(BY_ID["S01_02"], "live_action", STORY) == (
        "A photo of: Juno Park stands at the ferry office window, wiping the fogged glass to watch the "
        "tower. Characters: Juno Park.")
    assert naive_prompt(BY_ID["S01_03"], "anime", STORY) == (
        "An anime image of: The ferry office wall clock ticks over to eleven forty.")


def test_cinematic_describes_only_characters_in_frame():
    p = cinematic_prompt(BY_ID["S04_04"], "live_action", STORY)       # Theo alone
    assert STORY["characters"]["THEO"]["description"] in p
    assert STORY["characters"]["MARA"]["description"] not in p
    assert p.startswith("Cinematic live-action film still")
    a = cinematic_prompt(BY_ID["S04_04"], "anime", STORY)
    assert a.startswith("Anime film still, anime style, cel shading")
    assert "85mm lens perspective" in a and "shot on an 85mm lens" in p


def test_animagine_tag_order():
    def tags(shot_id):
        return animagine_tags(BY_ID[shot_id], STORY).split(", ")

    assert tags("S04_02")[:4] == ["1girl", "1boy", "original", "safe"]      # Theo + Mara
    assert tags("S03_01")[:3] == ["2girls", "original", "safe"]             # Mara + Juno
    assert tags("S01_03")[:3] == ["no humans", "original", "safe"]          # the clock
    t = tags("S04_02")
    assert "upper body" in t and "red hair" in t and "yellow coat" in t and "indoors" in t
    names = [c["name"].split()[0] for c in STORY["characters"].values()]
    for s in SHOTS:
        p = animagine_tags(s, STORY)
        assert p.endswith(", " + ANIMAGINE_QUALITY)
        assert "." not in p                                                 # tags, not sentences
        assert not any(re.search(rf"\b{n}\b", p) for n in names), (s["id"], p)
        parts = p.split(", ")
        assert len(parts) == len(set(parts))                                # no duplicate tags


def test_negative_prompts_follow_the_model():
    s = BY_ID["S02_03"]
    flux, anim = get_model("flux2_klein_9b"), get_model("animagine_xl_4")
    assert build_prompt(s, "live_action", "cinematic", flux.prompt_format, flux.uses_negative_prompt,
                        STORY)["negative_prompt"] is None
    negs = {build_prompt(s, "anime", t, anim.prompt_format, anim.uses_negative_prompt, STORY)["negative_prompt"]
            for t in TIERS}
    assert negs == {ANIMAGINE_NEGATIVE}                                     # same for both tiers
    with pytest.raises(ValueError):
        build_prompt(s, "live_action", "cinematic", "tags", True, STORY)


# --- model registry ---------------------------------------------------------------------------

def test_registry_is_complete():
    assert set(MODELS) == {"flux2_klein_9b", "qwen_image_2_1", "z_image_turbo", "animagine_xl_4"}
    expected = {
        "flux2_klein_9b": ("black-forest-labs/FLUX.2-klein-9B", "Flux2KleinPipeline", 4),
        "qwen_image_2_1": ("Qwen/Qwen-Image-2.1", "QwenImage21Pipeline", 40),
        "z_image_turbo": ("Tongyi-MAI/Z-Image-Turbo", "ZImagePipeline", 9),
        "animagine_xl_4": ("cagliostrolab/animagine-xl-4.0", "StableDiffusionXLPipeline", 28),
    }
    for key, (repo, cls, steps) in expected.items():
        m = MODELS[key]
        assert (m.repo_id, m.pipeline_class, m.steps) == (repo, cls, steps)
        assert m.card_url == f"https://huggingface.co/{repo}"
        assert m.license and m.vram and m.install
        assert m.dtype in ("bfloat16", "float16")
        assert m.placement in ("cuda", "model_cpu_offload", "group_offload")
        assert m.width % 16 == 0 and m.height % 16 == 0
        assert m.prompt_format in ("natural", "tags")
    assert MODELS["flux2_klein_9b"].guidance == {"guidance_scale": 1.0}
    assert MODELS["z_image_turbo"].guidance == {"guidance_scale": 0.0}
    assert MODELS["animagine_xl_4"].guidance == {"guidance_scale": 5.0}
    assert MODELS["qwen_image_2_1"].max_reference_images == 10
    assert MODELS["animagine_xl_4"].styles == ("anime",)
    assert [m.key for m in MODELS.values() if m.prompt_format == "tags"] == ["animagine_xl_4"]
    assert len(models_for_style("live_action")) == 3 and len(models_for_style("anime")) == 4
    assert MODELS["qwen_image_2_1"].unverified                              # CFG not on its card


def test_registry_pipeline_classes_exist_in_installed_diffusers():
    diffusers = pytest.importorskip("diffusers")
    for m in MODELS.values():
        assert hasattr(diffusers, m.pipeline_class), m.pipeline_class
        if m.scheduler:
            assert hasattr(diffusers, m.scheduler)


# --- metrics ----------------------------------------------------------------------------------

def _shot(i, scene, scale, chars):
    return {"id": i, "scene_id": scene, "scale": scale, "characters": chars}


def test_consistency_metric_on_synthetic_embeddings():
    shots = [_shot("a", "S1", "MS", ["A"]), _shot("b", "S1", "CS", ["A"]), _shot("c", "S2", "FS", ["A", "B"]),
             _shot("d", "S3", "MS", ["B"]), _shot("e", "S3", "ECS", ["A"]), _shot("f", "S4", "MS", ["C"])]
    emb = {"a": np.array([1.0, 0.0]), "b": np.array([3.0, 0.0]),            # same direction, any norm
           "c": np.array([0.5, np.sqrt(3) / 2]),                           # 60 degrees from a and b
           "d": np.array([-0.5, -np.sqrt(3) / 2]),                         # opposite c: cos -1 -> 0
           "e": np.array([0.0, 1.0]), "f": np.array([1.0, 1.0])}
    out = graders.character_consistency(emb, shots, ["A", "B", "C"])
    # A: pairs (a,b)=1, (a,c)=.5, (b,c)=.5 -> 2/3; the ECS shot e is left out
    assert out["A"]["n_shots"] == 3 and out["A"]["n_pairs"] == 3
    assert out["A"]["score"] == pytest.approx(200 / 3)
    assert out["B"]["score"] == pytest.approx(0.0)
    assert out["C"] == {"score": None, "n_shots": 1, "n_pairs": 0}
    assert graders.mean_pairwise_similarity(np.array([[2.0, 0.0], [5.0, 0.0]])) == pytest.approx(100.0)
    # unrelated pairs: different scene and no shared character: (a,d) -.5->0, (b,d) 0, (a,f), (b,f),
    # (c,f), (d,f). cos(a,f)=cos(b,f)=cos(c,f)... computed below
    f = graders.l2_normalize(emb["f"])
    expected = [0.0, 0.0, f[0], f[0], max(float(graders.l2_normalize(emb["c"]) @ f), 0), 0.0]
    assert graders.unrelated_pair_similarity(emb, shots) == pytest.approx(100 * np.mean(expected))


def test_clip_score_math():
    s = graders.clip_scores(np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
                            np.array([[0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]]))
    assert s == pytest.approx([0.0, 100 / np.sqrt(2), 0.0])


def test_scale_accuracy_and_label_normalizing():
    acc = graders.scale_accuracy(["LS", "CS", "MS", None], ["LS", "ECS", "FS", "MS"])
    assert acc == {"n": 4, "acc_5class": 0.25, "acc_coarse": 0.5, "unparsed": 1}
    assert graders.normalize_scale(" ls ") == "LS"
    assert graders.normalize_scale({"scale": "CS", "confidence": 0.9}) == "CS"
    assert graders.normalize_scale("close-up") is None


def test_grade_scale_dispatches_lazily(monkeypatch):
    fake = types.ModuleType("scripts.shotcheck.vlm_reference")
    fake.grade_scale = lambda paths: ["ls", {"scale": "CS"}, "banana"][:len(paths)]
    monkeypatch.setitem(sys.modules, "scripts.shotcheck.vlm_reference", fake)
    assert graders.grade_scale(["a.png", "b.png", "c.png"]) == ["LS", "CS", None]
    with pytest.raises(ValueError):
        graders.grade_scale(["a.png", "b.png", "c.png", "d.png"])
    with pytest.raises(NotImplementedError):
        graders.grade_scale(["a.png"], grader="shotcheck")
    with pytest.raises(KeyError):
        graders.grade_scale(["a.png"], grader="nope")


# --- bake-off loop with a fake renderer -------------------------------------------------------

class FakeRenderer:
    def __init__(self):
        self.calls = []

    def __call__(self, prompt, negative_prompt, seed):
        self.calls.append((prompt, negative_prompt, seed))
        return Image.new("RGB", (16, 9), (seed % 256, 0, 0))


def _factory(made):
    def factory(model, device="cuda", placement=None):
        made.append(FakeRenderer())
        return made[-1]
    return factory


IDS = ["S01_01", "S04_02", "S04_04"]


def test_seed_is_fixed_per_shot():
    assert bakeoff.seed_for("S01_01") == bakeoff.seed_for("S01_01")
    assert bakeoff.seed_for("S01_01") != bakeoff.seed_for("S01_02")
    assert 0 <= bakeoff.seed_for("S10_05") < 2**31 - 1


def test_accepted_kwargs_drops_what_the_pipeline_lacks():
    def pipe(prompt, num_inference_steps=1, guidance_scale=1.0):
        pass

    def open_pipe(prompt, **kwargs):
        pass

    kw = {"prompt": "x", "num_inference_steps": 4, "true_cfg_scale": 4.0, "negative_prompt": "y"}
    kept, dropped = bakeoff.accepted_kwargs(pipe, kw)
    assert kept == {"prompt": "x", "num_inference_steps": 4}
    assert dropped == ["negative_prompt", "true_cfg_scale"]
    assert bakeoff.accepted_kwargs(open_pipe, kw) == (kw, [])


def test_bakeoff_is_resumable_with_a_fake_pipeline(tmp_path):
    made, quiet = [], (lambda *a: None)
    out = bakeoff.run_bakeoff("z_image_turbo", tmp_path, shot_ids=IDS, renderer_factory=_factory(made),
                              log=quiet)
    assert out == {"planned": 12, "rendered": 12, "already_done": 0}      # 3 shots x 2 styles x 2 tiers
    model_dir = tmp_path / "z_image_turbo"
    assert len(list(model_dir.glob("*/*/*.png"))) == 12
    assert (model_dir / "live_action" / "cinematic" / "S04_02.png").exists()
    timings = json.loads((model_dir / "timings.json").read_text())
    assert len(timings["images"]) == 12 and len(timings["runs"]) == 1
    assert sum(r["warmup"] for r in timings["images"].values()) == 1
    assert all(r["seed"] == bakeoff.seed_for(r["shot_id"]) for r in timings["images"].values())
    calls = made[0].calls
    assert len({seed for _, _, seed in calls}) == 3                         # one seed per shot
    assert all(neg is None for _, neg, _ in calls)                          # Z-Image Turbo: CFG off

    out = bakeoff.run_bakeoff("z_image_turbo", tmp_path, shot_ids=IDS, renderer_factory=_factory(made),
                              log=quiet)
    assert out == {"planned": 12, "rendered": 0, "already_done": 12}
    assert len(made) == 1                                                   # model never reloaded

    (model_dir / "anime" / "naive" / "S04_04.png").unlink()
    out = bakeoff.run_bakeoff("z_image_turbo", tmp_path, shot_ids=IDS, renderer_factory=_factory(made),
                              log=quiet)
    assert out == {"planned": 12, "rendered": 1, "already_done": 11}
    timings = json.loads((model_dir / "timings.json").read_text())
    assert len(timings["images"]) == 12 and len(timings["runs"]) == 2
    assert not list(model_dir.glob("**/*.tmp*"))                           # no temp files left


def test_bakeoff_limit_and_style_filter(tmp_path):
    made, quiet = [], (lambda *a: None)
    out = bakeoff.run_bakeoff("animagine_xl_4", tmp_path, shot_ids=IDS, limit=2,
                              renderer_factory=_factory(made), log=quiet)
    assert out == {"planned": 6, "rendered": 2, "already_done": 0}         # anime only
    out = bakeoff.run_bakeoff("animagine_xl_4", tmp_path, shot_ids=IDS, renderer_factory=_factory(made),
                              log=quiet)
    assert out == {"planned": 6, "rendered": 4, "already_done": 2}
    assert not (tmp_path / "animagine_xl_4" / "live_action").exists()
    assert {neg for r in made for _, neg, _ in r.calls} == {ANIMAGINE_NEGATIVE}


# --- grading and the summary table, with fakes ------------------------------------------------

class FakeEmbedder:
    model_id = "fake-clip"

    def __init__(self):
        self.image_calls = 0

    def images(self, paths):
        self.image_calls += 1
        return np.tile([1.0, 0.0, 0.0], (len(paths), 1))

    def texts(self, texts):
        return np.tile([1.0, 0.0, 0.0], (len(texts), 1))


def test_grade_and_summarize_with_fakes(tmp_path):
    bakeoff.run_bakeoff("z_image_turbo", tmp_path, shot_ids=IDS, renderer_factory=_factory([]),
                        log=lambda *a: None)
    emb = FakeEmbedder()
    seen = []

    def fake_scale(paths, grader):
        seen.append(grader)
        return ["LS"] * len(paths)

    model_dir = tmp_path / "z_image_turbo"
    quiet = lambda *a: None                                                 # noqa: E731
    # CLIP only, before the scale grader exists
    g = evaluate_bakeoff.grade_model_dir(model_dir, STORY, grader=None, embedder=emb,
                                         scale_fn=fake_scale, log=quiet)
    assert len(g["images"]) == 12 and seen == [] and emb.image_calls == 1
    assert evaluate_bakeoff.summarize(tmp_path, STORY)[0]["scale_acc_5class"] is None
    # scale later: no re-embedding
    g = evaluate_bakeoff.grade_model_dir(model_dir, STORY, embedder=emb, scale_fn=fake_scale, log=quiet)
    assert seen == ["vlm_reference"] and emb.image_calls == 1
    evaluate_bakeoff.grade_model_dir(model_dir, STORY, embedder=emb, scale_fn=fake_scale, log=quiet)
    assert seen == ["vlm_reference"] and emb.image_calls == 1              # nothing graded twice

    rows = evaluate_bakeoff.summarize(tmp_path, STORY)
    assert [(r["style"], r["tier"]) for r in rows] == [("anime", "cinematic"), ("anime", "naive"),
                                                       ("live_action", "cinematic"), ("live_action", "naive")]
    for r in rows:
        # gold: S01_01 LS, S04_02 MS, S04_04 CS; every prediction is LS
        assert r["n_scale_graded"] == 3 and r["n_clip_graded"] == 3 and r["complete"] is False
        assert r["scale_grader"] == "vlm_reference"
        assert r["scale_acc_5class"] == pytest.approx(1 / 3)
        assert r["scale_acc_coarse"] == pytest.approx(1 / 3)
        assert r["clip_score_beat"] == pytest.approx(100.0)
        # Theo is in S04_02 (MS) and S04_04 (CS): one pair, identical embeddings. Mara has one shot.
        assert r["consistency_by_character"]["THEO"] == pytest.approx(100.0)
        assert r["consistency_by_character"]["MARA"] is None
        assert r["consistency"] == pytest.approx(100.0)
    warm = [r for r in rows if (r["style"], r["tier"]) == ("live_action", "naive")][0]
    assert warm["n_timed"] == 2                                             # warm-up render left out


def test_evaluation_code_files_hash():
    assert len(runlog.code_hash(evaluate_bakeoff.CODE_FILES)) == 64


# --- notebook holds no model code -------------------------------------------------------------

def test_notebook_calls_scripts_and_holds_no_model_code():
    nb = json.loads((ROOT / "notebooks" / "stills_bakeoff.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "/content/drive/MyDrive/almighty-steven" in code
    assert "run_bakeoff(" in code and "grade_model_dir(" in code and "summarize(" in code
    for banned in ("from_pretrained", "import diffusers", "def ", "class ", "torch.Generator"):
        assert banned not in code, banned
