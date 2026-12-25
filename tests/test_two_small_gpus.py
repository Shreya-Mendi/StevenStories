"""The video model split over two 16 GB cards: the attention without padding gives the stock numbers, the
split covers every part of the model, and a clip that will not decode in big tiles decodes in smaller ones.

The two tests against the real diffusers classes use a tiny random model. They need diffusers, which the
Mac's .venv does not have; scripts/shoot/kaggle_shoot.py runs them on Kaggle before any GPU time is used."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from scripts import colab_session  # noqa: E402
from scripts.animate import bakeoff, two_small_gpus as two  # noqa: E402
from scripts.animate.models import VIDEO_MODELS, DiffusersVideoGenerator  # noqa: E402
from scripts.shoot import colab_shoot  # noqa: E402

HUNYUAN = VIDEO_MODELS["hunyuan15-i2v-480p-distilled"]


# --- the attention ---------------------------------------------------------------------------------

def _attention(dim=32, heads=2):
    lin = lambda: nn.Linear(dim, dim)                                          # noqa: E731
    return SimpleNamespace(heads=heads, to_q=lin(), to_k=lin(), to_v=lin(), add_q_proj=lin(), add_k_proj=lin(),
                           add_v_proj=lin(), norm_q=nn.LayerNorm(dim // heads), norm_k=nn.LayerNorm(dim // heads),
                           norm_added_q=nn.LayerNorm(dim // heads), norm_added_k=nn.LayerNorm(dim // heads),
                           to_out=[lin(), nn.Identity()], to_add_out=lin())


def _masked(attn, video, text, mask):
    """The stock way: hide padded text with a tokens x tokens mask."""
    h = lambda x: x.unflatten(2, (attn.heads, -1))                             # noqa: E731
    q = torch.cat([attn.norm_q(h(attn.to_q(video))), attn.norm_added_q(h(attn.add_q_proj(text)))], 1).transpose(1, 2)
    k = torch.cat([attn.norm_k(h(attn.to_k(video))), attn.norm_added_k(h(attn.add_k_proj(text)))], 1).transpose(1, 2)
    v = torch.cat([h(attn.to_v(video)), h(attn.add_v_proj(text))], 1).transpose(1, 2)
    real = nn.functional.pad(mask.bool(), (video.shape[1], 0), value=True)
    grid = real[:, None, None, :].expand(-1, 1, real.shape[1], -1)
    out = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=grid).transpose(1, 2).flatten(2, 3)
    n = video.shape[1]
    return attn.to_out[0](out[:, :n]), attn.to_add_out(out[:, n:])


@pytest.mark.parametrize("real_text", [(5, 3), (7, 7)])
def test_leaving_the_padding_out_matches_masking_it(real_text):
    torch.manual_seed(0)
    attn, video, text = _attention(), torch.randn(2, 20, 32), torch.randn(2, 7, 32)
    mask = torch.stack([(torch.arange(7) < n).float() for n in real_text])
    got_video, got_text = two.AttendRealTokens()(attn, video, text, attention_mask=mask)
    want_video, want_text = _masked(attn, video, text, mask)
    assert torch.allclose(got_video, want_video, atol=1e-5)
    assert torch.allclose(got_text[mask.bool()], want_text[mask.bool()], atol=1e-5)


def _tiny_transformer():
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    return diffusers.HunyuanVideo15Transformer3DModel(
        in_channels=9, out_channels=4, num_attention_heads=2, attention_head_dim=16, num_layers=4,
        num_refiner_layers=1, mlp_ratio=2.0, text_embed_dim=32, text_embed_2_dim=24, image_embed_dim=20,
        rope_axes_dim=(4, 6, 6), use_meanflow=True).eval()


def _tiny_inputs(device="cpu", dtype=torch.float32):
    torch.manual_seed(1)
    f = lambda *s: torch.randn(*s).to(device, dtype)                           # noqa: E731
    mask = lambda n, total: (torch.arange(total) < n)[None].to(device, dtype)  # noqa: E731
    return dict(hidden_states=f(1, 9, 3, 6, 8), timestep=torch.tensor([700.0]).to(device, dtype),
                timestep_r=torch.tensor([600.0]).to(device, dtype), encoder_hidden_states=f(1, 12, 32),
                encoder_attention_mask=mask(5, 12), encoder_hidden_states_2=f(1, 6, 24),
                encoder_attention_mask_2=mask(0, 6), image_embeds=f(1, 4, 20), return_dict=False)


def test_the_real_transformer_gives_the_same_video_without_the_mask():
    model = _tiny_transformer()
    with torch.no_grad():
        want = model(**_tiny_inputs())[0]
        for block in model.transformer_blocks:
            block.attn.set_processor(two.AttendRealTokens())
        got = model(**_tiny_inputs())[0]
    assert torch.isfinite(want).all() and torch.allclose(got, want, atol=1e-4)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_split_over_two_cards_in_fp16_matches_one_cpu(tmp_path):
    diffusers = pytest.importorskip("diffusers")
    model = _tiny_transformer()
    with torch.no_grad():
        want = model(**_tiny_inputs())[0]
    model.save_pretrained(tmp_path)
    parts = two.device_map([n for n, _ in model.named_children()], len(model.transformer_blocks))
    split = diffusers.HunyuanVideo15Transformer3DModel.from_pretrained(tmp_path, torch_dtype=torch.float16,
                                                                       device_map=parts)
    for block in split.transformer_blocks:
        block.attn.set_processor(two.AttendRealTokens())
    split.register_forward_hook(two.check_finite)
    first = two.split_blocks(len(split.transformer_blocks))
    with torch.no_grad():
        got = split(**_tiny_inputs("cuda:0", torch.float16))[0]
        for b in split.transformer_blocks[:first]:       # step aside for the decoder and come back
            b.to("cpu")
        for b in split.transformer_blocks[:first]:
            b.to("cuda:0")
        again = split(**_tiny_inputs("cuda:0", torch.float16))[0]
    assert {p.device.index for p in split.parameters()} == {0, 1}
    assert torch.allclose(got.float().cpu(), want, atol=2e-2, rtol=2e-2)
    assert torch.allclose(got.float(), again.float(), atol=1e-3)       # the blocks came back whole


# --- the split -------------------------------------------------------------------------------------

def test_every_part_has_a_card_and_the_first_one_leaves_room_for_the_decoder():
    children = ["x_embedder", "image_embedder", "context_embedder", "context_embedder_2", "time_embed",
                "cond_type_embed", "rope", "transformer_blocks", "norm_out", "proj_out"]
    parts = two.device_map(children, 54)
    blocks = [parts[f"transformer_blocks.{i}"] for i in range(54)]
    assert blocks == sorted(blocks) and blocks.count(0) == 23 and blocks.count(1) == 31
    assert parts["x_embedder"] == 0 and parts["norm_out"] == parts["proj_out"] == 1
    assert "transformer_blocks" not in parts and len(parts) == 54 + len(children) - 1
    assert two.split_blocks(2) == 1
    with pytest.raises(ValueError):
        two.split_blocks(1)


def test_an_overflow_stops_the_clip_at_that_step():
    two.check_finite(None, None, (torch.zeros(2),))
    for bad in (float("nan"), float("inf")):
        with pytest.raises(two.BrokenNumbers):
            two.check_finite(None, None, (torch.tensor([0.0, bad]),))


# --- decoding --------------------------------------------------------------------------------------

class _Vae:
    device, dtype = torch.device("cpu"), torch.float32
    config = SimpleNamespace(scaling_factor=2.0, spatial_compression_ratio=16)

    def __init__(self, fits):
        self.fits, self.tried, self.tile = fits, [], None

    def enable_tiling(self, **kw):
        assert kw["tile_latent_min_height"] * 16 == kw["tile_sample_min_height"]
        self.tile = kw["tile_sample_min_height"]

    def decode(self, z, return_dict):
        self.tried.append(self.tile)
        if self.tile > self.fits:
            raise RuntimeError("CUDA out of memory")
        return (z,)


class _Block:
    def __init__(self):
        self.moves = []

    def to(self, where):
        self.moves.append(where)


def _generator(vae, blocks):
    pipe = SimpleNamespace(vae=vae, transformer=SimpleNamespace(transformer_blocks=blocks),
                           video_processor=SimpleNamespace(postprocess_video=lambda v, output_type: v.numpy()))
    return two.TwoCardGenerator(HUNYUAN, pipe, {}, first_blocks=2, log=lambda m: None)


def test_decoding_falls_back_to_smaller_tiles_and_puts_the_blocks_back():
    vae, blocks = _Vae(fits=128), [_Block() for _ in range(3)]
    out = _generator(vae, blocks).decode(torch.ones(1, 2))
    assert vae.tried == [256, 192, 128] and np.allclose(out, 0.5)
    assert vae.tile == 256                               # reset for the next clip's first frame
    assert [b.moves for b in blocks] == [["cpu", "cuda:0"], ["cpu", "cuda:0"], []]


def test_a_decoder_overflow_is_an_error_not_a_black_clip():
    blocks = [_Block() for _ in range(3)]
    with pytest.raises(two.BrokenNumbers, match="VAE"):
        _generator(_Vae(fits=256), blocks).decode(torch.tensor([[1.0, float("nan")]]))
    assert blocks[0].moves == ["cpu", "cuda:0"]


def test_a_clip_that_never_decodes_says_so_and_still_puts_the_blocks_back():
    blocks = [_Block() for _ in range(3)]
    with pytest.raises(RuntimeError, match="out of memory decoding"):
        _generator(_Vae(fits=0), blocks).decode(torch.ones(1, 2))
    assert blocks[0].moves == ["cpu", "cuda:0"]


# --- how the shoot picks it ------------------------------------------------------------------------

def test_small_cards_get_the_split_and_big_cards_keep_their_plans():
    assert colab_shoot.memory_plans(HUNYUAN, 15.8) == ("two_gpus",)
    assert colab_shoot.memory_plans(HUNYUAN, 23.7) == colab_shoot.memory_plans(HUNYUAN, None) == ("model", "sequential")


def test_the_loader_hands_over_every_prompt_only_for_the_split(monkeypatch):
    seen = []
    load = lambda key, moves, memory_plan=None, **kw: seen.append((memory_plan, kw)) or object()   # noqa: E731
    colab_shoot.OnceLoader(load, "two_gpus", prompts=["a", "b"])("m", set())
    colab_shoot.OnceLoader(load, "model", prompts=["a", "b"])("m", set())
    assert seen == [("two_gpus", {"prompts": ["a", "b"]}), ("model", {})]
    monkeypatch.setattr(two.TwoCardGenerator, "load", classmethod(lambda cls, spec, prompts: (spec.key, prompts)))
    assert bakeoff.default_generator_loader(HUNYUAN.key, set(), "two_gpus", ["a"]) == (HUNYUAN.key, ["a"])


def test_an_unknown_prompt_is_refused_by_name():
    with pytest.raises(KeyError, match="not encoded"):
        _generator(_Vae(256), []).generate(None, "a prompt nobody encoded", "static", 0)


def _cards(monkeypatch, *sizes):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(sizes))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "Tesla T4")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i=0: SimpleNamespace(total_memory=sizes[i]))


def test_two_t4s_pass_the_gpu_check_and_one_does_not(monkeypatch):
    _cards(monkeypatch, 15.8e9, 15.8e9)
    assert colab_session.require_gpu(min_gb=22, pair_gb=14) == "2x Tesla T4, 15.8 GB each"
    with pytest.raises(RuntimeError):
        colab_session.require_gpu(min_gb=22)             # Colab's check is unchanged
    _cards(monkeypatch, 15.8e9)
    with pytest.raises(RuntimeError):
        colab_session.require_gpu(min_gb=22, pair_gb=14)


def test_kaggle_run_counts_hours_and_never_starts_without_the_secret(monkeypatch):
    from scripts.shoot import kaggle_shoot
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(kaggle_shoot, "install", lambda: pytest.fail("installed before checking the secret"))
    with pytest.raises(SystemExit, match="HF_TOKEN"):
        kaggle_shoot.main(["--stop-after", "speed_test"])
    assert kaggle_shoot.CAP_HOURS == 10 and "uv" in kaggle_shoot.packages()
    b = colab_shoot.Budget(10, 1.0, start=0.0, clock=lambda: 3600.0, spent_before=8.5, unit="GPU hours")
    with pytest.raises(colab_shoot.BudgetStop, match="GPU hours"):
        b.check("clips", 45.0, log=lambda m: None)


def test_the_plan_cannot_be_loaded_without_the_prompts():
    pytest.importorskip("diffusers")
    with pytest.raises(ValueError, match="needs the prompts"):
        DiffusersVideoGenerator.load(HUNYUAN, memory_plan="two_gpus")
