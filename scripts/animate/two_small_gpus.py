"""
HunyuanVideo-1.5 on two 16 GB cards (Kaggle's free pair of T4s), for the shoot.

The model does not fit one T4: transformer 16.7 GB, text encoder 14.1 GB (Hugging Face API). Offloading
to CPU memory does not work either, because the 34.6 GB of weights are more than Kaggle's 31 GB of RAM.
So it runs in three acts, each using both cards for one thing:

  1. every prompt is encoded first (text encoder alone on the second card), then the encoder is dropped
  2. the transformer is split down the middle, 54 blocks over two cards (model parallelism: the cards
     take turns, so this buys memory, not speed). Nothing is quantized.
  3. the blocks on the first card step aside to CPU memory while the VAE turns latents into frames

Two things a T4 cannot do that the stock pipeline assumes (both read in the source, 2026-12-24):
  - bf16 attention. PyTorch's memory-efficient attention takes only fp16 and fp32 on cards older than
    Ampere (sdp_utils.cpp, less_than_sm80_mem_efficient_dtypes) and flash attention needs Ampere, so
    bf16 falls back to the math kernel, whose memory grows with tokens squared. Everything runs in fp16
    here. Tencent's own pipeline runs the VAE and both encoders in fp16 and the transformer in bf16; the
    diffusers example and ComfyUI run this transformer in fp16 too. fp16 can overflow where bf16
    cannot, so every step is checked for non-finite numbers and stops the clip at once.
  - the padding mask. The stock attention builds a tokens x tokens mask to hide the text padding. A
    5 s clip is ~50,000 tokens, so ~2.5 GB per copy, several copies. AttendRealTokens leaves the padding
    out of the attention instead: real tokens never saw padding, so their result is the same.
"""

from __future__ import annotations

import gc

import numpy as np

from scripts.animate.camera_moves import normalize_move
from scripts.animate.clips import to_uint8_frames
from scripts.animate.models import DiffusersVideoGenerator, VideoModel, fit_image, output_size

FIRST, SECOND = 0, 1
# The first card also holds the VAE (2.5 GB) and the image encoder (0.9 GB), so it takes fewer blocks.
FIRST_CARD_SHARE = 0.43
# Decoder tile sizes in pixels, tried in order when one runs out of memory. 256 is the pipeline's own;
# each must be a multiple of 64, so that a tile and its 25% overlap are whole latent cells (16 px).
DECODE_TILES = (256, 192, 128)


class AttendRealTokens:
    """HunyuanVideo-1.5's joint attention (video and text tokens attend to each other) without the padding.

    Adapted from diffusers' HunyuanVideo15AttnProcessor2_0 (v0.43.0, Apache-2.0,
    transformer_hunyuan_video15.py): same projections, normalization and rotary embedding. The change is
    step 5: padded text tokens are dropped before the attention and come back as zeros, instead of being
    hidden by a tokens x tokens mask. Zeros are safe because nothing ever reads a padded token.
    """

    _attention_backend = None
    _parallel_config = None

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 image_rotary_emb=None):
        import torch
        from torch.nn import functional as F

        def heads(x):
            return x.unflatten(2, (attn.heads, -1))

        # 1 to 3. projections, query and key normalization, rotary position on the video tokens
        query = attn.norm_q(heads(attn.to_q(hidden_states)))
        key = attn.norm_k(heads(attn.to_k(hidden_states)))
        value = heads(attn.to_v(hidden_states))
        if image_rotary_emb is not None:
            query = self._rotate(query, image_rotary_emb)
            key = self._rotate(key, image_rotary_emb)

        # 4. the text tokens, after the video tokens
        n_text = 0
        if encoder_hidden_states is not None:
            n_text = encoder_hidden_states.shape[1]
            text_q, text_k = heads(attn.add_q_proj(encoder_hidden_states)), heads(attn.add_k_proj(encoder_hidden_states))
            text_v = heads(attn.add_v_proj(encoder_hidden_states))
            if attn.norm_added_q is not None:
                text_q = attn.norm_added_q(text_q)
            if attn.norm_added_k is not None:
                text_k = attn.norm_added_k(text_k)
            query = torch.cat([query, text_q], dim=1)
            key = torch.cat([key, text_k], dim=1)
            value = torch.cat([value, text_v], dim=1)

        # 5. attention over the real tokens only
        batch, tokens = query.shape[:2]
        query, key, value = (x.transpose(1, 2) for x in (query, key.to(query.dtype), value.to(query.dtype)))
        if attention_mask is None:
            real = torch.ones(batch, tokens, dtype=torch.bool, device=query.device)
        else:
            real = F.pad(attention_mask.bool(), (tokens - attention_mask.shape[1], 0), value=True)
        if bool(real.all()):
            out = F.scaled_dot_product_attention(query, key, value)
        else:
            out = torch.zeros_like(query)
            for i in range(batch):
                keep = real[i].nonzero(as_tuple=True)[0]
                out[i, :, keep] = F.scaled_dot_product_attention(
                    query[i : i + 1, :, keep], key[i : i + 1, :, keep], value[i : i + 1, :, keep])[0]
        out = out.transpose(1, 2).flatten(2, 3)

        # 6. output projections
        if encoder_hidden_states is None:
            return out, None
        video, text = out[:, : tokens - n_text], out[:, tokens - n_text :]
        if getattr(attn, "to_out", None) is not None:
            video = attn.to_out[1](attn.to_out[0](video))
        if getattr(attn, "to_add_out", None) is not None:
            text = attn.to_add_out(text)
        return video, text

    @staticmethod
    def _rotate(x, freqs):
        from diffusers.models.embeddings import apply_rotary_emb
        return apply_rotary_emb(x, freqs, sequence_dim=1)


class BrokenNumbers(RuntimeError):
    """The model produced NaN or infinity (fp16 overflow), so the clip would come out black."""


def split_blocks(n_blocks: int, share: float = FIRST_CARD_SHARE) -> int:
    """How many transformer blocks the first card holds. The rest go on the second."""
    if n_blocks < 2:
        raise ValueError(f"cannot split {n_blocks} block(s) over two cards")
    return min(max(round(n_blocks * share), 1), n_blocks - 1)


def device_map(children: list[str], n_blocks: int) -> dict[str, int]:
    """Which card each part of the transformer lives on: embedders and the first blocks on the first card,
    the remaining blocks and the output projection on the second."""
    first = split_blocks(n_blocks)
    out = {name: SECOND if name in ("norm_out", "proj_out") else FIRST
           for name in children if name != "transformer_blocks"}
    out.update({f"transformer_blocks.{i}": FIRST if i < first else SECOND for i in range(n_blocks)})
    return out


def check_finite(_module, _args, output):
    """Forward hook on the transformer: stop on the first broken step, not after twelve of them."""
    import torch
    x = output[0] if isinstance(output, tuple) else getattr(output, "sample", output)
    if not bool(torch.isfinite(x).all()):
        raise BrokenNumbers("the video model produced non-finite numbers in fp16; the clip would be black")


def _free() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode_prompts(repo: str, prompts: list[str], pipeline_class, log=print) -> dict[str, dict]:
    """Every prompt's embeddings, on the CPU: {prompt: {prompt_embeds, ..._mask, prompt_embeds_2, ...}}.

    The Qwen2.5-VL text encoder has the second card to itself and is dropped at the end. The pipeline's own
    two encoding functions do the work (static methods, so no pipeline has to be built around them); their
    defaults are the template, crop and lengths the pipeline uses."""
    import torch
    from transformers import AutoTokenizer, Qwen2_5_VLTextModel, T5EncoderModel

    dtype = torch.float16
    encoder = Qwen2_5_VLTextModel.from_pretrained(repo, subfolder="text_encoder", dtype=dtype,
                                                  device_map={"": SECOND})
    glyphs = T5EncoderModel.from_pretrained(repo, subfolder="text_encoder_2", dtype=dtype).to(f"cuda:{FIRST}")
    words = AutoTokenizer.from_pretrained(repo, subfolder="tokenizer")
    letters = AutoTokenizer.from_pretrained(repo, subfolder="tokenizer_2")
    out = {}
    with torch.no_grad():
        for p in dict.fromkeys(prompts):
            embeds, mask = pipeline_class._get_mllm_prompt_embeds(
                text_encoder=encoder, tokenizer=words, prompt=p, device=f"cuda:{SECOND}")
            embeds_2, mask_2 = pipeline_class._get_byt5_prompt_embeds(
                text_encoder=glyphs, tokenizer=letters, prompt=p, device=f"cuda:{FIRST}")
            if not bool(torch.isfinite(embeds[mask.bool()]).all()):
                raise BrokenNumbers("the text encoder produced non-finite numbers in fp16")
            out[p] = {"prompt_embeds": embeds.cpu(), "prompt_embeds_mask": mask.cpu(),
                      "prompt_embeds_2": embeds_2.cpu(), "prompt_embeds_mask_2": mask_2.cpu()}
    log(f"video: {len(out)} prompts encoded, text encoder dropped")
    del encoder, glyphs
    _free()
    return out


class TwoCardGenerator(DiffusersVideoGenerator):
    """The bake-off's generator interface (camera_control, generate) over the three acts above."""

    def __init__(self, spec: VideoModel, pipe, embeds: dict[str, dict], first_blocks: int, log=print):
        super().__init__(spec, pipe, "two_gpus")
        self.embeds, self.first_blocks, self.log = embeds, first_blocks, log

    @classmethod
    def load(cls, spec: VideoModel, prompts: list[str], log=print) -> "TwoCardGenerator":
        import diffusers
        import torch
        if torch.cuda.device_count() < 2:
            raise RuntimeError("the two_gpus plan needs two GPUs (Kaggle: accelerator GPU T4 x2)")
        if spec.family != "hunyuan15":
            raise ValueError(f"the two_gpus plan is written for HunyuanVideo-1.5, not {spec.key}")
        repo, dtype = spec.repo_id, torch.float16
        pipeline_class = getattr(diffusers, spec.pipeline_class)
        embeds = encode_prompts(repo, prompts, pipeline_class, log)

        config = diffusers.HunyuanVideo15Transformer3DModel.load_config(repo, subfolder="transformer")
        with torch.device("meta"):
            children = [n for n, _ in diffusers.HunyuanVideo15Transformer3DModel.from_config(config).named_children()]
        transformer = diffusers.HunyuanVideo15Transformer3DModel.from_pretrained(
            repo, subfolder="transformer", torch_dtype=dtype, device_map=device_map(children, config["num_layers"]))
        for block in transformer.transformer_blocks:
            block.attn.set_processor(AttendRealTokens())
        transformer.register_forward_hook(check_finite)
        pipe = pipeline_class.from_pretrained(repo, transformer=transformer, text_encoder=None,
                                              text_encoder_2=None, torch_dtype=dtype)
        pipe.vae.to(f"cuda:{FIRST}")
        pipe.image_encoder.to(f"cuda:{FIRST}")
        pipe.vae.enable_tiling()
        first = split_blocks(config["num_layers"])
        log(f"video: transformer split {first} + {config['num_layers'] - first} blocks over two cards, fp16")
        return cls(spec, pipe, embeds, first, log)

    def generate(self, image, prompt: str, move: str, seed: int, num_frames: int | None = None) -> np.ndarray:
        import torch
        normalize_move(move)
        if prompt not in self.embeds:
            raise KeyError(f"this prompt was not encoded when the model loaded: {prompt[:80]!r}")
        first = f"cuda:{FIRST}"
        with torch.no_grad():
            latents = self.pipe(
                image=fit_image(image, output_size(self.spec)),
                num_frames=int(num_frames or self.spec.num_frames), num_inference_steps=self.spec.steps,
                # A CPU generator, as in the other plans: the same seed gives the same noise.
                generator=torch.Generator(device="cpu").manual_seed(int(seed)), output_type="latent",
                **{k: v.to(first) for k, v in self.embeds[prompt].items()}).frames
            video = self.decode(latents)
        return to_uint8_frames(video)

    def decode(self, latents) -> np.ndarray:
        """Latents to frames, with the first card's transformer blocks out of the way."""
        import torch
        from scripts.animate.timing_probe import is_oom
        vae, blocks = self.pipe.vae, self.pipe.transformer.transformer_blocks[: self.first_blocks]
        latents = latents.to(vae.device, vae.dtype) / vae.config.scaling_factor
        for b in blocks:
            b.to("cpu")
        _free()
        try:
            for tile in DECODE_TILES:
                self._tile(tile)
                video = None
                try:
                    video = vae.decode(latents, return_dict=False)[0]
                except Exception as e:                       # noqa: BLE001 (only out-of-memory moves on)
                    if not is_oom(e):
                        raise
                    self.log(f"video: decoding in {tile} px tiles ran out of memory")
                if video is not None:
                    if not bool(torch.isfinite(video).all()):
                        raise BrokenNumbers("the VAE produced non-finite numbers in fp16; the clip would be black")
                    self.log(f"video: decoded in {tile} px tiles")
                    return self.pipe.video_processor.postprocess_video(video, output_type="np")[0]
                _free()                                      # outside the except, so its traceback is gone
            raise RuntimeError(f"CUDA out of memory decoding the clip, even in {DECODE_TILES[-1]} px tiles")
        finally:
            video = None
            _free()
            self._tile(DECODE_TILES[0])                      # the next clip's first frame is encoded in these
            for b in blocks:
                b.to(f"cuda:{FIRST}")

    def _tile(self, pixels: int) -> None:
        vae = self.pipe.vae
        cells = pixels // vae.config.spatial_compression_ratio
        vae.enable_tiling(tile_sample_min_height=pixels, tile_sample_min_width=pixels,
                          tile_latent_min_height=cells, tile_latent_min_width=cells)

    def unload(self) -> None:
        self.pipe, self.embeds = None, {}
        _free()
