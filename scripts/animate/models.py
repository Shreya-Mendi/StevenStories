"""
The video bake-off candidates: which open image-to-video models compete for animate's deep learning
tier, and how each one runs on a 40 GB Colab A100.

Course concept: latent video diffusion. Each model is a diffusion transformer (DiT) that denoises a
spatio-temporal latent (a VAE compresses the clip 4x or 8x in time and 8x to 32x in space), with
full 3D self-attention over every latent patch of every frame (temporal attention is what keeps
motion and identity coherent across frames) and cross-attention to the text encoder's tokens (how
the camera-move sentence reaches the model). Image-to-video conditioning puts the keyframe into the
first latent frame and lets the model generate the rest.

LINEUP (Shreya, 2026-12-10, docs/decisions.md): LTX-2.5 22B, Wan2.1-VACE-14B, HunyuanVideo-1.5 I2V
480p. The October lineup (LTX-2 19B, Wan2.2-TI2V-5B) stays in VIDEO_MODELS as retired entries so
older results and tests still resolve; it is not in LINEUP and the bake-off does not run it.

Checked on 2026-12-19 (Hugging Face API metadata, diffusers main at commit 0a0bdb3 of 2026-12-19):
  - Lightricks/LTX-2.5-Diffusers: the diffusers docs (docs/source/en/api/pipelines/ltx2.md, section
    "LTX-2.5") say LTX-2.5 reuses LTX2Pipeline / LTX2ImageToVideoPipeline; transformer/ is the
    distilled DiT, run unguided (guidance_scale=1.0) on the DISTILLED_SIGMA_VALUES schedule
    (8 sigmas, diffusers/pipelines/ltx2/utils.py). Frames 8k+1. The repo is gated: its card and
    shard index files return 403 to the Mac's token, so the gate has to be accepted first.
  - Wan-AI/Wan2.1-VACE-14B-diffusers: model_index.json names WanVACEPipeline. First-frame
    image-to-video follows diffusers PR #11582: video = [keyframe] + grey frames, mask = black for
    the keyframe and white for the frames to generate; UniPC scheduler with flow_shift 3.0 for 480P
    (the Wan2.1 card: "5.0 for 720P, 3.0 for 480P"); 30 steps, guidance 5.0 (PR example). Wan2.1
    renders at 16 fps.
  - hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled: model_index.json
    names HunyuanVideo15ImageToVideoPipeline; the card runs 12 steps with model CPU offload and VAE
    tiling at 24 fps. The call takes no height or width: the pipeline sizes the output from the
    image's aspect and the transformer's target_size (pipeline source, calculate_default_height_width).

CAMERA CONTROL. None of the three has a camera LoRA. The seven official camera LoRAs list
base_model Lightricks/LTX-2 (the 19B model, Hugging Face API 2026-12-19), not LTX-2.5 22B, and a
LoRA trained on a 19B DiT has the wrong shapes for the 22B one (inferred from the parameter counts).
So every model gets the move as one sentence of prompt text (camera_moves.CAMERA_PROMPT), which is
the same control for all three and keeps the bake-off fair. Lightricks/LTX-2.5-22b-IC-LoRA-Layout-
To-Render (in the Mac's Hugging Face cache as a README only) is a video-to-video IC-LoRA: it needs
a 3D layout clip (a Blender or Unreal playblast) that carries the camera path, at sizes divisible
by 64 and up to 1920x1088 in a two-stage pipeline. We have no 3D layouts, so it is out of the
bake-off (decisions.md, 2026-12-19).

FIT ON A 40 GB A100 (sizes: data/outputs/animate_model_files.json, Hugging Face API, 2026-12-19).
memory_plans are tried in order by the timing probe; the first that finishes a clip is used.
  - LTX-2.5 22B distilled: transformer 38.0 GB in bf16 (both shard sets in the repo are ~38.0 GB),
    Gemma 4 12B text encoder 23.9 GB, connectors 6.3 GB, VAEs ~1.8 GB: ~70 GB needed. The
    transformer alone fills the card, so model offload leaves no room for activations (inferred);
    sequential offload streams it layer by layer (the diffusers LTX-2.5 example does this). Cost:
    every step re-sends the weights over PCIe, and ~70 GB of weights sit in CPU RAM, which is tight
    on a Colab A100 with ~83 GB of RAM (inferred; the probe records it). Alternative not used by
    default: plan "model+int8", the transformer through bitsandbytes 8-bit (~22 GB, inferred from
    22B params at 1 byte) with model offload.
  - Wan2.1-VACE-14B: the transformer files are 63.3 GB because they are stored in fp32 (~15.8B
    params, inferred from bytes / 4); loaded in bf16 that is ~31.6 GB, plus UMT5-XXL 11.4 GB and a
    0.5 GB VAE. Model offload keeps one component on the GPU at a time, leaving ~8 GB for
    activations at 832x480 (inferred, tight), so "model" is tried first and "sequential" is the
    fallback.
  - HunyuanVideo-1.5 480p I2V step-distilled: transformer 16.7 GB bf16, Qwen2.5-VL text encoder
    14.1 GB, VAE 2.5 GB, SigLIP 0.9 GB: 34.6 GB repo. Model offload fits easily (card example).
The A100 has no FP8 tensor cores, so FP8 or NVFP4 checkpoints would only save memory, not time.

Nothing here imports torch or diffusers at module load. load() imports them, so the registry and
the prompt logic stay testable on the Mac.
"""

import inspect
from dataclasses import dataclass, field

import numpy as np

from scripts.animate.camera_moves import LTX2_CAMERA_LORA, normalize_move
from scripts.animate.clips import to_uint8_frames

CLIP_FPS = 24
CLIP_FRAMES = 73  # ~3.0 s at 24 fps; 73 = 4 * 18 + 1 = 8 * 9 + 1
CLIP_SIZE = (832, 480)  # (width, height); both divisible by 32
LORA_SCALE = 1.0  # the only strength shown on the LTX-2 camera LoRA cards

# Same negative prompt for every model so the comparison is fair. "static" is deliberately not in
# it, since a static shot is one of the requested moves. Distilled LTX-2.5 runs unguided, so it
# never reads it.
NEGATIVE_PROMPT = ("blurry, distorted, deformed, low quality, jittery, flickering, morphing, "
                   "watermark, text, subtitles")

# "two_gpus" (two 16 GB cards, HunyuanVideo-1.5 only) lives in scripts/animate/two_small_gpus.py.
MEMORY_PLANS = ("gpu", "model", "model+int8", "sequential", "two_gpus")


@dataclass(frozen=True)
class VideoModel:
    key: str
    repo_id: str
    pipeline_class: str
    family: str  # "ltx2" | "wan_vace" | "hunyuan15" | "wan_i2v": how the call is built
    license: str
    card_url: str
    params: str
    width: int | None  # None: the pipeline sizes the output from the image (HunyuanVideo-1.5)
    height: int | None
    num_frames: int  # frames of a minimum-length (~3 s) clip at this model's fps and frame rule
    fps: int
    steps: int
    guidance_scale: float | None  # None: the pipeline's own guider config is used
    offload: str  # first memory plan (kept for older code); memory_plans is the full order
    vae_tiling: bool
    frame_rule: str
    camera_control: str  # "prompt" or "lora+prompt"
    install: str
    verified: tuple[str, ...]
    unverified: tuple[str, ...]
    call_kwargs: dict = field(default_factory=dict)
    frame_multiple: int = 4  # frames = frame_multiple * k + 1
    max_frames: int = 121  # longest clip the model is run at; longer shots are capped
    memory_plans: tuple[str, ...] = ("model", "sequential")
    folders: tuple[str, ...] = ()  # repo folders the pipeline loads (model_files.needed_files)
    skip_components: tuple[str, ...] = ()  # optional components passed as None to from_pretrained
    sigmas: str | None = None  # name of a fixed sigma schedule in diffusers (distilled models)
    flow_shift: float | None = None  # UniPC flow shift (Wan)
    vae_fp32: bool = False
    needed_gb: float | None = None  # from data/outputs/animate_model_files.json (2026-12-19)
    weights_gb_bf16_on_gpu: float | None = None  # largest single component in bf16 (fit check)
    fit_40gb: str = ""
    lineup: str = "2026-12-10"


VIDEO_MODELS: dict[str, VideoModel] = {
    # --- the 2026-12-10 lineup -----------------------------------------------------------------
    "ltx25-22b-distilled": VideoModel(
        key="ltx25-22b-distilled",
        repo_id="Lightricks/LTX-2.5-Diffusers",
        pipeline_class="LTX2ImageToVideoPipeline",
        family="ltx2",
        license="ltx-2.x-community-license-agreement (gated: accept on the card first)",
        card_url="https://huggingface.co/Lightricks/LTX-2.5-Diffusers",
        params="22B",
        # 960x544 is the stage 1 size of LTX-2.5's own distilled recipe (Layout-To-Render card, and
        # the diffusers LTX-2.5 decoding example); single-stage sizes must divide by 32.
        width=960, height=544, num_frames=73, fps=24,
        steps=8,  # len(DISTILLED_SIGMA_VALUES); the schedule, not a step count, is passed
        guidance_scale=1.0,  # distilled: unguided (diffusers docs)
        offload="sequential", vae_tiling=True,
        frame_rule="8k+1, width and height divisible by 32",
        camera_control="prompt",
        install="pip install -U git+https://github.com/huggingface/diffusers transformers accelerate",
        verified=(
            "LTX-2.5 reuses LTX2ImageToVideoPipeline; transformer/ is the distilled DiT "
            "(diffusers docs, ltx2.md, section LTX-2.5)",
            "distilled inference: sigmas=DISTILLED_SIGMA_VALUES (8 values), guidance_scale=1.0, "
            "audio_guidance_scale=1.0, negative prompt unused (diffusers docs)",
            "num_frames snaps to 8k+1; an explicit num_frames overrides the duration head (docs)",
            "call signature: image, prompt, height, width, num_frames, frame_rate, sigmas, "
            "guidance_scale, output_type, return_dict -> (video, audio) (pipeline source)",
            "optional components processor, prompt_enhancer, duration_head (pipeline source)",
            "file list and sizes, gated=auto, license name (Hugging Face API)",
            "no LTX-2.5 camera LoRA: the seven camera LoRAs list base_model Lightricks/LTX-2",
        ),
        unverified=(
            "model_index.json and the shard index files are unread (403 until the gate is "
            "accepted); transformer/ and connectors/ each hold two shard sets of the same size",
            "Gemma 4 text encoder needs a transformers release with gemma4_unified (latest PyPI "
            "assumed)",
            "sequential offload with ~70 GB of bf16 weights in CPU RAM on an ~83 GB Colab runtime",
            "quality at 960x544 single stage (the reference recipe upsamples to 1920x1088)",
        ),
        call_kwargs={"audio_guidance_scale": 1.0},
        frame_multiple=8, max_frames=241,  # 241 = 8 * 30 + 1, ~10 s; docs allow up to 20 s
        memory_plans=("sequential",),
        folders=("transformer", "text_encoder", "tokenizer", "connectors", "vae", "audio_vae",
                 "vocoder", "scheduler", "duration_head"),
        skip_components=("prompt_enhancer", "processor"),
        sigmas="DISTILLED_SIGMA_VALUES",
        needed_gb=70.1, weights_gb_bf16_on_gpu=38.0,
        fit_40gb="sequential offload (transformer 38 GB bf16 fills the card); int8 alternative "
                 "'model+int8' ~22 GB transformer (inferred)",
    ),
    "wan21-vace-14b": VideoModel(
        key="wan21-vace-14b",
        repo_id="Wan-AI/Wan2.1-VACE-14B-diffusers",
        pipeline_class="WanVACEPipeline",
        family="wan_vace",
        license="Apache-2.0",
        card_url="https://huggingface.co/Wan-AI/Wan2.1-VACE-14B-diffusers",
        params="14B (+ VACE blocks)",
        width=832, height=480, num_frames=49, fps=16,  # 49 = 4 * 12 + 1, ~3.06 s at 16 fps
        steps=30, guidance_scale=5.0,  # diffusers PR #11582 example
        offload="model", vae_tiling=False,
        frame_rule="4k+1",
        camera_control="prompt",
        install="pip install -U git+https://github.com/huggingface/diffusers transformers accelerate "
                "ftfy",
        verified=(
            "WanVACEPipeline, UMT5EncoderModel, WanVACETransformer3DModel, UniPCMultistepScheduler "
            "(model_index.json)",
            "first-frame I2V recipe: keyframe + grey (128) frames, black mask on the keyframe, "
            "white on the rest; VAE in float32; 30 steps, guidance 5.0 (diffusers PR #11582)",
            "flow_shift 3.0 for 480P (Wan2.1 card)",
            "call signature: video, mask, reference_images, height=480, width=832, num_frames=81 "
            "(pipeline source)",
            "Apache-2.0, 75.1 GB repo, transformer 63.3 GB (Hugging Face API)",
        ),
        unverified=(
            "16 fps output: Wan2.1 examples export at 16 fps; not stated on the VACE card",
            "model offload on 40 GB: ~31.6 GB transformer in bf16 + activations (inferred, tight)",
            "clips shorter than the 81-frame default (49 frames for ~3 s) keep quality",
        ),
        frame_multiple=4, max_frames=81,  # 81 frames (~5 s) is Wan2.1's trained length
        memory_plans=("model", "sequential"),
        folders=("transformer", "text_encoder", "tokenizer", "vae", "scheduler"),
        flow_shift=3.0, vae_fp32=True,
        needed_gb=75.1, weights_gb_bf16_on_gpu=31.6,
        fit_40gb="model offload (31.6 GB bf16 transformer, inferred from 63.3 GB fp32 files); "
                 "sequential fallback",
    ),
    "hunyuan15-i2v-480p-distilled": VideoModel(
        key="hunyuan15-i2v-480p-distilled",
        repo_id="hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled",
        pipeline_class="HunyuanVideo15ImageToVideoPipeline",
        family="hunyuan15",
        license="tencent-hunyuan-community (Tencent Hunyuan Community License; excludes EU, UK and "
                "South Korea; separate license needed above 100M monthly active users)",
        card_url="https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled",
        params="8.3B",
        width=None, height=None, num_frames=CLIP_FRAMES, fps=CLIP_FPS,
        steps=12,  # card example; tencent card says 8 or 12, 12 recommended
        guidance_scale=None,  # set by the pipeline's guider, not a call argument (diffusers docs)
        offload="model", vae_tiling=True,
        frame_rule="4k+1",
        camera_control="prompt",
        install="pip install -U diffusers transformers accelerate  (optional: kernels, for flash_hub "
                "attention on A100)",
        verified=(
            "repo id and HunyuanVideo15ImageToVideoPipeline (model_index.json)",
            "12 steps, 121 frames, 24 fps, model CPU offload and VAE tiling (card example)",
            "license name and EU/UK/South Korea exclusion (tencent/HunyuanVideo-1.5 LICENSE)",
            "14 GB minimum with offload (tencent/HunyuanVideo-1.5 card)",
            "the I2V call takes no height or width; guidance comes from pipe.guider (diffusers docs)",
            "output size from the image aspect and transformer target_size (pipeline source)",
            "34.6 GB repo: transformer 16.7, text encoder 14.1, VAE 2.5 GB (Hugging Face API)",
        ),
        unverified=(
            "the community repo card itself only says 'License: other'; the territory terms come from "
            "the tencent/HunyuanVideo-1.5 LICENSE file",
            "73 frames: 4k+1 rule inferred from the VAE's 4x temporal compression, every example "
            "uses 121",
        ),
        frame_multiple=4, max_frames=121,
        memory_plans=("model", "sequential"),
        folders=("transformer", "text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2", "vae",
                 "image_encoder", "feature_extractor", "scheduler", "guider"),
        needed_gb=34.6, weights_gb_bf16_on_gpu=16.7,
        fit_40gb="model offload (16.7 GB transformer); sequential fallback",
    ),
    # --- the October lineup, retired 2026-12-10 (kept so older code and results still resolve) --
    "wan22-ti2v-5b": VideoModel(
        key="wan22-ti2v-5b",
        repo_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        pipeline_class="WanImageToVideoPipeline",
        family="wan_i2v",
        license="Apache-2.0",
        card_url="https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        params="5B",
        width=CLIP_SIZE[0], height=CLIP_SIZE[1], num_frames=CLIP_FRAMES, fps=CLIP_FPS,
        steps=50, guidance_scale=5.0,  # card's diffusers example values
        offload="model", vae_tiling=False,
        frame_rule="4k+1",
        camera_control="prompt",
        install="pip install git+https://github.com/huggingface/diffusers transformers accelerate ftfy",
        verified=(
            "repo id and Apache 2.0 license (card)",
            "24 fps; native 720P is 1280x704 (card)",
            "VAE loaded in float32, pipeline in bfloat16 (card snippet)",
        ),
        unverified=(
            "WanImageToVideoPipeline for this repo: model_index.json names WanPipeline",
            "832x480 is below the 720P the card targets; quality at 480p not checked",
        ),
        memory_plans=("model",), vae_fp32=True, lineup="2026-10-15 (retired 2026-12-10)",
    ),
    "ltx2-19b": VideoModel(
        key="ltx2-19b",
        repo_id="Lightricks/LTX-2",
        pipeline_class="LTX2ImageToVideoPipeline",
        family="ltx2",
        license="ltx-2-community-license-agreement",
        card_url="https://huggingface.co/Lightricks/LTX-2",
        params="19B",
        width=CLIP_SIZE[0], height=CLIP_SIZE[1], num_frames=CLIP_FRAMES, fps=CLIP_FPS,
        steps=30, guidance_scale=3.0,  # diffusers LTX2ImageToVideoPipeline example on Lightricks/LTX-2
        offload="sequential", vae_tiling=True,
        frame_rule="8k+1, width and height divisible by 32",
        camera_control="lora+prompt",
        install="pip install git+https://github.com/huggingface/diffusers transformers accelerate",
        verified=(
            "repo id, license name, diffusers layout (Hugging Face API)",
            "width and height divisible by 32, frames 8k+1, 24 fps (card)",
            "seven camera LoRA repos and weight files, base_model Lightricks/LTX-2 (Hugging Face API)",
        ),
        unverified=(
            "camera LoRAs through diffusers load_lora_weights",
            "fit on 40 GB: 19B in bf16 is ~38 GB of transformer weights alone (inferred)",
        ),
        call_kwargs={"frame_rate": float(CLIP_FPS)},
        frame_multiple=8, memory_plans=("sequential",), lineup="2026-10-15 (retired 2026-12-10)",
    ),
}

LINEUP = ("ltx25-22b-distilled", "wan21-vace-14b", "hunyuan15-i2v-480p-distilled")


def fit_image(image, size: tuple[int, int]):
    """Center-crop a PIL image to the target aspect, then resize to size (width, height)."""
    from PIL import Image

    image = image.convert("RGB")
    w, h = image.size
    tw, th = size
    target = tw / th
    if w / h > target:  # too wide
        nw = round(h * target)
        image = image.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    elif w / h < target:  # too tall
        nh = round(w / target)
        image = image.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return image.resize((tw, th), Image.LANCZOS)


def output_size(spec: VideoModel) -> tuple[int, int]:
    """(width, height) the keyframe is fitted to before the call."""
    return (spec.width, spec.height) if spec.width else CLIP_SIZE


def camera_control_for(spec: VideoModel, move: str) -> dict:
    """How this model is told about the move: a LoRA (LTX-2 19B, where one exists) or prompt text."""
    move = normalize_move(move)
    lora = LTX2_CAMERA_LORA.get(move) if spec.camera_control == "lora+prompt" else None
    if lora is None:
        return {"mode": "prompt", "lora_repo": None, "lora_weight": None}
    return {"mode": "lora", "lora_repo": lora.repo_id, "lora_weight": lora.weight_name,
            "lora_scale": LORA_SCALE}


def vace_first_frame_inputs(image, size: tuple[int, int], num_frames: int):
    """VACE image-to-video inputs (diffusers PR #11582): the keyframe then grey frames, with a mask
    that is black (keep) on the keyframe and white (generate) everywhere else."""
    from PIL import Image

    w, h = size
    frames = [image.resize((w, h))] + [Image.new("RGB", (w, h), (128, 128, 128))] * (num_frames - 1)
    mask = [Image.new("L", (w, h), 0)] + [Image.new("L", (w, h), 255)] * (num_frames - 1)
    return frames, mask


def accepts_num_frames(gen) -> bool:
    """Older generators (and test fakes) take generate(image, prompt, move, seed) only."""
    try:
        return "num_frames" in inspect.signature(gen.generate).parameters
    except (TypeError, ValueError):
        return False


class DiffusersVideoGenerator:
    """Wraps one diffusers image-to-video pipeline behind the bake-off's generator interface:
    camera_control(move) -> dict and generate(image, prompt, move, seed, num_frames) -> frames."""

    def __init__(self, spec: VideoModel, pipe, memory_plan: str | None = None):
        self.spec = spec
        self.pipe = pipe
        self.name = spec.key
        self.fps = spec.fps
        self.memory_plan = memory_plan or spec.memory_plans[0]
        self._loaded_loras: set[str] = set()
        self._lora_active = False

    @classmethod
    def load(cls, spec: VideoModel, moves=(), memory_plan: str | None = None,
             source: str | None = None) -> "DiffusersVideoGenerator":
        """Load the pipeline in bf16 from source (a local folder from model_files.download_needed,
        else the repo id), load camera LoRAs (LTX-2 19B only), then apply the memory plan.

        LoRAs go in before offload is enabled, so the offload hooks wrap the adapted modules.
        """
        import diffusers
        import torch

        plan = memory_plan or spec.memory_plans[0]
        if plan not in MEMORY_PLANS:
            raise ValueError(f"unknown memory plan {plan!r}; choose from {MEMORY_PLANS}")
        if plan == "two_gpus":
            raise ValueError("the two_gpus plan needs the prompts at load time: use TwoCardGenerator.load")
        src = source or spec.repo_id
        kwargs = {"torch_dtype": torch.bfloat16, **{c: None for c in spec.skip_components}}
        if spec.vae_fp32:
            kwargs["vae"] = diffusers.AutoencoderKLWan.from_pretrained(
                src, subfolder="vae", torch_dtype=torch.float32)
        if plan == "model+int8":
            from diffusers.quantizers import PipelineQuantizationConfig

            kwargs["quantization_config"] = PipelineQuantizationConfig(
                quant_backend="bitsandbytes_8bit", quant_kwargs={"load_in_8bit": True},
                components_to_quantize=["transformer"])
        pipe = getattr(diffusers, spec.pipeline_class).from_pretrained(src, **kwargs)
        if spec.flow_shift is not None:
            pipe.scheduler = diffusers.UniPCMultistepScheduler.from_config(
                pipe.scheduler.config, flow_shift=spec.flow_shift)
        gen = cls(spec, pipe, plan)
        for move in sorted({normalize_move(m) for m in moves}):
            gen._load_lora(move)
        if plan == "sequential":
            pipe.enable_sequential_cpu_offload()
        elif plan in ("model", "model+int8"):
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        if spec.vae_tiling:
            pipe.vae.enable_tiling()
        return gen

    def unload(self) -> None:
        """Drop the pipeline so the GPU and CPU memory can be reused by the next model."""
        if self.pipe is not None and hasattr(self.pipe, "remove_all_hooks"):
            self.pipe.remove_all_hooks()
        self.pipe = None

    def camera_control(self, move: str) -> dict:
        return camera_control_for(self.spec, move)

    def _load_lora(self, move: str) -> bool:
        ctl = self.camera_control(move)
        if ctl["mode"] != "lora":
            return False
        if move not in self._loaded_loras:
            self.pipe.load_lora_weights(ctl["lora_repo"], weight_name=ctl["lora_weight"],
                                        adapter_name=move)
            self._loaded_loras.add(move)
        return True

    def _use_camera_lora(self, move: str):
        if self._load_lora(move):
            # enable_lora first: set_adapters does not re-enable adapters that were disabled.
            self.pipe.enable_lora()
            self.pipe.set_adapters([move], adapter_weights=[LORA_SCALE])
            self._lora_active = True
        elif self._lora_active:
            self.pipe.disable_lora()
            self._lora_active = False

    def call_args(self, image, prompt: str, seed: int, num_frames: int | None = None) -> dict:
        import torch

        spec = self.spec
        n = int(num_frames or spec.num_frames)
        size = output_size(spec)
        fitted = fit_image(image, size)
        args = {
            "prompt": prompt,
            "negative_prompt": NEGATIVE_PROMPT,
            "num_frames": n,
            # CPU generator: the same seed gives the same noise whatever the offload mode.
            "generator": torch.Generator(device="cpu").manual_seed(int(seed)),
            "output_type": "np",
            **spec.call_kwargs,
        }
        if spec.family == "wan_vace":
            args["video"], args["mask"] = vace_first_frame_inputs(fitted, size, n)
        else:
            args["image"] = fitted
        if spec.width:
            args["width"], args["height"] = spec.width, spec.height
        if spec.family == "ltx2":
            args["frame_rate"] = float(spec.fps)
        if spec.sigmas:
            from diffusers.pipelines.ltx2 import utils as ltx2_utils

            args["sigmas"] = list(getattr(ltx2_utils, spec.sigmas))
        else:
            args["num_inference_steps"] = spec.steps
        if spec.guidance_scale is not None:
            args["guidance_scale"] = spec.guidance_scale
        return args

    def generate(self, image, prompt: str, move: str, seed: int,
                 num_frames: int | None = None) -> np.ndarray:
        move = normalize_move(move)
        if self.spec.camera_control == "lora+prompt":
            self._use_camera_lora(move)
        args = self.call_args(image, prompt, seed, num_frames)
        if self.spec.family == "ltx2":
            video, _audio = self.pipe(**args, return_dict=False)
            frames = video[0]
        else:
            frames = self.pipe(**args).frames[0]
        return to_uint8_frames(frames)
