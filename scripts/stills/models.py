"""
The image bake-off candidates, one entry per model, with every setting taken from its Hugging Face
card (read 2026-10-15). Anything the card does not state is listed in `unverified` with the reason.

Hardware target: one Colab A100 40 GB. The A100 has no FP8 compute (FP8 files would only save
memory), so everything runs in bf16, except Animagine, whose card ships fp16 weights.

Resolution: all candidates render 16:9-ish frames near 1 megapixel, so seconds per image compare
fairly and the frames look like film frames for the shot-scale grader. 1344x768 is one of Animagine's
listed sizes. Qwen-Image-2.1 gets 1376x768, half of its card's 16:9 size (2752x1536), because 4 MP
at 40 steps would cost several times the others; that is a deviation from its card.
"""

from dataclasses import dataclass, field

from scripts.stills.prompts import STYLES

CHECKED = "2026-10-15"


@dataclass(frozen=True)
class ImageModel:
    key: str
    label: str
    repo_id: str
    pipeline_class: str                  # diffusers class name
    styles: tuple[str, ...]              # which bake-off styles it competes in
    prompt_format: str                   # "natural" or "tags"
    steps: int                           # num_inference_steps
    guidance: dict                       # guidance call kwargs, exactly as the pipeline names them
    uses_negative_prompt: bool
    width: int
    height: int
    dtype: str                           # torch dtype name
    placement: str                       # "cuda", "model_cpu_offload" or "group_offload"
    license: str
    commercial_use: bool
    gated: bool
    max_reference_images: int
    vram: str
    install: str                         # pip line for the Colab notebook
    load_kwargs: dict = field(default_factory=dict)
    scheduler: str | None = None         # diffusers scheduler class to swap in, if the card says so
    unverified: tuple[str, ...] = ()
    notes: str = ""

    @property
    def card_url(self) -> str:
        return f"https://huggingface.co/{self.repo_id}"


DIFFUSERS_MAIN = "git+https://github.com/huggingface/diffusers.git"

FLUX2_KLEIN = ImageModel(
    key="flux2_klein_9b",
    label="FLUX.2 [klein] 9B",
    repo_id="black-forest-labs/FLUX.2-klein-9B",
    pipeline_class="Flux2KleinPipeline",
    styles=("live_action", "anime"),
    prompt_format="natural",
    steps=4,                                         # card: step-distilled to 4 steps
    guidance={"guidance_scale": 1.0},                # card example
    uses_negative_prompt=False,                      # card never passes one
    width=1344, height=768,
    dtype="bfloat16",                                # card example
    placement="cuda",
    license="FLUX Non-Commercial License",
    commercial_use=False,
    gated=True,                                      # card: accept conditions to access files
    max_reference_images=0,
    vram="~29 GB (card), fits a 40 GB A100 without offload",
    install=DIFFUSERS_MAIN,                          # card: install diffusers from main
    unverified=(
        "placement=cuda: the card example uses enable_model_cpu_offload(); ~29 GB < 40 GB so we keep it "
        "on the GPU for honest timing. Fall back with --placement model_cpu_offload on OOM.",
        "max_reference_images: card says multi-reference editing but gives no number; unused in v0.",
        "gate approval: card says you must share contact info; whether it auto-approves is not stated.",
        "1344x768: the card example renders 1024x1024.",
    ),
)

QWEN_IMAGE_21 = ImageModel(
    key="qwen_image_2_1",
    label="Qwen-Image-2.1",
    repo_id="Qwen/Qwen-Image-2.1",
    pipeline_class="QwenImage21Pipeline",            # card example and model_index.json
    styles=("live_action", "anime"),
    prompt_format="natural",
    steps=40,                                        # card example
    guidance={"true_cfg_scale": 4.0},
    uses_negative_prompt=True,
    width=1376, height=768,
    dtype="bfloat16",                                # card example
    placement="model_cpu_offload",                   # card: Memory Optimization section
    license="Qwen Research License Agreement",
    commercial_use=False,
    gated=False,                                     # model_index.json fetched without a token
    max_reference_images=10,                         # card
    vram=("transformer 14.2 GB on disk (repo file list); text encoder is Qwen3-VL, hidden 4096 x 36 "
          "layers (~8B, ~16 GB in bf16, inferred from its config). ~31 GB of weights, so model CPU "
          "offload keeps only one component on the GPU at a time."),
    install=DIFFUSERS_MAIN,                          # card: pip install git+.../diffusers
    unverified=(
        "true_cfg_scale=4.0 and negative_prompt: the card gives no CFG value and never passes a "
        "negative prompt. 4.0 is the default of the older QwenImagePipeline. bakeoff.py drops any "
        "kwarg the installed pipeline does not accept and records it in timings.json.",
        "1376x768: half of the card's 16:9 size 2752x1536; quality at 1 MP is untested.",
        "group_offload is a fallback only: the 14.2 GB transformer fits on a 40 GB card by itself.",
        "transformers version: third-party guides say >=5.17; the card does not pin one.",
    ),
    notes="Up to 10 reference images makes it the candidate for the middle tier's reference-image step.",
)

Z_IMAGE_TURBO = ImageModel(
    key="z_image_turbo",
    label="Z-Image Turbo",
    repo_id="Tongyi-MAI/Z-Image-Turbo",
    pipeline_class="ZImagePipeline",
    styles=("live_action", "anime"),
    prompt_format="natural",
    steps=9,                                         # card: 9 steps gives 8 DiT forwards (8 NFEs)
    guidance={"guidance_scale": 0.0},                # card: guidance should be 0 for Turbo
    uses_negative_prompt=False,                      # CFG off, so a negative prompt does nothing
    width=1344, height=768,
    dtype="bfloat16",
    placement="cuda",                                # card: fits in 16 GB
    license="Apache-2.0",
    commercial_use=True,
    gated=False,
    max_reference_images=0,
    vram="fits 16 GB consumer cards (card)",
    install=DIFFUSERS_MAIN,                          # card: install latest diffusers from source
    load_kwargs={"low_cpu_mem_usage": False},        # card example
    unverified=("1344x768: the card example renders 1024x1024.",),
)

ANIMAGINE_XL_4 = ImageModel(
    key="animagine_xl_4",
    label="Animagine XL 4.0",
    repo_id="cagliostrolab/animagine-xl-4.0",
    pipeline_class="StableDiffusionXLPipeline",
    styles=("anime",),                               # the anime control
    prompt_format="tags",
    steps=28,                                        # card: 25-28, 28 recommended
    guidance={"guidance_scale": 5.0},                # card: CFG 4-7, 5 recommended
    uses_negative_prompt=True,
    width=1344, height=768,                          # card: listed recommended size
    dtype="float16",                                 # card: weights already fp16
    placement="cuda",
    license="CreativeML Open RAIL++-M",
    commercial_use=True,
    gated=False,
    max_reference_images=0,
    vram="SDXL, ~7 GB in fp16 (inferred)",
    install="diffusers transformers accelerate",
    load_kwargs={"use_safetensors": True, "custom_pipeline": "lpw_stable_diffusion_xl",
                 "add_watermarker": False},          # card example; lpw lifts the 77-token limit
    scheduler="EulerAncestralDiscreteScheduler",     # card: Euler a preferred
    unverified=("placement=cuda and the VRAM figure: inferred from SDXL size, not on the card.",),
)

MODELS = {m.key: m for m in (FLUX2_KLEIN, QWEN_IMAGE_21, Z_IMAGE_TURBO, ANIMAGINE_XL_4)}


def get_model(key: str) -> ImageModel:
    if key not in MODELS:
        raise KeyError(f"unknown model {key!r}; pick one of {sorted(MODELS)}")
    return MODELS[key]


def models_for_style(style: str) -> list[ImageModel]:
    if style not in STYLES:
        raise ValueError(style)
    return [m for m in MODELS.values() if style in m.styles]
