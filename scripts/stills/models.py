"""
The stills bake-off lineup (plan v2, 2026-12-19): one base image model plus one ControlNet per
candidate, per mode. Every repo id, revision, file list, size and license below was read from the
Hugging Face API and the model cards on 2026-12-19 (metadata and README only, no weights). Anything a
card does not state is listed in `unverified` with the reason; the first Colab run checks it.

    live-action: Qwen-Image-2.1 + Fun ControlNet Union | Z-Image-Turbo + Fun ControlNet Union 2.1 |
                 SDXL base 1.0 + xinsir ControlNet Union
    anime:       Qwen-Image-2.1 + Fun ControlNet Union | Z-Image-Turbo + Fun ControlNet Union 2.1 |
                 Animagine XL 4.0 + xinsir ControlNet Union

Course concepts. A ControlNet is a trainable copy of the base model's encoder blocks whose outputs
are added back to the frozen base through zero-initialized projections ("zero convolutions"), so
training starts as a no-op and the base never forgets (Zhang et al. 2023). The two alibaba-pai
"Fun" ControlNets are the DiT version of that idea: a control branch of transformer blocks
(`control_blocks`) reads the VAE latents of the control image and adds a skip into every 2nd base
block through zero-gated projections. "Union" means one set of weights covers many control types
(pose, depth, canny, ...). This is transfer learning with a frozen backbone: the base weights never
change, only the added branch was trained.

Loading paths (read 2026-12-19):
  - The alibaba-pai ControlNets load through VideoX-Fun code (github.com/aigc-apps/VideoX-Fun,
    Apache-2.0), as both cards say: clone the repo, build the *control* transformer from the base
    model's transformer folder with the repo's YAML config (`control_layers`, `control_in_dim`), then
    load the ControlNet file on top with strict=False, and call the repo's control pipeline. The
    exact calls mirror `examples/qwenimage21_fun/predict_t2i_control.py` and
    `examples/z_image_fun/predict_turbo_t2i_control_2.1.py` at the pinned commit (renderers.py).
    (diffusers 0.43.0 also ships a ZImageControlNetModel, but its docstring lists only the 1.0 / 2.0 /
    2.1 files, not the 2602 8-step file we use, so we follow the card.)
  - xinsir ControlNet Union loads in diffusers: ControlNetUnionModel + StableDiffusionXLControlNet-
    UnionPipeline. control_mode 0 is openpose and 1 is depth (ControlNetPlus
    controlnet_union_test_multi_control.py); several control images at once are native, so "pose +
    depth" needs no workaround there.

Disk and memory on one Colab A100 40 GB: one candidate is downloaded, used for both modes and
deleted before the next (clear_model_cache), because the four together need ~99.6 GB (disk_plan()).
"""

from dataclasses import dataclass

CHECKED = "2026-12-19"
MODES = ("live_action", "anime")          # the same names prompts.STYLES uses
WIDTH, HEIGHT = 1344, 768                 # one size for every candidate: divisible by 32 (Qwen-Image-2.1's
                                          # latent grid) and by 8 (SDXL); 1.75:1, close to 16:9; a size the
                                          # Animagine card lists (read 2026-10-15)

# VideoX-Fun at the commit read on 2026-12-19 (main, committed 2026-12-16). Pinned so the YAML
# configs and pipelines cannot drift under a finished run.
VIDEOX_FUN = {"url": "https://github.com/aigc-apps/VideoX-Fun.git",
              "commit": "ad03d884958b70cb53c0cbb8b5aa227955930db8", "license": "Apache-2.0"}
# diffusers 0.43.0 (PyPI, 2026-11-12) has the SDXL union pipeline, IP-Adapter loading and, at git tag
# v0.43.0, the DreamBooth LoRA scripts for Qwen-Image-2.1, Z-Image and SDXL (each checks
# min version 0.43.0).
DIFFUSERS_VERSION = "0.43.0"


@dataclass(frozen=True)
class Weights:
    """One Hugging Face repo, pinned to a revision, and the files we need from it."""
    repo_id: str
    revision: str
    allow_patterns: tuple[str, ...]
    bytes: int                       # sum of the allow_patterns files, from the HF API 2026-12-19
    license: str
    commercial_use: bool

    @property
    def gb(self) -> float:
        return round(self.bytes / 1e9, 2)

    @property
    def card_url(self) -> str:
        return f"https://huggingface.co/{self.repo_id}"


@dataclass(frozen=True)
class Candidate:
    key: str
    label: str
    family: str                      # "videox_qwen21" | "videox_zimage" | "sdxl_union"
    modes: tuple[str, ...]
    base: Weights
    control: Weights
    control_file: str | None         # the single ControlNet file (VideoX-Fun), None for a diffusers folder
    prompt_format: str               # "natural" or "tags"
    steps: int
    guidance: dict                   # exactly as the pipeline call names it
    uses_negative_prompt: bool
    dtype: str
    memory_mode: str                 # VideoX-Fun GPU_memory_mode, or "cuda" for a diffusers pipeline
    strength_kw: str                 # the call argument that scales the control
    default_strength: float          # the card's value, used in the bake-off
    both_controls: str               # "native" (two control images at once) or "composite" (one image)
    character_reference: str | None  # image-prompt adapter for the middle tier, None when the pipeline has none
    lora_script: str                 # diffusers examples/dreambooth script at tag v0.43.0
    extras: tuple[Weights, ...] = ()
    vram: str = ""
    loading: str = ""
    unverified: tuple[str, ...] = ()
    notes: str = ""
    width: int = WIDTH
    height: int = HEIGHT

    @property
    def download_bytes(self) -> int:
        return self.base.bytes + self.control.bytes + sum(w.bytes for w in self.extras)

    @property
    def download_gb(self) -> float:
        return round(self.download_bytes / 1e9, 1)

    @property
    def repo_ids(self) -> list[str]:
        return [self.base.repo_id, self.control.repo_id] + [w.repo_id for w in self.extras]

    @property
    def commercial_use(self) -> bool:
        return all(w.commercial_use for w in (self.base, self.control, *self.extras))


QWEN_RESEARCH = "Qwen Research License (qwen-research)"

QWEN_IMAGE_21 = Candidate(
    key="qwen_image_2_1",
    label="Qwen-Image-2.1 + Fun ControlNet Union",
    family="videox_qwen21",
    modes=MODES,
    base=Weights("Qwen/Qwen-Image-2.1", "d26bb61231c349cf6b7896fa83353113880e1ba3",
                 ("model_index.json", "processor/*", "scheduler/*", "text_encoder/*", "transformer/*", "vae/*"),
                 33_131_601_593, QWEN_RESEARCH, False),
    control=Weights("alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union", "8a4702014d4dabb5f896fcba917e2ee0a961465f",
                    ("Qwen-Image-2.1-Fun-Controlnet-Union.safetensors",), 7_550_979_904, QWEN_RESEARCH, False),
    control_file="Qwen-Image-2.1-Fun-Controlnet-Union.safetensors",
    prompt_format="natural",
    steps=40,                                   # ControlNet card: all samples at num_inference_steps = 40
    guidance={"true_cfg_scale": 1.0},           # card: CFG-distilled, guidance_scale = 1.0 (one pass per step)
    uses_negative_prompt=False,                 # pipeline ignores a negative prompt when true_cfg_scale <= 1
    dtype="bfloat16",
    memory_mode="model_cpu_offload",
    strength_kw="control_context_scale",
    default_strength=1.0,                       # card: "1.0 is the value the adapter expects"
    both_controls="composite",
    character_reference=None,
    lora_script="train_dreambooth_lora_qwenimage21.py",
    vram=("transformer 14.23 GB + control branch 7.55 GB + Qwen3-VL text encoder 17.53 GB + VAE 1.35 GB "
          "(file sizes, HF API) = ~40.7 GB of bf16 weights, more than the A100's 40 GB. model_cpu_offload "
          "keeps one component on the GPU at a time: ~23 GB peak while denoising (inferred)."),
    loading=("VideoX-Fun: QwenImage21ControlTransformer2DModel.from_pretrained(<base>, subfolder='transformer', "
             "transformer_additional_kwargs from config/qwenimage21/qwenimage21_control.yaml), load the ControlNet "
             "file with strict=False, AutoencoderKLQwenImage21, Qwen3VLForConditionalGeneration + Qwen3VLProcessor, "
             "FlowMatchEulerDiscreteScheduler, QwenImage21ControlPipeline, apply_gpu_memory_mode."),
    unverified=(
        "model_cpu_offload on a 40 GB A100: the card recommends model_group_offload or "
        "model_cpu_offload_and_qfloat8; ~23 GB peak is our arithmetic. Fallback: memory_mode='model_group_offload'.",
        "Seconds per image: no number on the card; the first bake-off step measures it.",
        "Character reference image: the VideoX-Fun control pipeline drops the base model's reference-image "
        "path (its own comment: 'does not use the base ti2i conditioning path'), so the middle tier carries "
        "the character in text only for this candidate.",
        "LoRA: diffusers' DreamBooth script trains on the diffusers transformer; its module names "
        "(transformer_blocks.N.attn.to_q ...) match VideoX-Fun's file by file reading, and the merge is "
        "checked at run time (renderers.merge_lora_checked).",
    ),
    notes="Up to 10 reference images in the base pipeline, but not through the ControlNet pipeline.",
)

Z_IMAGE_TURBO = Candidate(
    key="z_image_turbo",
    label="Z-Image-Turbo + Fun ControlNet Union 2.1",
    family="videox_zimage",
    modes=MODES,
    base=Weights("Tongyi-MAI/Z-Image-Turbo", "f332072aa78be7aecdf3ee76d5c247082da564a6",
                 ("model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"),
                 32_848_305_533, "Apache-2.0", True),
    control=Weights("alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1", "5155fc56d17821007d6f62ac192c09e0f0e72016",
                    ("Z-Image-Turbo-Fun-Controlnet-Union-2.1-2602-8steps.safetensors",), 6_712_485_600,
                    "Apache-2.0", True),
    control_file="Z-Image-Turbo-Fun-Controlnet-Union-2.1-2602-8steps.safetensors",
    prompt_format="natural",
    steps=8,                                    # the file is 8-step distilled (card); the VideoX-Fun example runs 8
    guidance={"guidance_scale": 0.0},           # VideoX-Fun turbo control example: guidance_scale = 0.00
    uses_negative_prompt=False,                 # CFG off, so a negative prompt does nothing
    dtype="bfloat16",
    memory_mode="model_full_load",
    strength_kw="control_context_scale",
    default_strength=0.9,                       # VideoX-Fun example uses 0.90; card: optimal range 0.65 to 1.00
    both_controls="composite",
    character_reference=None,
    lora_script="train_dreambooth_lora_z_image.py",
    vram=("transformer 24.62 GB on disk is fp32 (~6.2B params, ~12.3 GB in bf16), Qwen3 text encoder 8.04 GB, "
          "VAE 0.17 GB, ControlNet file 6.71 GB: under ~28 GB in bf16, so model_full_load fits (inferred)."),
    loading=("VideoX-Fun: ZImageControlTransformer2DModel.from_pretrained(<base>, subfolder='transformer', "
             "transformer_additional_kwargs from config/z_image/z_image_control_2.1.yaml), ControlNet file with "
             "strict=False, AutoencoderKL, AutoTokenizer + Qwen3ForCausalLM, FlowMatchEulerDiscreteScheduler, "
             "ZImageControlPipeline, apply_gpu_memory_mode."),
    unverified=(
        "model_full_load: the example uses model_cpu_offload; ~28 GB is our arithmetic. Fallback: model_cpu_offload.",
        "The 2602 8-step file is the newest (card update 2026-02-26, adds gray control); its config is assumed "
        "to be z_image_control_2.1.yaml, which the 2.1 example pairs with this exact file name.",
        "Character reference image: the pipeline has no image-prompt input, so text only in the middle tier.",
        "LoRA on a step-distilled Turbo model with the plain flow-matching loss may soften the distillation; "
        "VideoX-Fun ships train_turbo_lora.sh doing the same, so it is accepted practice, not verified here.",
    ),
)

# ProMax: xinsir's newer union model, same repo with a _promax suffix (card: "12 control + 5 advanced
# editing"); its config has num_control_type 8 (openpose 0 and depth 1 unchanged). Sizes from the
# Hugging Face API 2026-12-19: 1,260 + 2,513,342,408 bytes. renderers.union_folder links the pair under
# the names diffusers' from_pretrained reads.
XINSIR_UNION = Weights("xinsir/controlnet-union-sdxl-1.0", "801a4a3fa3d4c936f4feea95b98607bc6726f80c",
                       ("config_promax.json", "diffusion_pytorch_model_promax.safetensors"), 2_513_343_668,
                       "Apache-2.0", True)
SDXL_VAE_FIX = Weights("madebyollin/sdxl-vae-fp16-fix", "207b116dae70ace3637169f1ddd2434b91b3a8cd",
                       ("config.json", "diffusion_pytorch_model.safetensors"), 334_643_869, "MIT", True)
# The middle tier's character reference for SDXL bases: IP-Adapter Plus, ViT-H image encoder.
IP_ADAPTER_PLUS = Weights("h94/IP-Adapter", "018e402774aeeddd60609b4ecdb7e298259dc729",
                          ("sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors", "models/image_encoder/config.json",
                           "models/image_encoder/model.safetensors"), 3_375_891_520, "Apache-2.0", True)
IP_ADAPTER_SCALE = 0.6      # inferred: the middle of the 0.5 to 0.7 range diffusers' IP-Adapter guide uses

SDXL_BASE = Candidate(
    key="sdxl_base",
    label="SDXL base 1.0 + xinsir ControlNet Union ProMax",
    family="sdxl_union",
    modes=("live_action",),
    base=Weights("stabilityai/stable-diffusion-xl-base-1.0", "462165984030d82259a11f4367a4eed129e94a7b",
                 ("model_index.json", "scheduler/*", "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
                  "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors", "tokenizer/*", "tokenizer_2/*",
                  "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors", "vae/config.json",
                  "vae/diffusion_pytorch_model.fp16.safetensors"),
                 6_941_187_536, "CreativeML Open RAIL++-M", True),
    control=XINSIR_UNION,
    control_file=None,
    extras=(SDXL_VAE_FIX,),
    prompt_format="natural",
    steps=30,                                   # ControlNetPlus multi-control example: num_inference_steps=30
    guidance={"guidance_scale": 5.0},           # diffusers SDXL default
    uses_negative_prompt=True,
    dtype="float16",
    memory_mode="cuda",
    strength_kw="controlnet_conditioning_scale",
    default_strength=1.0,                       # diffusers default; the ControlNetPlus scripts never change it
    both_controls="native",
    character_reference="ip_adapter_plus",
    lora_script="train_dreambooth_lora_sdxl.py",
    vram="UNet 5.14 GB + text encoders 1.64 GB + ControlNet 2.51 GB in fp16: ~10 GB (inferred), on the GPU.",
    loading=("diffusers: ControlNetUnionModel.from_pretrained(xinsir ProMax), AutoencoderKL (sdxl-vae-fp16-fix, SDXL's "
             "own VAE overflows in fp16), StableDiffusionXLControlNetUnionPipeline.from_pretrained(base, "
             "variant='fp16'), exactly as the diffusers union pipeline docstring."),
    unverified=("IP-Adapter Plus through the union ControlNet pipeline (middle tier): the pipeline takes "
                "ip_adapter_image like diffusers' other SDXL ControlNet pipelines; not run here.",
                "Prompts past CLIP's 77 tokens are encoded in chunks of up to 75 tokens split at commas and joined "
                "(renderers.chunk_prompt, the long-prompt method of the lpw pipeline the Animagine card uses); "
                "inferred to read the whole prompt, not measured against a cut one.",
                "ProMax loaded through diffusers' ControlNetUnionModel from a renamed copy of its config: the "
                "class reads num_control_type from the config (diffusers v0.43.0 source); not run here.",),
)

ANIMAGINE_XL_4 = Candidate(
    key="animagine_xl_4",
    label="Animagine XL 4.0 + xinsir ControlNet Union ProMax",
    family="sdxl_union",
    modes=("anime",),
    base=Weights("cagliostrolab/animagine-xl-4.0", "2b7c1b397761bf5bd3cc42e5b39ec99314a75a96",
                 ("model_index.json", "scheduler/*", "text_encoder/*", "text_encoder_2/*", "tokenizer/*",
                  "tokenizer_2/*", "unet/*", "vae/*"),
                 6_941_188_051, "CreativeML Open RAIL++-M", True),
    control=XINSIR_UNION,
    control_file=None,
    prompt_format="tags",
    steps=28,                                   # card (read 2026-10-15): 25 to 28, 28 recommended
    guidance={"guidance_scale": 5.0},           # card (read 2026-10-15): CFG 4 to 7, 5 recommended
    uses_negative_prompt=True,
    dtype="float16",                            # card: folder weights are already fp16
    memory_mode="cuda",
    strength_kw="controlnet_conditioning_scale",
    default_strength=1.0,
    both_controls="native",
    character_reference="ip_adapter_plus",
    lora_script="train_dreambooth_lora_sdxl.py",
    vram="SDXL in fp16 plus the union ControlNet: ~10 GB (inferred).",
    loading=("diffusers: as SDXL base, with Animagine's own VAE and the card's Euler Ancestral scheduler. The card's "
             "lpw custom pipeline (no 77-token limit) has no ControlNet version, so renderers.py encodes long "
             "prompts in comma-split chunks the same way."),
    unverified=("xinsir union on Animagine: the xinsir card says it works with other SDXL models; not measured.",
                "IP-Adapter Plus on Animagine (middle tier): trained on SDXL base; not measured on an anime model."),
)

CANDIDATES = {c.key: c for c in (QWEN_IMAGE_21, Z_IMAGE_TURBO, SDXL_BASE, ANIMAGINE_XL_4)}
SCHEDULERS = {"animagine_xl_4": "EulerAncestralDiscreteScheduler"}     # Animagine card: Euler a preferred
# The order the Colab run downloads them in: the slow, large ones first while the session is fresh.
RUN_ORDER = ("qwen_image_2_1", "z_image_turbo", "sdxl_base", "animagine_xl_4")


def get_candidate(key: str) -> Candidate:
    if key not in CANDIDATES:
        raise KeyError(f"unknown candidate {key!r}; pick one of {sorted(CANDIDATES)}")
    return CANDIDATES[key]


def candidates_for_mode(mode: str) -> list[Candidate]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    return [CANDIDATES[k] for k in RUN_ORDER if mode in CANDIDATES[k].modes]


def disk_plan() -> dict:
    """GB each candidate downloads, and the peak if one is kept at a time (the run deletes each after use)."""
    per = {k: c.download_gb for k, c in CANDIDATES.items()}
    return {"per_candidate_gb": per, "peak_one_at_a_time_gb": max(per.values()),
            "all_together_gb": round(sum(per.values()), 1), "ip_adapter_gb": IP_ADAPTER_PLUS.gb}
