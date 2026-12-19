"""
The video bake-off candidates: which open image-to-video models compete for animate's deep learning
tier, with the settings each one runs at on a 40 GB Colab A100.

Lineup from docs/decisions.md (2026-10-15). Every field below was checked on 2026-10-15 against the
model card, the repo's file list (Hugging Face API) or the diffusers main-branch docs. What could not
be confirmed from a primary page is listed in each entry's `unverified` and must be checked on the
first Colab run before any number from that model is reported.

Shared clip settings keep cost down and make the models comparable: 73 frames at 24 fps (~3.0 s),
~480p. 73 fits both frame rules in the lineup (4k + 1 for Wan and HunyuanVideo, 8k + 1 for LTX-2).
The A100 has no FP8 tensor cores, so every model computes in bf16; FP8 checkpoints would only save
memory. Wan2.2-I2V-A14B was dropped because its card needs 80 GB even with offload.

Nothing here imports torch or diffusers at module load. load() imports them, so the registry and
the prompt logic stay testable on the Mac.
"""

from dataclasses import dataclass, field

import numpy as np

from scripts.animate.camera_moves import LTX2_CAMERA_LORA, normalize_move
from scripts.animate.clips import to_uint8_frames

CLIP_FPS = 24
CLIP_FRAMES = 73  # ~3.0 s at 24 fps; 73 = 4 * 18 + 1 = 8 * 9 + 1
CLIP_SIZE = (832, 480)  # (width, height); both divisible by 32
LORA_SCALE = 1.0  # the only strength shown on the LTX-2 camera LoRA cards

# Same negative prompt for every model so the comparison is fair. "static" is deliberately not in
# it, since a static shot is one of the requested moves.
NEGATIVE_PROMPT = ("blurry, distorted, deformed, low quality, jittery, flickering, morphing, "
                   "watermark, text, subtitles")


@dataclass(frozen=True)
class VideoModel:
    key: str
    repo_id: str
    pipeline_class: str
    license: str
    card_url: str
    params: str
    width: int | None  # None: the pipeline picks the size from the image (HunyuanVideo-1.5 480p)
    height: int | None
    num_frames: int
    fps: int
    steps: int
    guidance_scale: float | None  # None: the pipeline's own guider config is used
    offload: str  # "model" (enable_model_cpu_offload) or "sequential" (enable_sequential_cpu_offload)
    vae_tiling: bool
    frame_rule: str
    camera_control: str  # "prompt" or "lora+prompt"
    install: str
    verified: tuple[str, ...]
    unverified: tuple[str, ...]
    call_kwargs: dict = field(default_factory=dict)


VIDEO_MODELS: dict[str, VideoModel] = {
    "wan22-ti2v-5b": VideoModel(
        key="wan22-ti2v-5b",
        repo_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        pipeline_class="WanImageToVideoPipeline",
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
            "needs diffusers from the main branch (card)",
            "VAE loaded in float32, pipeline in bfloat16 (card snippet)",
            "24 GB GPU with offload_model + t5_cpu, for the CLI generate.py, not diffusers (card)",
            "WanImageToVideoPipeline exists in diffusers main with an expand_timesteps option (docs)",
        ),
        unverified=(
            "WanImageToVideoPipeline for this repo: model_index.json names WanPipeline and the card "
            "has no diffusers image-to-video snippet; the class comes from the repo's pipeline tag",
            "832x480 is below the 720P the card targets; quality at 480p not checked",
            "4k+1 frame rule inferred from the 121-frame example",
        ),
    ),
    "hunyuan15-i2v-480p-distilled": VideoModel(
        key="hunyuan15-i2v-480p-distilled",
        repo_id="hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled",
        pipeline_class="HunyuanVideo15ImageToVideoPipeline",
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
        ),
        unverified=(
            "the community repo card itself only says 'License: other'; the territory terms come from "
            "the tencent/HunyuanVideo-1.5 LICENSE file",
            "73 frames: 4k+1 rule inferred, every example uses 121",
            "output size is chosen by the pipeline from the image aspect (inferred from the signature)",
        ),
    ),
    "ltx2-19b": VideoModel(
        key="ltx2-19b",
        repo_id="Lightricks/LTX-2",
        pipeline_class="LTX2ImageToVideoPipeline",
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
            "LTX2ImageToVideoPipeline on Lightricks/LTX-2: 30 steps, guidance 3.0, returns "
            "(video, audio) with return_dict=False (diffusers main docs)",
            "sequential CPU offload and VAE tiling to avoid OOM (card)",
            "seven camera LoRA repos and weight files, base_model Lightricks/LTX-2 (Hugging Face API)",
        ),
        unverified=(
            "camera LoRAs through diffusers load_lora_weights: the LoRA cards only show the "
            "ltx_pipelines CLI; diffusers documents load_lora_weights for the distilled LoRA of the "
            "same model, so the camera LoRAs are expected to load the same way",
            "fit on 40 GB: 19B in bf16 is ~38 GB of transformer weights alone (inferred from the "
            "parameter count), so model offload will not fit and sequential offload (slow) is used",
            "LoRA strength 1.0 is the only value on the cards, not a stated recommendation",
        ),
        call_kwargs={"frame_rate": float(CLIP_FPS)},
    ),
}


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


def camera_control_for(spec: VideoModel, move: str) -> dict:
    """How this model is told about the move: a LoRA (LTX-2, where one exists) or prompt text only."""
    move = normalize_move(move)
    lora = LTX2_CAMERA_LORA.get(move) if spec.camera_control == "lora+prompt" else None
    if lora is None:
        return {"mode": "prompt", "lora_repo": None, "lora_weight": None}
    return {"mode": "lora", "lora_repo": lora.repo_id, "lora_weight": lora.weight_name,
            "lora_scale": LORA_SCALE}


class DiffusersVideoGenerator:
    """Wraps one diffusers image-to-video pipeline behind the bake-off's generator interface:
    camera_control(move) -> dict and generate(image, prompt, move, seed) -> (n, h, w, 3) uint8."""

    def __init__(self, spec: VideoModel, pipe):
        self.spec = spec
        self.pipe = pipe
        self.name = spec.key
        self.fps = spec.fps
        self._loaded_loras: set[str] = set()
        self._lora_active = False

    @classmethod
    def load(cls, spec: VideoModel, moves=()) -> "DiffusersVideoGenerator":
        """Load the pipeline in bf16, load the camera LoRAs the shot list needs, then enable offload.

        LoRAs go in before offload is enabled, so the offload hooks wrap the adapted modules.
        """
        import diffusers
        import torch

        kwargs = {"torch_dtype": torch.bfloat16}
        if spec.key == "wan22-ti2v-5b":
            kwargs["vae"] = diffusers.AutoencoderKLWan.from_pretrained(
                spec.repo_id, subfolder="vae", torch_dtype=torch.float32)
        pipe = getattr(diffusers, spec.pipeline_class).from_pretrained(spec.repo_id, **kwargs)
        gen = cls(spec, pipe)
        for move in sorted({normalize_move(m) for m in moves}):
            gen._load_lora(move)
        if spec.offload == "sequential":
            pipe.enable_sequential_cpu_offload()
        elif spec.offload == "model":
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        if spec.vae_tiling:
            pipe.vae.enable_tiling()
        return gen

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

    def call_args(self, image, prompt: str, seed: int) -> dict:
        import torch

        spec = self.spec
        args = {
            "image": fit_image(image, (spec.width, spec.height)) if spec.width else fit_image(
                image, CLIP_SIZE),
            "prompt": prompt,
            "negative_prompt": NEGATIVE_PROMPT,
            "num_frames": spec.num_frames,
            "num_inference_steps": spec.steps,
            # CPU generator: the same seed gives the same noise whatever the offload mode.
            "generator": torch.Generator(device="cpu").manual_seed(int(seed)),
            "output_type": "np",
            **spec.call_kwargs,
        }
        if spec.width:
            args["width"], args["height"] = spec.width, spec.height
        if spec.guidance_scale is not None:
            args["guidance_scale"] = spec.guidance_scale
        return args

    def generate(self, image, prompt: str, move: str, seed: int) -> np.ndarray:
        move = normalize_move(move)
        if self.spec.camera_control == "lora+prompt":
            self._use_camera_lora(move)
        args = self.call_args(image, prompt, seed)
        if self.spec.pipeline_class == "LTX2ImageToVideoPipeline":
            video, _audio = self.pipe(**args, return_dict=False)
            frames = video[0]
        else:
            frames = self.pipe(**args).frames[0]
        return to_uint8_frames(frames)
