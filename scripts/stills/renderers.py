"""
Render one still: a loaded base model + ControlNet behind one call, render(request) -> PIL image.

A request is a dict:
    prompt, negative_prompt (or None), seed
    control: None for text only, else {"kind": "pose"|"depth"|"both", "images": [(name, PIL)], "strength": float}
    character_refs: [PIL] reference images of the characters in frame (middle tier, SDXL family only)

Three backends, one per family in models.py. The two VideoX-Fun ones follow the pinned example scripts
line for line (models.VIDEOX_FUN); the diffusers one follows the union pipeline's docstring:
  - text only on a ControlNet pipeline: control_context_scale = 0.0 switches the Fun control branch off
    (Qwen ControlNet card), and the xinsir union gets controlnet_conditioning_scale = 0.0, so the text-
    only arm runs the same weights and code path and differs only in the control.
  - character reference (SDXL family): IP-Adapter Plus, decoupled cross-attention. The UNet's
    cross-attention gets a second key/value projection that reads CLIP image features of the
    reference, added to the text cross-attention (Ye et al. 2023). It conditions identity without
    training anything of ours.
  - long prompts (SDXL family): CLIP's text encoders read 77 tokens and diffusers cuts the rest, which
    cut every round-one Animagine prompt (122 to 179 tokens, counted with the CLIP tokenizer). The
    prompt is split at commas into chunks of at most 75 tokens, each chunk is encoded on its own and
    the token embeddings are joined end to end. That works because the UNet reads text only through
    cross-attention, which attends over any number of tokens; the pooled embedding (SDXL's global
    text vector) comes from the first chunk, which holds the count, the characters and the shot size.
    Same method as the lpw pipeline the Animagine card uses; negatives are padded with empty chunks to
    the same length, since classifier-free guidance stacks the two.
  - LoRAs (deep tier): low-rank adaptation of the attention projections, W' = W + (alpha / r) B A.
    use_loras() switches the active set per shot: merged into (and unmerged from) the transformer for
    VideoX-Fun, where merge_lora_checked refuses a merge that changed nothing; diffusers adapters
    (load_lora_weights + set_adapters) for SDXL.

Peak VRAM and seconds are measured by the caller (bakeoff.py), not here.
Nothing in this file downloads anything at import time; everything heavy is imported inside functions.
"""

from __future__ import annotations

import os
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.colab_session import gpu_gb
from scripts.stills.models import (
    DIFFUSERS_VERSION, IP_ADAPTER_PLUS, IP_ADAPTER_SCALE, SCHEDULERS, VIDEOX_FUN, Candidate, Weights,
)

ROOT = Path(__file__).resolve().parents[2]
VIDEOX_DIR = Path(os.environ.get("VIDEOX_FUN_DIR", "/content/VideoX-Fun"))
XINSIR_MODE = {"pose": 0, "depth": 1}     # ControlNetPlus and ProMax: 0 openpose, 1 depth
SDXL_TOKENS = 77
CHUNK_TOKENS = SDXL_TOKENS - 2            # start and end tokens take two of the 77
# UNet, ControlNet and text encoders are ~10 GB in fp16 (inferred), and SDXL's VAE decodes in fp32 on top.
SDXL_OFFLOAD_BELOW_GB = 20.0
UNION_CACHE = Path(os.environ.get("UNION_CACHE", Path.home() / ".cache" / "almighty-steven" / "union"))


# --- weights -----------------------------------------------------------------------------------

def fetch(weights: Weights) -> Path:
    """Download only the files we need, at the pinned revision. Returns the snapshot folder."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(weights.repo_id, revision=weights.revision,
                                  allow_patterns=list(weights.allow_patterns)))


def union_folder(weights: Weights, snapshot: Path | None = None, cache: Path | None = None) -> Path:
    """The xinsir ProMax pair is stored as config_promax.json + diffusion_pytorch_model_promax.safetensors;
    from_pretrained reads config.json + diffusion_pytorch_model.safetensors. Link them under those names."""
    snapshot = Path(snapshot or fetch(weights))
    if "config_promax.json" not in weights.allow_patterns:
        return snapshot
    out = Path(cache or UNION_CACHE) / weights.revision
    out.mkdir(parents=True, exist_ok=True)
    for src, dst in (("config_promax.json", "config.json"),
                     ("diffusion_pytorch_model_promax.safetensors", "diffusion_pytorch_model.safetensors")):
        link = out / dst
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to((snapshot / src).resolve())
    return out


def box_mask(box, width: int, height: int) -> Image.Image:
    """White inside the box (left, top, right, bottom as fractions of the frame), black outside."""
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"not a box inside the frame: {box}")
    mask = Image.new("L", (width, height), 0)
    mask.paste(255, (round(x0 * width), round(y0 * height), round(x1 * width), round(y1 * height)))
    return mask


def chunk_prompt(prompt: str, count_tokens, limit: int = CHUNK_TOKENS) -> list[str]:
    """Split a prompt at commas into pieces of at most `limit` tokens (count_tokens excludes start/end).
    A single comma piece longer than the limit is split between words."""
    pieces = [p.strip() for p in prompt.split(",") if p.strip()]
    words = []
    for piece in pieces:
        if count_tokens(piece) <= limit - 1:
            words.append(piece)
            continue
        part = []
        for w in piece.split():
            if part and count_tokens(" ".join(part + [w])) > limit - 1:
                words.append(" ".join(part))
                part = []
            part.append(w)
        words.append(" ".join(part))
    chunks, current = [], []
    for piece in words:
        if current and count_tokens(", ".join(current + [piece])) > limit:
            chunks.append(", ".join(current))
            current = []
        current.append(piece)
    if current:
        chunks.append(", ".join(current))
    return chunks or [""]


# --- VideoX-Fun (Qwen-Image-2.1, Z-Image-Turbo) -----------------------------------------------

def ensure_videox_fun(dest: Path = VIDEOX_DIR, log=print) -> Path:
    """Clone VideoX-Fun at the pinned commit (once) and put it on sys.path."""
    dest = Path(dest)
    if not (dest / "videox_fun").exists():
        # blobless clone: history without file contents, then only the pinned commit's files are fetched
        subprocess.run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", VIDEOX_FUN["url"], str(dest)],
                       check=True)
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != VIDEOX_FUN["commit"] or not (dest / "videox_fun").exists():
        subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", VIDEOX_FUN["commit"]], check=True)
    if str(dest) not in sys.path:
        sys.path.insert(0, str(dest))
    log(f"VideoX-Fun at {VIDEOX_FUN['commit'][:10]} in {dest}")
    return dest


VIDEOX_CONFIG = {"videox_qwen21": "config/qwenimage21/qwenimage21_control.yaml",
                 "videox_zimage": "config/z_image/z_image_control_2.1.yaml"}
VIDEOX_EXCLUDE = {"videox_qwen21": ["img_in", "txt_in", "time_text_embed", "modulation"],    # from the examples
                  "videox_zimage": ["x_pad_token", "cap_pad_token"]}


def _weight_checksum(module, key: str) -> float | None:
    """Sum of the weight a LoRA key targets, or None if the path does not resolve."""
    obj = module
    for part in key.split(".lora_")[0].split("."):
        if not hasattr(obj, part):
            return None
        obj = getattr(obj, part)
    w = getattr(obj, "weight", None)
    return None if w is None else float(w.detach().float().sum().cpu())


def videox_lora_copy(lora_path: str | Path, out_dir: str | Path | None = None) -> tuple[Path, str]:
    """A copy of a diffusers DreamBooth LoRA that VideoX-Fun's merge reads, and one key to probe.

    diffusers saves keys as transformer.<module>.lora_A/B.weight; VideoX-Fun walks pipeline.transformer
    from the key, so 'transformer.' is dropped. An explicit .alpha per layer (from the file's PEFT
    metadata, else alpha = rank) makes the merge scale exactly alpha / rank, as in training."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    lora_path = Path(lora_path)
    state = {k.removeprefix("transformer."): v for k, v in load_file(str(lora_path)).items()}
    with safe_open(str(lora_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    alpha = None
    for key in ("peft_lora_alpha", "lora_alpha"):
        if key in meta:
            alpha = float(meta[key])
    for k in [k for k in state if ".lora_A." in k]:
        base = k.split(".lora_A.")[0]
        state.setdefault(base + ".alpha", torch.tensor(alpha if alpha is not None else float(state[k].shape[0])))
    out = Path(out_dir or lora_path.parent) / f"videox_{lora_path.stem}.safetensors"
    save_file({k: v.contiguous() for k, v in state.items()}, str(out))
    probe = next(k for k in state if ".lora_A." in k)
    return out, probe


def merge_lora_checked(pipeline, lora_path, weight: float, device, dtype, undo: bool = False, log=print):
    """VideoX-Fun merge_lora (or unmerge_lora) that refuses a merge which changed no weight: a key
    mismatch would otherwise render the deep tier silently without its LoRA."""
    from videox_fun.utils import merge_lora, unmerge_lora

    path, probe = videox_lora_copy(lora_path)
    before = _weight_checksum(pipeline.transformer, probe)
    if undo:
        pipeline = unmerge_lora(pipeline, str(path), weight, device=device, dtype=dtype)
    else:
        pipeline = merge_lora(pipeline, str(path), weight, device=device, dtype=dtype)
    after = _weight_checksum(pipeline.transformer, probe)
    if before is None or after is None or abs(after - before) < 1e-6:
        raise RuntimeError(f"LoRA {lora_path} did not change {probe.split('.lora_')[0]}: its keys do not match "
                           "this transformer, so the deep tier would render without it")
    log(f"LoRA {'unmerged' if undo else 'merged'}: {Path(lora_path).parent.name} x{weight}")
    return pipeline


class VideoXRenderer:
    """Qwen-Image-2.1 or Z-Image-Turbo with its Fun ControlNet Union, through VideoX-Fun."""

    def __init__(self, cand: Candidate, device: str = "cuda", memory_mode: str | None = None, log=print, **_):
        import torch
        from diffusers import FlowMatchEulerDiscreteScheduler
        from omegaconf import OmegaConf
        from safetensors.torch import load_file

        root = ensure_videox_fun(log=log)
        from videox_fun.utils import apply_gpu_memory_mode, get_image_latent

        self.cand, self.torch, self.device, self.get_image_latent = cand, torch, device, get_image_latent
        self.memory_mode = memory_mode or cand.memory_mode
        self.log, self.active = log, []
        self.dtype = dtype = getattr(torch, cand.dtype)
        base = str(fetch(cand.base))
        control_file = str(fetch(cand.control) / cand.control_file)
        config = OmegaConf.load(str(root / VIDEOX_CONFIG[cand.family]))
        extra = OmegaConf.to_container(config["transformer_additional_kwargs"])

        if cand.family == "videox_qwen21":
            from videox_fun.models import (AutoencoderKLQwenImage21, Qwen3VLForConditionalGeneration,
                                           Qwen3VLProcessor, QwenImage21ControlTransformer2DModel)
            from videox_fun.pipeline import QwenImage21ControlPipeline
            transformer = QwenImage21ControlTransformer2DModel.from_pretrained(
                base, subfolder="transformer", low_cpu_mem_usage=True, torch_dtype=dtype,
                transformer_additional_kwargs=extra).to(dtype)
            missing, unexpected = transformer.load_state_dict(load_file(control_file), strict=False)
            vae = AutoencoderKLQwenImage21.from_pretrained(base, subfolder="vae").to(dtype)
            processor = Qwen3VLProcessor.from_pretrained(base, subfolder="processor")
            text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(base, subfolder="text_encoder",
                                                                           torch_dtype=dtype)
            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(base, subfolder="scheduler")
            self.pipe = QwenImage21ControlPipeline(vae=vae, text_encoder=text_encoder, processor=processor,
                                                   transformer=transformer, scheduler=scheduler)
        else:
            from videox_fun.models import AutoencoderKL, AutoTokenizer, Qwen3ForCausalLM, ZImageControlTransformer2DModel
            from videox_fun.pipeline import ZImageControlPipeline
            transformer = ZImageControlTransformer2DModel.from_pretrained(
                base, subfolder="transformer", low_cpu_mem_usage=True, torch_dtype=dtype,
                transformer_additional_kwargs=extra).to(dtype)
            missing, unexpected = transformer.load_state_dict(load_file(control_file), strict=False)
            vae = AutoencoderKL.from_pretrained(base, subfolder="vae").to(dtype)
            tokenizer = AutoTokenizer.from_pretrained(base, subfolder="tokenizer")
            text_encoder = Qwen3ForCausalLM.from_pretrained(base, subfolder="text_encoder", dtype=dtype,
                                                            low_cpu_mem_usage=True)
            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(base, subfolder="scheduler")
            self.pipe = ZImageControlPipeline(vae=vae, tokenizer=tokenizer, text_encoder=text_encoder,
                                              transformer=transformer, scheduler=scheduler)
        # Every control-branch weight must load: a wrong config silently drops them (Qwen ControlNet card).
        dropped = [k for k in unexpected if "control" in k]
        if dropped:
            raise RuntimeError(f"{len(dropped)} ControlNet tensors did not fit the control transformer, e.g. {dropped[:3]}")
        self.load_report = {"missing_keys": len(missing), "unexpected_keys": len(unexpected)}
        log(f"{cand.key}: ControlNet loaded, {len(missing)} base keys not in the file (expected), "
            f"{len(unexpected)} unexpected")
        apply_gpu_memory_mode(self.pipe, self.memory_mode, device, dtype, exclude_module_name=VIDEOX_EXCLUDE[cand.family])

    def use_loras(self, loras: list[tuple[str, float]]) -> None:
        """Make exactly these LoRAs active: unmerge the previous set, merge the new one (each checked)."""
        loras = sorted(loras)
        if loras == self.active:
            return
        for path, weight in self.active:
            self.pipe = merge_lora_checked(self.pipe, path, weight, self.device, self.dtype, undo=True, log=self.log)
        self.active = []
        for path, weight in loras:
            self.pipe = merge_lora_checked(self.pipe, path, weight, self.device, self.dtype, log=self.log)
            self.active.append((path, weight))

    def __call__(self, request: dict) -> Image.Image:
        torch, cand = self.torch, self.cand
        h, w = cand.height, cand.width
        control = request.get("control")
        if control:
            (_, picture), = control["images"]               # one image: composite 'both' is built upstream
            control_image = self.get_image_latent(picture, sample_size=[h, w])[:, :, 0]
            strength = control["strength"]
        else:
            control_image, strength = None, 0.0             # control branch off
        gen = torch.Generator(device=self.device).manual_seed(int(request["seed"]))
        kwargs = dict(negative_prompt=" ", height=h, width=w, generator=gen, num_inference_steps=cand.steps,
                      control_image=control_image, control_context_scale=strength, **cand.guidance)
        with torch.no_grad():
            if cand.family == "videox_zimage":
                kwargs["image"] = torch.zeros([1, 3, h, w])                    # as the 2.1 turbo example
                kwargs["mask_image"] = torch.ones([1, 1, h, w]) * 255
                out = self.pipe(prompt=request["prompt"], **kwargs).images[0]
            else:
                out = self.pipe(request["prompt"], use_kv_cache=True, **kwargs).images[0]
        return out.convert("RGB")                           # Qwen-Image-2.1's VAE decodes RGBA


# --- diffusers SDXL + xinsir union (SDXL base, Animagine XL 4.0) -----------------------------

class SdxlUnionRenderer:
    def __init__(self, cand: Candidate, device: str = "cuda", character_reference: bool = False, log=print, **_):
        import diffusers
        import torch
        from diffusers import AutoencoderKL, ControlNetUnionModel, StableDiffusionXLControlNetUnionPipeline

        self.cand, self.torch, self.device = cand, torch, device
        dtype = getattr(torch, cand.dtype)
        controlnet = ControlNetUnionModel.from_pretrained(str(union_folder(cand.control)), torch_dtype=dtype)
        kwargs = {"controlnet": controlnet, "torch_dtype": dtype}
        for extra in cand.extras:                           # SDXL base: the fp16-safe VAE
            kwargs["vae"] = AutoencoderKL.from_pretrained(str(fetch(extra)), torch_dtype=dtype)
        if cand.key == "sdxl_base":
            kwargs["variant"] = "fp16"
        self.character_reference = character_reference
        if character_reference:
            # The "plus vit-h" adapter reads ViT-H image features (models/image_encoder), not the ViT-bigG
            # encoder in sdxl_models/, so the encoder is handed to the pipeline before the adapter loads.
            from transformers import CLIPVisionModelWithProjection
            ip = fetch(IP_ADAPTER_PLUS)
            kwargs["image_encoder"] = CLIPVisionModelWithProjection.from_pretrained(
                str(ip / "models" / "image_encoder"), torch_dtype=dtype)
        self.pipe = StableDiffusionXLControlNetUnionPipeline.from_pretrained(str(fetch(cand.base)), **kwargs)
        if cand.key in SCHEDULERS:
            self.pipe.scheduler = getattr(diffusers, SCHEDULERS[cand.key]).from_config(self.pipe.scheduler.config)
        if character_reference:
            self.pipe.load_ip_adapter(str(ip), subfolder="sdxl_models",
                                      weight_name="ip-adapter-plus_sdxl_vit-h.safetensors")
            self.pipe.set_ip_adapter_scale(IP_ADAPTER_SCALE)
        gb = gpu_gb() if device.startswith("cuda") else None
        if gb is not None and gb < SDXL_OFFLOAD_BELOW_GB:
            self.pipe.enable_model_cpu_offload()            # one part on the GPU at a time; same pictures
            log(f"{cand.label}: {gb:.1f} GB card, so its parts take turns on the GPU")
        else:
            self.pipe.to(device)
        self.adapters: dict[str, str] = {}

    def use_loras(self, loras: list[tuple[str, float]]) -> None:
        """Activate these character LoRAs (diffusers adapters, loaded once each), or none."""
        if not loras:
            if self.adapters:
                self.pipe.disable_lora()
            return
        for path, _ in loras:
            if path not in self.adapters:
                name = f"c{len(self.adapters)}"
                self.pipe.load_lora_weights(str(Path(path).parent), weight_name=Path(path).name, adapter_name=name)
                self.adapters[path] = name
        self.pipe.enable_lora()
        self.pipe.set_adapters([self.adapters[p] for p, _ in loras], adapter_weights=[w for _, w in loras])

    def prompt_tokens(self, prompt: str) -> int:
        return len(self.pipe.tokenizer(prompt).input_ids)

    def _count(self, text: str) -> int:
        return len(self.pipe.tokenizer(text, add_special_tokens=False).input_ids)

    def encode(self, prompt: str, negative: str | None) -> tuple[dict, int]:
        """Prompt embeddings for any prompt length: one encode_prompt call per chunk, joined on the token
        axis; pooled vectors from the first chunk. Returns (pipeline kwargs, number of chunks)."""
        torch = self.torch
        pos = chunk_prompt(prompt, self._count)
        neg = chunk_prompt(negative, self._count) if negative else [""]
        n = max(len(pos), len(neg))
        pos, neg = pos + [""] * (n - len(pos)), neg + [""] * (n - len(neg))
        parts = [self.pipe.encode_prompt(prompt=p, prompt_2=p, device=self.device, num_images_per_prompt=1,
                                         do_classifier_free_guidance=True, negative_prompt=q, negative_prompt_2=q)
                 for p, q in zip(pos, neg)]
        return {"prompt_embeds": torch.cat([x[0] for x in parts], dim=1),
                "negative_prompt_embeds": torch.cat([x[1] for x in parts], dim=1),
                "pooled_prompt_embeds": parts[0][2], "negative_pooled_prompt_embeds": parts[0][3]}, n

    def __call__(self, request: dict) -> Image.Image:
        torch, cand = self.torch, self.cand
        control = request.get("control")
        if control:
            images = [pic for _, pic in control["images"]]
            modes = [XINSIR_MODE[name] for name, _ in control["images"]]
            strength = control["strength"]
        else:   # union pipelines need a control image: a black one at scale 0 contributes nothing
            images, modes, strength = [Image.new("RGB", (cand.width, cand.height))], [XINSIR_MODE["depth"]], 0.0
        with torch.no_grad():
            embeds, request["prompt_chunks"] = self.encode(request["prompt"], request.get("negative_prompt"))
        request["prompt_cut"] = False
        kwargs = dict(control_image=images, control_mode=modes,
                      controlnet_conditioning_scale=strength, height=cand.height, width=cand.width,
                      num_inference_steps=cand.steps,
                      generator=torch.Generator(device=self.device).manual_seed(int(request["seed"])),
                      **embeds, **cand.guidance)
        if self.character_reference:
            refs = request.get("character_refs") or []
            # One adapter reads one image: the first recurring character in the shot's list (with two in
            # frame, the second is carried by the text only). IP-Adapter needs an image every call, so with
            # nobody in frame its scale goes to 0 for that render.
            self.pipe.set_ip_adapter_scale(IP_ADAPTER_SCALE if refs else 0.0)
            kwargs["ip_adapter_image"] = refs[0] if refs else Image.new("RGB", (224, 224))
            if refs and request.get("reference_box"):       # the reference acts only inside this part of the frame
                from diffusers.image_processor import IPAdapterMaskProcessor
                mask = box_mask(request["reference_box"], cand.width, cand.height)
                kwargs["cross_attention_kwargs"] = {"ip_adapter_masks": IPAdapterMaskProcessor().preprocess(
                    [mask], height=cand.height, width=cand.width)}
        request["prompt_tokens"] = self.prompt_tokens(request["prompt"])
        with torch.no_grad():
            return self.pipe(**kwargs).images[0]


def load_renderer(cand: Candidate, device: str = "cuda", memory_mode: str | None = None,
                  character_reference: bool = False, log=print):
    """The right backend for a candidate. character_reference is ignored where the pipeline has none."""
    if cand.family.startswith("videox"):
        return VideoXRenderer(cand, device=device, memory_mode=memory_mode, log=log)
    return SdxlUnionRenderer(cand, device=device, character_reference=character_reference and bool(cand.character_reference),
                             log=log)


COLAB_PACKAGES = [
    f"diffusers=={DIFFUSERS_VERSION}",      # SDXL union pipeline, IP-Adapter, the DreamBooth LoRA scripts' min version
    "transformers>=4.57",                   # Qwen3-VL (Qwen-Image-2.1's text encoder) needs 4.57
    "accelerate", "peft>=0.17", "datasets", "safetensors", "onnxruntime-gpu", "scipy", "pyarrow", "pytest",
    # what VideoX-Fun imports when its package loads (its requirements.txt minus onnxruntime, which would
    # replace onnxruntime-gpu, and gradio, which only its web UI uses)
    "omegaconf", "einops", "timm", "ftfy", "func_timeout", "sentencepiece", "librosa", "imageio",   # cv2 ships with Colab
]


def colab_packages() -> list[str]:
    """pip arguments for the Colab notebook's install cell (the notebook's line must match this list)."""
    return list(COLAB_PACKAGES)


# --- the CPU stand-in ------------------------------------------------------------------------

class FakeRenderer:
    """Deterministic stand-in for tests and the smoke run: no weights, no torch.

    It paints a flat color from the prompt and seed, then draws the control image over it at the
    requested strength, so a 'still' carries its control's structure and graders have something real
    to read. LoRA count and character references are recorded on the instance."""

    def __init__(self, cand: Candidate, character_reference: bool = False, **_):
        self.cand, self.character_reference, self.active, self.calls = cand, character_reference, [], []

    def use_loras(self, loras) -> None:
        self.active = sorted(loras)

    def __call__(self, request: dict) -> Image.Image:
        self.calls.append({k: request.get(k) for k in ("prompt", "negative_prompt", "seed")}
                          | {"control": (request.get("control") or {}).get("kind"),
                             "strength": (request.get("control") or {}).get("strength"),
                             "n_control_images": len((request.get("control") or {}).get("images") or []),
                             "character_refs": len(request.get("character_refs") or []),
                             "loras": [Path(p).parent.name for p, _ in self.active]})
        tone = zlib.crc32(f"{request['prompt']}|{request['seed']}".encode())
        canvas = np.empty((self.cand.height, self.cand.width, 3), np.uint8)
        canvas[:] = (tone & 255, (tone >> 8) & 255, (tone >> 16) & 255)
        control = request.get("control")
        if control:
            pic = np.asarray(control["images"][-1][1].convert("RGB").resize((self.cand.width, self.cand.height)), np.float32)
            a = float(min(max(control["strength"], 0.0), 1.0))
            canvas = (canvas * (1 - a) + pic * a).astype(np.uint8)
        return Image.fromarray(canvas)


def fake_factory(made: list | None = None):
    """renderer_factory for tests: records every renderer it builds."""
    def factory(cand, **kwargs):
        r = FakeRenderer(cand, **kwargs)
        if made is not None:
            made.append(r)
        return r
    return factory
