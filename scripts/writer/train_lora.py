"""
Writer stage, deep-learning tier: LoRA fine-tuning of the bake-off winner on packed acclaimed scenes.

Course concepts, in the order they appear below:
  - Transfer learning with parameter-efficient fine-tuning (LoRA): the base model stays frozen and every
    linear layer of its LANGUAGE model gets a trainable low-rank update W + (alpha / r) * B @ A, r = 16.
    B starts at zero, so a fresh adapter IS the base model: step 0 of training is the naive tier.
    Vision and audio towers of the multimodal checkpoints get no adapter (text in, text out).
  - QLoRA for the 27B candidate: the frozen base is stored in 4-bit NF4, the adapter trains in bf16.
  - Our own loss: summed NLL over scene tokens divided by the scene tokens in the WHOLE effective batch,
    so every token counts the same and 16 accumulated packs give the gradient of one batch of 16.
  - Learning rate is the hyperparameter that matters most: swept on a fixed subset (sweep()).
  - Warmup then cosine decay; gradient clipping at 1.0.
  - Early stopping on validation NLL per word, best adapter kept.

Every training run can stop and resume: the checkpoint holds the adapter, the optimizer, the RNG state,
the step and the history, and the data order is a pure function of (seed, step).

Used by run_writer: gate() -> sweep() -> run_training() (acclaimed arm, then the all-films arm).
"""

import json
import math
import re
import shutil
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from scripts.writer.chat_data import IGNORE, Collator, tokenize_pack
from scripts.writer.score import sequence_nll, words_in_targets

TOWERS = ("visual", "vision", "audio", "embed_vision", "embed_audio", "multi_modal", "mm_projector")


@dataclass
class TrainConfig:
    lr: float = 1e-4
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    batch_packs: int = 16          # packs per optimizer step (effective batch)
    micro_batch: int = 1           # packs per forward pass; 1 = no padding (safe for linear-attention layers)
    max_len: int = 4608            # pack p99 is 4,097 tokens (writer_pack_stats.json)
    max_steps: int | None = None   # None = one pass over the training packs
    warmup_frac: float = 0.05
    lr_floor: float = 0.1          # cosine decays to 10% of the peak
    max_grad_norm: float = 1.0
    eval_every: int = 50           # optimizer steps; 0 = no evaluation during the run
    patience: int = 3              # evaluations without improvement before stopping
    checkpoint_every: int = 50
    seed: int = 0
    quant4: bool = False
    grad_checkpointing: bool = True
    dtype: str = "bfloat16"


# --- data -----------------------------------------------------------------------------------

def encode_packs(tokenizer, source, packs, max_len: int) -> list[dict]:
    """Token ids, scene-only labels, and the scene word count (for NLL per word) of each pack."""
    out = []
    for _, p in packs.iterrows():
        msgs = source.messages(p)
        enc = tokenize_pack(tokenizer, msgs, max_len)
        out.append({"input_ids": np.asarray(enc["input_ids"], dtype=np.int32),
                    "labels": np.asarray(enc["labels"], dtype=np.int32),
                    "truncated": enc["truncated"], "n_target_tokens": enc["n_target_tokens"],
                    "words": words_in_targets(msgs), "pack": f"{p['imdb_id']}:{int(p['scene_idxs'][0])}"})
    return out


def batch_order(n: int, batch: int, steps: int, seed: int) -> np.ndarray:
    """Pack indices for every step, shape (steps, batch): seeded permutations, a new one per pass."""
    rng = np.random.default_rng(seed)
    need = steps * batch
    order = np.concatenate([rng.permutation(n) for _ in range(math.ceil(need / n))])[:need]
    return order.reshape(steps, batch)


# --- model ----------------------------------------------------------------------------------

def is_tower(name: str) -> bool:
    return any(seg.startswith(TOWERS) for seg in name.split("."))


def load_model(model_id: str, cfg: TrainConfig, device_map="auto"):
    """The checkpoint as a causal LM. Qwen3.5 multimodal checkpoints load as text-only Qwen3_5ForCausalLM
    (checked offline 2026-12-10 on a tiny copy: 0 missing weights, identical logits); Gemma 4 loads with
    its towers, which get no adapter. Any missing language-model weight is an error, never a warning."""
    from transformers import AutoModelForCausalLM
    kwargs = {"dtype": getattr(torch, cfg.dtype)}
    if cfg.quant4:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=getattr(torch, cfg.dtype))
    if device_map:
        kwargs["device_map"] = device_map
    model, info = AutoModelForCausalLM.from_pretrained(model_id, output_loading_info=True, **kwargs)
    missing = sorted(k for k in info["missing_keys"] if not is_tower(k))
    if missing:
        raise RuntimeError(f"{model_id}: {len(missing)} language weights missing as {type(model).__name__}, "
                           f"e.g. {missing[:3]}")
    model.config.use_cache = False
    return model, {"class": type(model).__name__, "params_total": sum(p.numel() for p in model.parameters()),
                   "quant4": cfg.quant4}


def lora_targets(model) -> list[str]:
    """Full names of every linear layer of the language model (not the towers, not the output head)."""
    return sorted(name for name, m in model.named_modules()
                  if isinstance(m, torch.nn.Linear) and not is_tower(name) and name.split(".")[-1] != "lm_head")


def add_lora(model, cfg: TrainConfig):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    targets = lora_targets(model)
    if cfg.quant4:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.grad_checkpointing)
    elif cfg.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    torch.manual_seed(cfg.seed)
    lcfg = LoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout, target_modules=targets,
                      bias="none", task_type="CAUSAL_LM")
    return get_peft_model(model, lcfg)


def adapter_state(model) -> dict:
    from peft import get_peft_model_state_dict
    return {k: v.detach().to("cpu", copy=True) for k, v in get_peft_model_state_dict(model).items()}


def set_adapter_state(model, state: dict) -> None:
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(model, state)


def param_counts(model) -> dict:
    trainable, total = model.get_nb_trainable_parameters()
    return {"trainable": int(trainable), "total": int(total), "trainable_pct": round(100 * trainable / total, 3)}


def input_device(model):
    return model.get_input_embeddings().weight.device


# --- loss, schedule, evaluation -------------------------------------------------------------

def nll_sum(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Summed NLL over labeled next tokens. Only labeled positions are upcast to float32."""
    shift_labels = labels[:, 1:]
    keep = shift_labels != IGNORE
    return torch.nn.functional.cross_entropy(logits[:, :-1][keep].float(), shift_labels[keep], reduction="sum")


def lr_at(step: int, total: int, cfg: TrainConfig) -> float:
    warmup = max(1, int(round(cfg.warmup_frac * total)))
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return cfg.lr * (cfg.lr_floor + (1 - cfg.lr_floor) * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate_nll(model, examples: list[dict], pad_id: int = 0) -> dict:
    """NLL per scene word and per scene token over packs that were not truncated."""
    was_training = model.training
    model.eval()
    usable = [e for e in examples if not e["truncated"]]
    collate, dev = Collator(pad_id), input_device(model)
    nll = 0.0
    for e in usable:
        nll += float(sequence_nll(model, {k: v.to(dev) for k, v in collate([e]).items()}).sum())
    words = sum(e["words"] for e in usable)
    tokens = sum(e["n_target_tokens"] for e in usable)
    if was_training:
        model.train()
    return {"nll_per_word": round(nll / max(1, words), 5), "nll_per_token": round(nll / max(1, tokens), 5),
            "n_packs": len(usable), "skipped_truncated": len(examples) - len(usable),
            "scene_words": words, "scene_tokens": tokens}


# --- checkpoints ----------------------------------------------------------------------------

def save_checkpoint(path: Path, model, opt, state: dict, best: dict | None) -> None:
    """Written to a temporary folder, then swapped in, so a crash mid-save never leaves half a checkpoint."""
    from safetensors.torch import save_file
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_file(adapter_state(model), str(tmp / "adapter.safetensors"))
    if best is not None:
        save_file(best, str(tmp / "best.safetensors"))
    torch.save(opt.state_dict(), tmp / "optimizer.pt")
    rng = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    torch.save(rng, tmp / "rng.pt")
    (tmp / "state.json").write_text(json.dumps(state, indent=1))
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)


def load_checkpoint(path: Path, model, opt) -> tuple[dict, dict | None]:
    from safetensors.torch import load_file
    set_adapter_state(model, load_file(str(path / "adapter.safetensors")))
    opt.load_state_dict(torch.load(path / "optimizer.pt", map_location="cpu", weights_only=False))
    rng = torch.load(path / "rng.pt", weights_only=False)
    torch.set_rng_state(rng["cpu"])
    if "cuda" in rng and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    best = load_file(str(path / "best.safetensors")) if (path / "best.safetensors").exists() else None
    return json.loads((path / "state.json").read_text()), best


# --- training -------------------------------------------------------------------------------

def run_training(model, train_set: list[dict], val_set: list[dict] | None, cfg: TrainConfig, out_dir: Path,
                 pad_id: int = 0, log=print, on_checkpoint=None, evaluate=evaluate_nll) -> dict:
    """Optimizer steps over train_set in a seeded order, resuming from out_dir/checkpoint if present.
    Returns the history, the best validation result, speed and memory. The best adapter is saved to
    out_dir/adapter (PEFT format, loadable with PeftModel.from_pretrained) with its sha256."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = cfg.max_steps or max(1, len(train_set) // cfg.batch_packs)
    order = batch_order(len(train_set), cfg.batch_packs, steps, cfg.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    collate, dev = Collator(pad_id), input_device(model)
    ckpt = out_dir / "checkpoint"
    state = {"step": 0, "history": [], "evals": [], "best": None, "best_step": None, "bad_evals": 0,
             "stopped_early": False, "train_seconds": 0.0, "tokens": 0, "scene_tokens": 0,
             "config": asdict(cfg), "steps_planned": steps}
    best = None
    if (ckpt / "state.json").exists():
        state, best = load_checkpoint(ckpt, model, opt)
        if state["config"] != json.loads(json.dumps(asdict(cfg))) or state["steps_planned"] != steps:
            raise ValueError(f"{ckpt} was written by a different run (config or step count differs); "
                             "delete it to start this run over")
        log(f"resumed at step {state['step']} of {steps}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model.train()

    while state["step"] < steps and not state["stopped_early"]:
        step = state["step"]
        batch = [train_set[i] for i in order[step]]
        denom = sum(e["n_target_tokens"] for e in batch)
        t0, loss_total = time.time(), 0.0
        for start in range(0, len(batch), cfg.micro_batch):
            b = {k: v.to(dev) for k, v in collate(batch[start:start + cfg.micro_batch]).items()}
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            loss = nll_sum(logits, b["labels"]) / denom
            loss.backward()
            loss_total += loss.detach().item()
            del logits, loss
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
        lr = lr_at(step, steps, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        opt.zero_grad(set_to_none=True)
        seconds = time.time() - t0
        state["step"] = step + 1
        state["train_seconds"] += seconds
        state["tokens"] += sum(len(e["input_ids"]) for e in batch)
        state["scene_tokens"] += denom
        state["history"].append({"step": step + 1, "lr": lr, "train_loss": round(loss_total, 5),
                                 "grad_norm": round(grad_norm, 4), "seconds": round(seconds, 3)})
        if (step + 1) % 10 == 0 or step + 1 == steps:
            log(f"step {step + 1}/{steps} loss {loss_total:.4f} lr {lr:.2e} "
                f"{state['tokens'] / max(state['train_seconds'], 1e-9):,.0f} tok/s")

        if val_set and cfg.eval_every and ((step + 1) % cfg.eval_every == 0 or step + 1 == steps):
            val = evaluate(model, val_set, pad_id)
            state["evals"].append({"step": step + 1, **val})
            if state["best"] is None or val["nll_per_word"] < state["best"]["nll_per_word"]:
                state["best"], state["best_step"], state["bad_evals"] = val, step + 1, 0
                best = adapter_state(model)
            else:
                state["bad_evals"] += 1
                state["stopped_early"] = state["bad_evals"] >= cfg.patience
            log(f"val at step {step + 1}: NLL/word {val['nll_per_word']} (best {state['best']['nll_per_word']} "
                f"at step {state['best_step']}){' -> early stop' if state['stopped_early'] else ''}")

        if cfg.checkpoint_every and ((step + 1) % cfg.checkpoint_every == 0) and state["step"] < steps:
            save_checkpoint(ckpt, model, opt, state, best)
            if on_checkpoint:
                on_checkpoint(ckpt)

    if best is not None:
        set_adapter_state(model, best)
    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    from scripts.writer.manifest import sha256
    result = {k: state[k] for k in ("step", "steps_planned", "best", "best_step", "stopped_early", "evals",
                                    "history", "config")}
    result.update(params=param_counts(model), adapter_dir=str(adapter_dir),
                  adapter_sha256=sha256(adapter_dir / "adapter_model.safetensors"),
                  train_seconds=round(state["train_seconds"], 1),
                  tokens_per_second=round(state["tokens"] / max(state["train_seconds"], 1e-9), 1),
                  scene_tokens_per_second=round(state["scene_tokens"] / max(state["train_seconds"], 1e-9), 1),
                  peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None)
    shutil.rmtree(ckpt, ignore_errors=True)
    return result


# --- the steps run_writer calls --------------------------------------------------------------

def gate(model, train_set: list[dict], val_set: list[dict], cfg: TrainConfig, out_dir: Path,
         pad_id: int = 0, log=print) -> dict:
    """One pass over ~200 packs. Passes if the training loss falls (last quarter of steps below the
    first quarter) AND val NLL per word beats the fresh adapter, which equals the base model because
    B starts at zero. Also measures training speed, which sets the full run's budget."""
    before = evaluate_nll(model, val_set, pad_id)
    run = run_training(model, train_set, None, replace(cfg, eval_every=0, checkpoint_every=0), out_dir, pad_id, log)
    after = evaluate_nll(model, val_set, pad_id)
    losses = [h["train_loss"] for h in run["history"]]
    k = max(1, len(losses) // 4)
    first, last = float(np.mean(losses[:k])), float(np.mean(losses[-k:]))
    passed = last < first and after["nll_per_word"] < before["nll_per_word"]
    return {"passed": passed, "train_loss_first_quarter": round(first, 4), "train_loss_last_quarter": round(last, 4),
            "val_before": before, "val_after": after, "steps": run["step"],
            "tokens_per_second": run["tokens_per_second"], "scene_tokens_per_second": run["scene_tokens_per_second"],
            "peak_gpu_gb": run["peak_gpu_gb"], "params": run["params"]}


def packs_for_hours(tokens_per_second: float, hours: float, mean_pack_tokens: float, batch_packs: int,
                    eval_share: float = 0.15) -> int:
    """How many packs one full run can train on in `hours`, keeping eval_share of the time for validation.
    Rounded down to whole optimizer steps."""
    packs = int(tokens_per_second * hours * 3600 * (1 - eval_share) / mean_pack_tokens)
    return max(batch_packs, packs // batch_packs * batch_packs)


def sweep(model, init_state: dict, train_set: list[dict], val_set: list[dict], cfg: TrainConfig,
          lrs: list[float], steps: int, out_dir: Path, pad_id: int = 0, log=print, done: dict | None = None) -> dict:
    """The same fresh adapter, the same packs in the same order, one learning rate at a time; scored by
    val NLL per word after `steps` steps. `done` holds results from an earlier session (skipped)."""
    results = dict(done or {})
    for lr in lrs:
        key = f"{lr:g}"
        if key in results:
            continue
        set_adapter_state(model, init_state)
        run = run_training(model, train_set, val_set, replace(cfg, lr=lr, max_steps=steps, eval_every=steps,
                                                             patience=10 ** 6), Path(out_dir) / f"lr_{key}", pad_id, log)
        results[key] = {"lr": lr, "val": run["best"], "final_train_loss": run["history"][-1]["train_loss"],
                        "tokens_per_second": run["tokens_per_second"]}
        log(f"sweep lr {key}: val NLL/word {run['best']['nll_per_word']}")
    winner = min(results.values(), key=lambda r: r["val"]["nll_per_word"])
    set_adapter_state(model, init_state)
    return {"by_lr": results, "chosen_lr": winner["lr"]}


def mean_pack_tokens(examples: list[dict]) -> float:
    return float(np.mean([len(e["input_ids"]) for e in examples]))


_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def slug(model_id: str) -> str:
    return _SAFE.sub("_", model_id.split("/")[-1]).lower()
