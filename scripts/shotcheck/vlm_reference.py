"""
Shotcheck reference rows: zero-shot shot scale from open vision-language models (runs on Colab).

Two jobs. (1) Reference rows in the shotcheck table, next to the naive, classical and ResNet
models. (2) The grader for Track C's generated images: grade_scale(image_paths) -> labels.

Models (cards checked on Hugging Face):
  vlm_qwen3vl  Qwen/Qwen3-VL-8B-Instruct, apache-2.0 (2026-10-15). A general VLM: no shot training.
  vlm_shotvl   Vchitect/ShotVL-7B, apache-2.0 (2026-10-16). Qwen2.5-VL-7B fine-tuned by the ShotBench
               authors on ShotQA; its card reports 81.2 shot-size accuracy on ShotBench, vs 69.1
               for its own base model. Caveat: ShotBench is its home benchmark.

Both get the same question, in ShotBench's own 7-option format (the vocabulary ShotVL was trained
on), and the chosen option is mapped to our 5 classes with labels.SHOTBENCH_TO_SCALE5. Answers that
name no option are UNPARSED and scored as wrong, never dropped, so every row has the same n.

Instrument check: replicate_shotbench() re-asks ShotBench's original 4-option shot-size questions.
If ShotVL does not land near its published 81.2 here, the prompt or image handling is wrong, and
none of this module's numbers should be trusted until it does.
"""

import json
import os
import re
import time

import numpy as np

from scripts.shotcheck.frames import load_frame, resolve_frame
from scripts.shotcheck.labels import SHOTBENCH_TO_SCALE5, UNPARSED
from scripts.shotcheck.make_dataset import SHOTBENCH, SHOTBENCH_IMAGES, load_split, shotbench_path, shotbench_questions
from scripts.shotcheck.scorecard import PRED_DIR, score, write_predictions
from scripts.shotcheck.frames import data_root

VLMS = {
    "vlm_qwen3vl": {"model_id": "Qwen/Qwen3-VL-8B-Instruct", "license": "apache-2.0",
                    "published_shotbench_shot_size": None},
    "vlm_shotvl": {"model_id": "Vchitect/ShotVL-7B", "license": "apache-2.0",
                   "published_shotbench_shot_size": 81.2},
}
DEFAULT_GRADER = "vlm_shotvl"
MAX_SIDE = 768          # long side in px; shot scale needs layout, not fine detail
BATCH_SIZE = 8
# 64 cut answers off (A100 run 2026-12-10): ShotVL usually explains before it names an option, and 9 of
# the 24 replication answers that named no option stopped mid-sentence at 64 tokens. Each run now
# reports how many answers still hit this limit (DIAG["hit_limit"]).
MAX_NEW_TOKENS = 256
RUN_TAG = f"t{MAX_NEW_TOKENS}"   # names the Colab steps, so a new limit reruns them on its own

SEVEN = ["Extreme Close Up", "Close Up", "Medium Close Up", "Medium", "Medium Wide", "Wide", "Extreme Wide"]
LETTERS = "ABCDEFG"


def mc_prompt(question: str, options: dict[str, str]) -> str:
    """ShotBench-style multiple choice: question, lettered options, pick one."""
    lines = [question, "Options:"] + [f"{k}. {v}" for k, v in options.items()]
    lines.append("Please select the most likely answer from the options above. Answer with the option letter.")
    return "\n".join(lines)


SEVEN_OPTIONS = dict(zip(LETTERS, SEVEN))
PROMPT = mc_prompt("What's the shot size of this shot?", SEVEN_OPTIONS)


# --- parsing the answer ---------------------------------------------------------------------

def parse_choice(text: str, options: dict[str, str]) -> str | None:
    """The option the model chose, as its text ("Medium Wide"), or None.

    The last option name mentioned wins (a model may restate the question first); longer names are
    matched before their prefixes ("Medium Close Up" before "Medium"). Failing that, a bare letter.
    """
    names = sorted(options.values(), key=len, reverse=True)
    hits = list(re.finditer("|".join(re.escape(n) for n in names), text, re.I))
    if hits:
        found = hits[-1].group(0).lower()
        return next(v for v in options.values() if v.lower() == found)
    letters = re.findall(rf"(?:^|[\s(])([{''.join(options)}])(?=[\s.):]|$)", text.strip())
    return options[letters[-1]] if letters else None


def parse_label(text: str) -> str:
    """A 7-option answer mapped to our 5 classes, or UNPARSED."""
    choice = parse_choice(text, SEVEN_OPTIONS)
    return SHOTBENCH_TO_SCALE5[choice] if choice else UNPARSED


# --- the model ------------------------------------------------------------------------------

_LOADED = {}
# Per-run diagnostics, filled by ask(): answers that hit MAX_NEW_TOKENS without an end token, and the
# raw tokens (special tokens kept) of every answer that decoded to an empty string. The 2026-12-10
# replication had 42 empty answers and no way to see what the model had emitted.
DIAG = {"answers": 0, "hit_limit": 0, "empty": []}


def reset_diag() -> None:
    DIAG.update(answers=0, hit_limit=0, empty=[])


def load_vlm(model_id: str):
    """(model, processor), loaded once per process. Imports torch and transformers lazily."""
    if model_id not in _LOADED:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto").eval()
        processor = AutoProcessor.from_pretrained(model_id)
        processor.tokenizer.padding_side = "left"   # batched generation pads on the left
        _LOADED[model_id] = (model, processor)
    return _LOADED[model_id]


def _image(path, max_side: int = MAX_SIDE):
    from PIL import Image
    image = Image.fromarray(load_frame(path))
    image.thumbnail((max_side, max_side))
    return image


def ask(image_paths: list, prompts: list[str], model: str = DEFAULT_GRADER, batch_size: int = BATCH_SIZE,
        max_side: int = MAX_SIDE) -> list[str]:
    """Raw answers, one per (image, prompt) pair."""
    import torch
    vlm, processor = load_vlm(VLMS[model]["model_id"])
    answers = []
    for start in range(0, len(image_paths), batch_size):
        conversations = [[{"role": "user", "content": [
            {"type": "image", "image": _image(p, max_side)},
            {"type": "text", "text": q},
        ]}] for p, q in zip(image_paths[start:start + batch_size], prompts[start:start + batch_size])]
        # padding / return_tensors go in processor_kwargs: passed loose, transformers 5.x warns on every
        # batch (it still applies them; checked in processing_utils.py, 2026-10-16).
        inputs = processor.apply_chat_template(conversations, tokenize=True, add_generation_prompt=True,
                                               return_dict=True,
                                               processor_kwargs={"padding": True, "return_tensors": "pt"}).to(vlm.device)
        with torch.inference_mode():
            out = vlm.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        generated = out[:, inputs["input_ids"].shape[1]:]
        eos = vlm.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        for path, row, text in zip(image_paths[start:start + batch_size], generated,
                                   processor.batch_decode(generated, skip_special_tokens=True)):
            text = text.strip()
            DIAG["answers"] += 1
            DIAG["hit_limit"] += not any(int(t) in eos for t in row)
            if not text:
                DIAG["empty"].append({"image": str(path),
                                      "tokens": processor.tokenizer.decode(row, skip_special_tokens=False)[:300]})
            answers.append(text)
    return answers


def diag_summary() -> dict:
    return {"answers": DIAG["answers"], "hit_token_limit": DIAG["hit_limit"], "empty_answers": len(DIAG["empty"])}


def save_empty_answers(name: str) -> None:
    """Raw tokens of the empty answers, next to the predictions; read this first when empties appear."""
    if DIAG["empty"]:
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        (PRED_DIR / f"{name}_empty_answers.json").write_text(json.dumps(DIAG["empty"], indent=1))


def grade_scale(image_paths: list, model: str = DEFAULT_GRADER, return_raw: bool = False, **kw):
    """Shot-scale label (one of SCALE5, or UNPARSED) for each image path."""
    raw = ask(list(image_paths), [PROMPT] * len(image_paths), model, **kw)
    labels = [parse_label(a) for a in raw]
    return (labels, raw) if return_raw else labels


# --- instrument check -----------------------------------------------------------------------

def replicate_shotbench(model: str = "vlm_shotvl", limit: int | None = None) -> dict:
    """ShotBench's original 4-option shot-size questions, scored on the letter, as in the paper."""
    from src.almighty.runlog import save_results
    sdir = data_root() / SHOTBENCH["dir"]
    qs = shotbench_questions(sdir / "test.tsv")
    if limit:
        qs = qs.head(limit)
    paths = [sdir / SHOTBENCH_IMAGES / shotbench_path(p) for p in qs["path"]]
    options = [json.loads(o) for o in qs["options"]]
    reset_diag()
    raw = ask(paths, [mc_prompt(q, o) for q, o in zip(qs["question"], options)], model)
    chosen = [parse_choice(a, o) for a, o in zip(raw, options)]
    correct = [c is not None and c == o[str(ans).strip()] for c, o, ans in zip(chosen, options, qs["answer"])]
    acc = round(100 * float(np.mean(correct)), 1)
    published = VLMS[model]["published_shotbench_shot_size"]
    metrics = {"accuracy_pct": acc, "published_pct": published, "n": len(qs),
               "unparsed": sum(c is None for c in chosen), **diag_summary()}
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    save_empty_answers(f"{model}_shotbench_replication")
    qs.assign(raw_answer=raw, chosen=chosen, correct=correct).to_csv(
        PRED_DIR / f"{model}_shotbench_replication_raw.csv", index=False)   # read this first when debugging
    if not limit:
        save_results(f"shotcheck_{model}_shotbench_replication", stage="shotcheck", model=model,
                     split="shotbench_original_4_option", n={"questions": len(qs)}, metrics=metrics,
                     code_files=["scripts/shotcheck/vlm_reference.py", "scripts/shotcheck/make_dataset.py"],
                     extra={"model_id": VLMS[model]["model_id"], "max_side": MAX_SIDE,
                            "max_new_tokens": MAX_NEW_TOKENS})
    print(f"{model} on ShotBench shot size (4-option): {acc}% (published: {published}), "
          f"unparsed {metrics['unparsed']} (empty {metrics['empty_answers']}, "
          f"hit the {MAX_NEW_TOKENS}-token limit {metrics['hit_token_limit']})")
    return metrics


# --- prediction files for evaluate ----------------------------------------------------------

def main(model: str = DEFAULT_GRADER, splits=("test", "shotbench"), limit: int | None = None):
    """Grade each split and save predictions for evaluate. With limit, a smoke run that saves nothing."""
    limit = limit or (int(os.environ["SHOTCHECK_VLM_LIMIT"]) if os.environ.get("SHOTCHECK_VLM_LIMIT") else None)
    out = {}
    for split in splits:
        df = load_split(split)
        if limit:
            df = df.head(limit)
        t0 = time.time()
        reset_diag()
        preds, raw = grade_scale([resolve_frame(p) for p in df["path"]], model=model, return_raw=True)
        seconds = time.time() - t0
        metrics = score(list(df["label5"]), preds)
        print(f"{model} on {split}: macro-F1 {metrics['scale5']['macro_f1']} (5-class), "
              f"{metrics['scale3']['macro_f1']} (3-class), unparsed {metrics['scale5']['n_unparsed']}, "
              f"{diag_summary()}")
        out[split] = metrics
        if limit:
            continue
        vlm, _ = load_vlm(VLMS[model]["model_id"])
        meta = {**VLMS[model], "prompt": PROMPT, "max_side": MAX_SIDE, "batch_size": BATCH_SIZE,
                "max_new_tokens": MAX_NEW_TOKENS, "params": {"total": int(sum(p.numel() for p in vlm.parameters()))},
                "ms_per_image_end_to_end": round(seconds / len(df) * 1000, 3), "device": str(vlm.device),
                **diag_summary()}
        save_empty_answers(f"{model}_{split}")
        write_predictions(model, df, preds, meta, split=split)
        df.assign(pred=preds, answer=raw).to_csv(PRED_DIR / f"{model}_raw_{split}.csv", index=False)
    return out


if __name__ == "__main__":
    main()
