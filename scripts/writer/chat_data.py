"""
Writer stage: packs -> token ids and labels for fine-tuning, with loss on the scenes only.

How the labels are built, and why this way:
  The model's own chat template renders the whole pack once. Each assistant scene is then found in
  the rendered text in order (str.find from the previous match), and only the tokens inside a scene,
  plus the one token right after it (the end-of-turn marker, so the model learns to stop), get labels.
  Everything else (system prompt, story header, cards, role markers, Qwen's empty <think> block) is
  -100, which the loss ignores. Nothing depends on how a template spells its role markers, so the same
  code serves Qwen and Gemma. A scene the template changed so it cannot be found raises an error
  rather than training on the prompt by accident.
"""

import json
from dataclasses import dataclass

import pandas as pd
import torch

from scripts.writer.pack import render_pack

IGNORE = -100


def render_text(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False)


def prompt_text(tokenizer, messages: list[dict]) -> str:
    """Everything up to the start of the last assistant turn, ready for generation."""
    kwargs = {"enable_thinking": False}
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    except TypeError:  # templates without the thinking switch
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def scene_spans(text: str, messages: list[dict]) -> list[tuple[int, int]]:
    """Character spans of every assistant message's content inside the rendered text."""
    spans, pos = [], 0
    for m in messages:
        if m["role"] != "assistant":
            continue
        content = m["content"].strip()
        start = text.find(content, pos)
        if start < 0:
            raise ValueError("assistant content not found in the rendered chat; the template changed it")
        spans.append((start, start + len(content)))
        pos = start + len(content)
    return spans


def tokenize_pack(tokenizer, messages: list[dict], max_len: int) -> dict:
    """{"input_ids", "labels", "truncated", "n_target_tokens"} for one pack."""
    text = render_text(tokenizer, messages)
    spans = scene_spans(text, messages)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    labels = [IGNORE] * len(ids)
    specials = set(tokenizer.all_special_ids)
    for start, end in spans:
        # A token that starts inside the scene belongs to it, even if it runs past the end (".\n").
        inside = [i for i, (a, b) in enumerate(offsets) if b > a and start <= a < end]
        if not inside:
            continue
        for i in inside:
            labels[i] = ids[i]
        # Then up to and including the end-of-turn special token, so the model learns to stop.
        j = inside[-1] + 1
        while j < len(ids) and j <= inside[-1] + 4:
            labels[j] = ids[j]
            if ids[j] in specials:
                break
            j += 1
    truncated = len(ids) > max_len
    ids, labels = ids[:max_len], labels[:max_len]
    return {"input_ids": ids, "labels": labels, "truncated": truncated,
            "n_target_tokens": sum(1 for l in labels if l != IGNORE)}


class PackSource:
    """Renders packs from the built writer data: films.jsonl, {split}_scenes.parquet, {split}_packs.parquet."""

    def __init__(self, data_dir, split: str, genres: dict):
        from pathlib import Path
        d = Path(data_dir)
        self.films = {}
        for line in open(d / "films.jsonl", encoding="utf-8"):
            f = json.loads(line)
            if f["split"] == split:
                self.films[f["imdb_id"]] = f
        scenes = pd.read_parquet(d / f"{split}_scenes.parquet",
                                 columns=["imdb_id", "scene_idx", "card", "target", "prev_tail", "keep"])
        self.scenes = scenes.set_index(["imdb_id", "scene_idx"]).sort_index()
        self.packs = pd.read_parquet(d / f"{split}_packs.parquet")
        self.genres = genres

    def messages(self, pack: pd.Series) -> list[dict]:
        film = self.films[pack["imdb_id"]]
        rows = self.scenes.loc[[(pack["imdb_id"], int(i)) for i in pack["scene_idxs"]]].reset_index()
        return render_pack(film, self.genres.get(pack["imdb_id"], {}).get("coarse", []), rows,
                           prev_tail=rows.iloc[0]["prev_tail"])


@dataclass
class Collator:
    """Right-pads a batch; padded positions are ignored by the loss and the attention mask."""
    pad_id: int

    def __call__(self, batch: list[dict]) -> dict:
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}
