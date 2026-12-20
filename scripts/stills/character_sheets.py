"""
Character sheets: the pictures the deep tier's per-character LoRAs train on, and the middle tier's
character reference image. The winning model draws them itself from the character's description, so
no outside picture of anyone is used.

For each recurring character, SEEDS turnaround sheets (front, three-quarter and back view side by side
on a plain background) are rendered text only. Each sheet is cut into its three views (by DWPose
person boxes when it finds three figures, else into equal thirds), and the kept sheet is the most
self-consistent one: highest mean pairwise CLIP similarity between its own views, among sheets whose
CLIPScore against the description clears the same relative floor as the pick rule. A sheet whose views
disagree would teach the LoRA three different people.

The kept views become a DreamBooth training set: three 1024 x 1024 pictures (padded, never stretched)
with captions that start with the character's trigger word. DreamBooth (Ruiz et al. 2023) binds a rare
word to a subject from 3 to 5 pictures; the word goes back into every deep-tier prompt.

Layout: <out>/<slug>/<candidate>/<mode>/sheets/<CHARACTER>/sheet_<k>.png  (every try)
                                                         /train/{front,three-quarter,back}.png + metadata.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.stills.bakeoff import DEFAULT_OUT, candidate_dir, release, seed_for
from scripts.stills.evaluate import PROMPT_FLOOR
from scripts.stills.graders import mean_pairwise_similarity, people_records
from scripts.stills.models import get_candidate
from scripts.stills.prompts import ANIMAGINE_NEGATIVE, ANIMAGINE_QUALITY, STYLE_LEAD, negative_prompt
from scripts.stills.shot_list import ROOT, recurring_cast

VIEWS = ("front", "three-quarter", "back")
VIEW_TAGS = {"front": "facing viewer", "three-quarter": "three-quarter view", "back": "from behind"}
SEEDS = 4                   # sheets tried per character (inferred budget: 4 x 8 characters = 32 renders a mode)
TRAIN_SIZE = 1024


def trigger_word(char_key: str) -> str:
    """A rare made-up word per character (DreamBooth's 'sks'), distinct across characters."""
    return f"zq{char_key.lower()}"


def _count_tag(char: dict) -> str:
    if "no humans" in char.get("anime_tags", []):
        return "no humans"
    return {"female": "1girl", "male": "1boy"}.get(char.get("gender"), "solo")


def sheet_prompt(char: dict, mode: str, prompt_format: str, uses_negative: bool) -> dict:
    if prompt_format == "tags":
        tags = [_count_tag(char), "original", "safe", "multiple views", "reference sheet", "turnaround", "full body",
                "standing", "simple background", "grey background"] + list(char.get("anime_tags", []))
        tags = list(dict.fromkeys(tags))
        prompt = ", ".join(tags + [ANIMAGINE_QUALITY])
        neg = ANIMAGINE_NEGATIVE
    else:
        prompt = (f"{STYLE_LEAD[mode]} Character turnaround reference sheet of one character, {char['name']}: "
                  f"{char['description'].rstrip('.')}. The same character drawn three times side by side at the same "
                  "size: front view on the left, three-quarter view in the middle, back view on the right. Full body "
                  "from head to toe, standing in a neutral pose, plain light gray background, even soft light.")
        neg = negative_prompt(mode, prompt_format)
    return {"prompt": prompt, "negative_prompt": neg if uses_negative else None}


def caption(char_key: str, char: dict, view: str, prompt_format: str) -> str:
    if prompt_format == "tags":
        return ", ".join([trigger_word(char_key), _count_tag(char), *char.get("anime_tags", []), VIEW_TAGS[view],
                          "full body", "simple background"])
    return f"{trigger_word(char_key)}, {char['tag_noun']}, {view} view, full body, plain light gray background"


def split_panels(rgb: np.ndarray, people: list[dict]) -> list[np.ndarray]:
    """Three views, left to right: the three largest people's boxes if DWPose found three, else thirds."""
    h, w = rgb.shape[:2]
    if len(people) >= 3:
        big = sorted(people, key=lambda p: -(p["box"][3] - p["box"][1]))[:3]
        big.sort(key=lambda p: p["box"][0] + p["box"][2])
        out = []
        for p in big:
            x0, y0, x1, y1 = p["box"]
            pw, ph = x1 - x0, y1 - y0
            box = [max(0, x0 - 0.1 * pw), max(0, y0 - 0.05 * ph), min(1, x1 + 0.1 * pw), min(1, y1 + 0.05 * ph)]
            out.append(rgb[int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)])
        if all(o.shape[0] >= 32 and o.shape[1] >= 16 for o in out):
            return out
    third = w // 3
    return [rgb[:, i * third:(i + 1) * third] for i in range(3)]


def to_square(panel: np.ndarray, size: int = TRAIN_SIZE) -> Image.Image:
    """Pad to a square with the panel's own edge color, then resize: the figure is never stretched."""
    h, w = panel.shape[:2]
    edge = np.concatenate([panel[0], panel[-1], panel[:, 0], panel[:, -1]]).reshape(-1, 3)
    canvas = np.empty((max(h, w), max(h, w), 3), np.uint8)
    canvas[:] = np.median(edge, axis=0).astype(np.uint8)
    y, x = (canvas.shape[0] - h) // 2, (canvas.shape[1] - w) // 2
    canvas[y:y + h, x:x + w] = panel
    return Image.fromarray(canvas).resize((size, size), Image.LANCZOS)


def _portable(p: Path) -> str:
    """Relative to the project root when inside it, so a step result works on the next runtime."""
    p = Path(p).resolve()
    return p.relative_to(ROOT.resolve()).as_posix() if p.is_relative_to(ROOT.resolve()) else str(p)


def sheet_dir(out_root, slug: str, cand_key: str, mode: str, char_key: str) -> Path:
    return candidate_dir(out_root, slug, cand_key) / mode / "sheets" / char_key


def make_sheets(cand_key: str, mode: str, story: dict, graders, *, slug: str = "eval", out_root=DEFAULT_OUT,
                characters=None, seeds: int = SEEDS, renderer_factory=None, device: str = "cuda",
                memory_mode: str | None = None, log=print) -> dict:
    """Render, score and keep one sheet per recurring character; write each training set.

    Returns {character: {trigger, reference, train_dir, kept, sheets: [...]}}; resumable per picture."""
    from scripts.reference.people import main_people

    cand = get_candidate(cand_key)
    chars = characters or recurring_cast(story)
    renderer = None
    out = {}
    for ck in chars:
        char = story["characters"][ck]
        d = sheet_dir(out_root, slug, cand_key, mode, ck)
        d.mkdir(parents=True, exist_ok=True)
        p = sheet_prompt(char, mode, cand.prompt_format, cand.uses_negative_prompt)
        tried = []
        for k in range(seeds):
            path = d / f"sheet_{k}.png"
            seed = seed_for(f"sheet:{ck}:{k}")
            if not path.exists():
                if renderer is None:
                    from scripts.stills.renderers import load_renderer
                    renderer = (renderer_factory or load_renderer)(cand, device=device, memory_mode=memory_mode,
                                                                   character_reference=False, log=log)
                renderer({**p, "seed": seed}).save(path)
            rgb = np.asarray(Image.open(path).convert("RGB"))
            found = graders.people(rgb)
            keep = [q for q, m in zip(found, main_people(found) if found else []) if m]
            panels = split_panels(rgb, people_records(keep, rgb.shape[1], rgb.shape[0]))
            emb = graders.embedder.pictures([Image.fromarray(np.ascontiguousarray(q)) for q in panels])
            clip = float(100 * max(float(graders.embedder.images([path])[0] @ graders.embedder.texts([char["description"]])[0]), 0))
            tried.append({"k": k, "seed": seed, "path": path, "panels": panels, "people_found": len(keep),
                          "consistency": mean_pairwise_similarity(emb), "clip": round(clip, 3)})
        bar = PROMPT_FLOOR * max(t["clip"] for t in tried)
        best = max((t for t in tried if t["clip"] >= bar), key=lambda t: t["consistency"] or 0.0)
        train = d / "train"
        train.mkdir(exist_ok=True)
        with open(train / "metadata.jsonl", "w") as f:
            for view, panel in zip(VIEWS, best["panels"]):
                to_square(panel).save(train / f"{view}.png")
                f.write(json.dumps({"file_name": f"{view}.png", "text": caption(ck, char, view, cand.prompt_format)}) + "\n")
        out[ck] = {"trigger": trigger_word(ck), "reference": _portable(train / "front.png"), "train_dir": _portable(train),
                   "kept": best["k"], "split_by": "people" if best["people_found"] >= 3 else "thirds",
                   "floor": round(bar, 3),
                   "sheets": [{k_: v for k_, v in t.items() if k_ not in ("panels", "path")} for t in tried]}
        log(f"  sheet {ck}: kept #{best['k']} (consistency {best['consistency']:.1f}, clip {best['clip']:.1f})")
    (candidate_dir(out_root, slug, cand_key) / mode / "sheets" / "sheets.json").write_text(json.dumps(out, indent=1))
    renderer = None
    release()
    return out
