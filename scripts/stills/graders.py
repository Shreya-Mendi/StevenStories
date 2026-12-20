"""
How a generated still is graded. Three measures:

1. Shot scale: did the image hit the planned ECS/CS/MS/FS/LS? grade_scale() hands the images to
   the shotcheck stage: the open vision-language reference grader now, the trained shotcheck model
   once it exists. Imported lazily, so this file never needs shotcheck's dependencies to load.
2. Prompt adherence: CLIPScore (Hessel et al. 2021), 100 * max(cos(image, text), 0) with an open
   CLIP through transformers. The main reference text is the shot's beat, the same for both prompt
   tiers, so the tier comparison is not graded against its own wording. CLIP reads at most 77 tokens.
3. Character consistency: the "Semantic Similarity" metric from the course's generative deck. For
   each recurring character, the mean pairwise cosine similarity of CLIP image embeddings across the
   shots that contain that character, scaled 0 to 100 (negative cosines count as 0, as in CLIPScore).
   Only CS, MS and FS shots count: an ECS is a hand or an object and in an LS the person is a few
   pixels tall. Caveat: whole-frame embeddings also reward a shared setting, so the evaluation also
   reports the same number for pairs of shots that share no character, as a floor to compare against.

The math is plain numpy so it can be tested without torch.
"""

import importlib
from itertools import combinations

import numpy as np

from scripts.stills.shot_list import COARSE, SCALES

CLIP_MODEL_ID = "openai/clip-vit-large-patch14"
CONSISTENCY_SCALES = ("CS", "MS", "FS")

# grader name -> module exposing grade_scale(image_paths) -> one label per path
SCALE_GRADERS = {
    "vlm_reference": "scripts.shotcheck.vlm_reference",
    "shotcheck": None,   # the trained shotcheck model, wired in once Track B ships it
}


# --- shot scale -------------------------------------------------------------------------------

def normalize_scale(pred) -> str | None:
    """A grader's answer to one of SCALES, or None if it cannot be read."""
    if isinstance(pred, dict):
        pred = pred.get("scale", pred.get("label"))
    if not isinstance(pred, str):
        return None
    p = pred.strip().upper()
    return p if p in SCALES else None


def grade_scale(image_paths, grader: str = "vlm_reference") -> list[str | None]:
    """Predicted shot scale per image, in input order. None where the grader gave no valid class."""
    if grader not in SCALE_GRADERS:
        raise KeyError(f"unknown scale grader {grader!r}; pick one of {sorted(SCALE_GRADERS)}")
    module_name = SCALE_GRADERS[grader]
    if module_name is None:
        raise NotImplementedError(f"scale grader {grader!r} is not wired in yet")
    module = importlib.import_module(module_name)
    paths = [str(p) for p in image_paths]
    preds = list(module.grade_scale(paths))
    if len(preds) != len(paths):
        raise ValueError(f"{module_name}.grade_scale returned {len(preds)} labels for {len(paths)} images")
    return [normalize_scale(p) for p in preds]


def scale_accuracy(preds: list[str | None], gold: list[str]) -> dict:
    """5-class and coarse (close/medium/wide) accuracy. Unreadable predictions count as wrong."""
    n = len(gold)
    if n == 0:
        return {"n": 0, "acc_5class": None, "acc_coarse": None, "unparsed": 0}
    exact = sum(p == g for p, g in zip(preds, gold))
    coarse = sum(p is not None and COARSE[p] == COARSE[g] for p, g in zip(preds, gold))
    return {"n": n, "acc_5class": exact / n, "acc_coarse": coarse / n,
            "unparsed": sum(p is None for p in preds)}


# --- embedding math ---------------------------------------------------------------------------

def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def clip_scores(image_emb: np.ndarray, text_emb: np.ndarray) -> np.ndarray:
    """Row-wise CLIPScore for matched (image, text) pairs: 100 * max(cos, 0)."""
    cos = np.sum(l2_normalize(image_emb) * l2_normalize(text_emb), axis=-1)
    return 100.0 * np.clip(cos, 0.0, None)


def mean_pairwise_similarity(emb: np.ndarray) -> float | None:
    """Mean over all pairs i<j of 100 * max(cos, 0). None with fewer than two embeddings."""
    emb = l2_normalize(emb)
    if len(emb) < 2:
        return None
    cos = emb @ emb.T
    i, j = np.triu_indices(len(emb), k=1)
    return float(100.0 * np.clip(cos[i, j], 0.0, None).mean())


def character_consistency(embeddings: dict[str, np.ndarray], shots: list[dict], characters: list[str],
                          scales=CONSISTENCY_SCALES) -> dict[str, dict]:
    """Per character: score (0-100), n_shots, n_pairs, over shots that contain them and were embedded."""
    out = {}
    for cid in characters:
        ids = [s["id"] for s in shots
               if cid in s["characters"] and s["scale"] in scales and s["id"] in embeddings]
        score = mean_pairwise_similarity(np.stack([embeddings[i] for i in ids])) if len(ids) >= 2 else None
        out[cid] = {"score": score, "n_shots": len(ids), "n_pairs": len(ids) * (len(ids) - 1) // 2}
    return out


def unrelated_pair_similarity(embeddings: dict[str, np.ndarray], shots: list[dict],
                              scales=CONSISTENCY_SCALES) -> float | None:
    """Floor for consistency: same metric over pairs from different scenes that share no character."""
    pool = [s for s in shots if s["characters"] and s["scale"] in scales and s["id"] in embeddings]
    sims = []
    for a, b in combinations(pool, 2):
        if a["scene_id"] != b["scene_id"] and not set(a["characters"]) & set(b["characters"]):
            ea, eb = l2_normalize(embeddings[a["id"]]), l2_normalize(embeddings[b["id"]])
            sims.append(max(float(ea @ eb), 0.0))
    return 100.0 * float(np.mean(sims)) if sims else None


# --- CLIP through transformers (Colab) --------------------------------------------------------

def _features(out):
    """transformers returns a tensor or a model output depending on version."""
    for name in ("image_embeds", "text_embeds", "pooler_output"):
        if hasattr(out, name) and getattr(out, name) is not None:
            return getattr(out, name)
    return out


class ClipEmbedder:
    """Open CLIP image and text embeddings, L2-normalized numpy arrays."""

    def __init__(self, model_id: str = CLIP_MODEL_ID, device: str = "cuda", batch_size: int = 16):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch, self.device, self.batch_size, self.model_id = torch, device, batch_size, model_id
        self.model = CLIPModel.from_pretrained(model_id).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)

    def images(self, paths) -> np.ndarray:
        from PIL import Image

        return self.pictures(Image.open(p).convert("RGB") for p in paths)

    def pictures(self, pictures) -> np.ndarray:
        """Embed PIL images (any iterable), loading at most one batch at a time."""
        rows, batch = [], []

        def flush():
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                rows.append(_features(self.model.get_image_features(**inputs)).float().cpu().numpy())
            batch.clear()

        for im in pictures:
            batch.append(im)
            if len(batch) == self.batch_size:
                flush()
        if batch:
            flush()
        return l2_normalize(np.concatenate(rows))

    def texts(self, texts) -> np.ndarray:
        rows = []
        for k in range(0, len(texts), self.batch_size):
            inputs = self.processor(text=list(texts[k:k + self.batch_size]), return_tensors="pt",
                                    padding=True, truncation=True, max_length=77).to(self.device)
            with self.torch.no_grad():
                rows.append(_features(self.model.get_text_features(**inputs)).float().cpu().numpy())
        return l2_normalize(np.concatenate(rows))
