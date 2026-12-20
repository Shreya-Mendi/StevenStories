"""
How a generated still is graded. Five measures (plan v2, "Stills"):

1. Shot-size match: did the still hit the planned size? Graded by our own shotcheck ResNet-50s
   (transfer learning, fine-tuned in full): live-action at 5 classes with
   models/shotcheck_resnet50_full.pt (test macro-F1 0.8574 at 5 classes, n=514,
   data/outputs/shotcheck_test_summary.json); anime at 3 classes (close / medium / wide) with
   models/shotcheck_anime_resnet50_full_la_lr9e-05.pt (anime test macro-F1 0.8309 at 3 classes,
   n=74, data/outputs/shotcheck_anime_test_summary.json), because the anime grader is only trusted
   at 3 classes (plan, Data). The 3-class answer sums the 5 softmax probabilities per coarse class
   rather than mapping the top 5-class label, so "half CS, half MS" does not become a confident close.
   The older VLM path (grade_scale) is kept as a reference grader.
2. Pose agreement: did the control hold? PCK-style, defined in pose_agreement().
3. Prompt match: CLIPScore (Hessel et al. 2021), 100 * max(cos(image, text), 0) with CLIP ViT-L/14.
   The reference text is the shot's beat, the same for every tier and model, so no tier is graded
   against its own wording. CLIP reads at most 77 tokens.
4. Character identity across shots: the "Semantic Similarity" metric from the course's generative
   deck. For each recurring character, the mean pairwise cosine of CLIP image embeddings of that
   character's CROP (the largest person DWPose finds, in shots where the plan has exactly that one
   character), 0 to 100. Crops, as the plan says, because whole frames also reward a shared setting.
   The whole-frame version over CS, MS and FS shots is kept next to it, with the same number over
   pairs that share no character reported as its floor.
5. Seconds per image and peak VRAM, recorded by the render loop (bakeoff.py).

framing_check() turns measure 1 into the app's plain words ("matches the planned close-up", "looks
wider than planned"), with model uncertainty said in words, never as a raw score.

The math is plain numpy so it can be tested without torch; torch, CLIP and ONNX load lazily.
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


# --- 1. shot-size match with the shotcheck ResNets --------------------------------------------

SHOT_SIZE_CHECKPOINTS = {
    "live_action": "models/shotcheck_resnet50_full.pt",
    "anime": "models/shotcheck_anime_resnet50_full_la_lr9e-05.pt",
}
COARSE_CLASSES = ("close", "medium", "wide")
GRADED_CLASSES = {"live_action": SCALES, "anime": COARSE_CLASSES}
SCALE_NAMES = {"ECS": "extreme close-up", "CS": "close-up", "MS": "medium shot", "FS": "full shot",
               "LS": "long shot", "close": "close shot", "medium": "medium shot", "wide": "wide shot"}
UNSURE_BELOW = 0.5          # top probability under this is said as "hard to call" in the app


def checkpoint_head(ckpt: dict) -> int:
    """Classes in a shotcheck checkpoint's head, refusing any mismatch between the head's weights,
    its class list and the 5 shot sizes (a past bug built a 2-class head for a 6-class checkpoint)."""
    n_head = int(ckpt["state_dict"]["fc.weight"].shape[0])
    n_bias = int(ckpt["state_dict"]["fc.bias"].shape[0])
    classes = list(ckpt["classes"])
    if not (n_head == n_bias == len(classes)):
        raise ValueError(f"head has {n_head} outputs and {n_bias} biases but the checkpoint lists {len(classes)} classes")
    if classes != list(SCALES):
        raise ValueError(f"checkpoint classes {classes} are not the shot sizes {list(SCALES)}")
    return n_head


def coarse_probs(probs5: np.ndarray) -> np.ndarray:
    """(n, 5) probabilities over ECS..LS -> (n, 3) over close, medium, wide (sums, not a relabel)."""
    p = np.asarray(probs5, dtype=np.float64)
    return np.stack([p[:, 0] + p[:, 1], p[:, 2], p[:, 3] + p[:, 4]], axis=1)


def grade_from_probs(probs5: np.ndarray, mode: str) -> list[dict]:
    """One record per image: the 5-class answer, the answer at the mode's graded level, its confidence."""
    probs5 = np.asarray(probs5, dtype=np.float64)
    graded = probs5 if mode == "live_action" else coarse_probs(probs5)
    names = GRADED_CLASSES[mode]
    out = []
    for p5, pg in zip(probs5, graded):
        order = np.argsort(-pg)
        out.append({"pred5": SCALES[int(np.argmax(p5))], "probs5": [round(float(x), 4) for x in p5],
                    "pred": names[int(order[0])], "runner_up": names[int(order[1])],
                    "confidence": round(float(pg[order[0]]), 4)})
    return out


def planned_label(scale: str, mode: str) -> str:
    return scale if mode == "live_action" else COARSE[scale]


def shot_size_match(planned_scale: str, grade: dict, mode: str) -> bool:
    return grade["pred"] == planned_label(planned_scale, mode)


class ShotSizeGrader:
    """The mode's shotcheck ResNet-50 on generated stills. Torch loads here, not at import."""

    def __init__(self, mode: str, checkpoint: str | None = None, device: str | None = None, batch_size: int = 32):
        import torch

        from scripts.shotcheck import train_deep_learning as T

        self.mode, self.torch, self.batch_size = mode, torch, batch_size
        self.checkpoint = checkpoint or SHOT_SIZE_CHECKPOINTS[mode]
        ckpt = T.read_checkpoint(self.checkpoint)
        n = checkpoint_head(ckpt)
        net = T.build_model(ckpt["config"]["freeze"], pretrained=False, n_classes=n)
        if net.fc.out_features != n:
            raise ValueError(f"built a {net.fc.out_features}-class head for a {n}-class checkpoint")
        net.load_state_dict(ckpt["state_dict"])
        self.device = torch.device(device) if device else T.pick_device()
        self.net = net.to(self.device).eval()
        self.transform = T.build_transforms(ckpt["config"]["image_size"], train=False)
        self.sha256 = T.file_sha256(T.model_path(self.checkpoint))
        self.n_classes = n

    def probs(self, paths) -> np.ndarray:
        """Softmax over the 5 sizes, with the training preprocessing (load_frame trims black bars)."""
        from PIL import Image

        from scripts.shotcheck.frames import load_frame

        rows = []
        for k in range(0, len(paths), self.batch_size):
            batch = self.torch.stack([self.transform(Image.fromarray(load_frame(p))) for p in paths[k:k + self.batch_size]])
            with self.torch.no_grad():
                rows.append(self.torch.softmax(self.net(batch.to(self.device)), dim=1).float().cpu().numpy())
        return np.concatenate(rows) if rows else np.zeros((0, self.n_classes))

    def __call__(self, paths) -> list[dict]:
        return grade_from_probs(self.probs([str(p) for p in paths]), self.mode)


# --- 2. pose agreement ------------------------------------------------------------------------

PCK_ALPHA = 0.2             # tolerance: 0.2 x the reference person's box size (PCK@0.2, as in pose benchmarks)
BODY_POINTS = 18


def _visible(kp: np.ndarray, min_score: float) -> np.ndarray:
    return kp[:BODY_POINTS, 2] > min_score


def pose_agreement(reference: list[dict], still: list[dict], width: int, height: int,
                   alpha: float = PCK_ALPHA, min_score: float = 0.3) -> dict:
    """PCK-style agreement between the pose the ControlNet was given and the pose in the still.

    Definition. Both poses are in the same output frame (normalized x, y; distances in output pixels).
    Only the 18 OpenPose body points count (face and hand points are too fine to say anything about
    framing). A reference keypoint is a target if it was drawn into the control image (score > 0.3
    after structure.clean_people). People are matched one to one by the Hungarian algorithm,
    maximizing reproduced targets. A target is reproduced if the matched still person has that
    keypoint (score > 0.3) within alpha x max(width, height) of the reference person's box, in pixels.
    Score = reproduced targets / all targets, over all reference people (an unmatched reference person
    reproduces nothing). None when the reference has no targets (an insert of an object, an empty
    landscape): those shots say nothing about whether pose control held.
    Also returned: extra_people, still people beyond the reference's count (an invented character).
    """
    from scipy.optimize import linear_sum_assignment

    scale = np.array([width, height], dtype=np.float64)
    ref = [(np.asarray(p["keypoints"], np.float64), np.asarray(p["box"], np.float64)) for p in reference]
    ref = [(kp, box) for kp, box in ref if _visible(kp, min_score).any()]
    targets = int(sum(_visible(kp, min_score).sum() for kp, _ in ref))
    found = [np.asarray(p["keypoints"], np.float64) for p in still]
    out = {"targets": targets, "reproduced": 0, "ref_people": len(ref), "still_people": len(found),
           "matched": 0, "extra_people": max(0, len(found) - len(ref)), "pck": None}
    if targets == 0:
        return out
    hits = np.zeros((len(ref), len(found)), dtype=np.int64)
    for i, (kp_r, box) in enumerate(ref):
        tol = alpha * max((box[2] - box[0]) * width, (box[3] - box[1]) * height)
        vis_r = _visible(kp_r, min_score)
        for j, kp_s in enumerate(found):
            vis_s = _visible(kp_s, min_score)
            d = np.linalg.norm((kp_r[:BODY_POINTS, :2] - kp_s[:BODY_POINTS, :2]) * scale, axis=1)
            hits[i, j] = int((vis_r & vis_s & (d <= tol)).sum())
    if found:
        rows, cols = linear_sum_assignment(-hits)
        out["reproduced"] = int(hits[rows, cols].sum())
        out["matched"] = int((hits[rows, cols] > 0).sum())
    out["pck"] = round(out["reproduced"] / targets, 4)
    return out


def people_records(found, width: int, height: int) -> list[dict]:
    """people.Person list (pixels) -> normalized records like structure.json's."""
    scale = np.array([width, height], np.float64)
    return [{"box": (np.asarray(p.box, np.float64) / np.tile(scale, 2)).round(5).tolist(),
             "keypoints": np.c_[np.asarray(p.keypoints, np.float64) / scale, p.scores].round(5).tolist()}
            for p in found]


# --- 6. framing check in plain words ----------------------------------------------------------

def framing_check(planned_scale: str, grade: dict, mode: str) -> dict:
    """The app's framing line for one still: verdict and a sentence, uncertainty in words."""
    names = GRADED_CLASSES[mode]
    want, got = planned_label(planned_scale, mode), grade["pred"]
    planned_name, got_name = SCALE_NAMES[want], SCALE_NAMES[got]
    if grade["confidence"] < UNSURE_BELOW:
        other = grade["runner_up"]
        pair = " and a ".join(SCALE_NAMES[x] for x in sorted({got, other}, key=names.index))
        verdict = "unsure"
        text = f"hard to call: it sits between a {pair}; the plan says {planned_name}"
    elif got == want:
        verdict, text = "match", f"matches the planned {planned_name}"
    elif names.index(got) > names.index(want):
        verdict, text = "wider", f"looks wider than planned: reads as a {got_name}, the plan says {planned_name}"
    else:
        verdict, text = "tighter", f"looks tighter than planned: reads as a {got_name}, the plan says {planned_name}"
    return {"verdict": verdict, "text": text, "planned": want, "seen": got}


def person_crop(rgb: np.ndarray, people: list[dict], pad: float = 0.1):
    """The largest person's box (normalized records), padded by 10% a side, as an RGB array; or None."""
    if not people:
        return None
    h, w = rgb.shape[:2]
    box = max((p["box"] for p in people), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    bw, bh = box[2] - box[0], box[3] - box[1]
    x0, x1 = int(max(0, (box[0] - pad * bw) * w)), int(min(w, (box[2] + pad * bw) * w))
    y0, y1 = int(max(0, (box[1] - pad * bh) * h)), int(min(h, (box[3] + pad * bh) * h))
    return rgb[y0:y1, x0:x1] if x1 - x0 >= 8 and y1 - y0 >= 8 else None


# --- the graders together, and CPU stand-ins for tests and the smoke run -----------------------

class StandInEmbedder:
    """No weights: an 8x8 grayscale thumbnail as the 'image embedding', a text hash as the 'text' one."""
    model_id = "stand-in"
    DIM = 64

    def pictures(self, pictures) -> np.ndarray:
        from PIL import Image

        rows = [np.asarray(Image.fromarray(np.asarray(p)).convert("L").resize((8, 8)), np.float64).ravel() + 1.0
                for p in pictures]
        return l2_normalize(np.stack(rows)) if rows else np.zeros((0, self.DIM))

    def images(self, paths) -> np.ndarray:
        from PIL import Image

        return self.pictures(np.asarray(Image.open(p).convert("RGB")) for p in paths)

    def texts(self, texts) -> np.ndarray:
        import zlib

        rows = [np.random.default_rng(zlib.crc32(t.encode())).random(self.DIM) for t in texts]
        return l2_normalize(np.stack(rows))


class StandInShotSize:
    """No weights: brightness decides the size (dark = close), so tests can steer it."""
    checkpoint, sha256 = "stand-in", None

    def __init__(self, mode: str):
        self.mode = mode

    def __call__(self, paths) -> list[dict]:
        from PIL import Image

        probs = []
        for p in paths:
            v = float(np.asarray(Image.open(p).convert("L"), np.float64).mean()) / 255.0
            row = np.full(len(SCALES), 0.05)
            row[min(len(SCALES) - 1, int(v * len(SCALES)))] = 0.8
            probs.append(row / row.sum())
        return grade_from_probs(np.array(probs), self.mode)


class StandInPeopleFinder:
    providers = ["stand-in"]

    def __call__(self, rgb):
        return []


class Graders:
    """CLIP, the mode's shotcheck ResNet and DWPose, loaded once per process and only when asked for."""

    def __init__(self, stand_in: bool = False, device: str = "cuda"):
        self.stand_in, self.device = stand_in, device
        self._embedder, self._finder, self._shot_size = None, None, {}

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = StandInEmbedder() if self.stand_in else ClipEmbedder(device=self.device)
        return self._embedder

    @property
    def people(self):
        if self._finder is None:
            if self.stand_in:
                self._finder = StandInPeopleFinder()
            else:
                from scripts.reference.people import PeopleFinder
                self._finder = PeopleFinder(providers=("CUDAExecutionProvider", "CPUExecutionProvider"))
        return self._finder

    def shot_size(self, mode: str):
        if mode not in self._shot_size:
            self._shot_size[mode] = StandInShotSize(mode) if self.stand_in else ShotSizeGrader(mode, device=self.device)
        return self._shot_size[mode]

    def describe(self) -> dict:
        return {"clip": getattr(self._embedder, "model_id", None),
                "shot_size": {m: {"checkpoint": g.checkpoint, "sha256": g.sha256} for m, g in self._shot_size.items()},
                "people": list(getattr(self._finder, "providers", []) or [])}
