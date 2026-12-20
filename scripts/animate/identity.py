"""
Character identity across the frames of one clip: does the person in the keyframe still look like
the same person at the end of the move?

Video diffusion models keep identity through temporal self-attention, and drift when it fails: a
face that morphs, a coat that changes color as the camera turns. Ken Burns cannot drift (it only
crops the keyframe), so this metric is the one where the naive tier sets the ceiling and the video
models have to come close to it while also adding real motion.

How (course concept: CLIP semantic similarity, the "Semantic Similarity" metric of the generative
deck, here applied to crops so the setting does not count):
  1. Sample SAMPLE_FRAMES frames evenly over the clip, first and last included.
  2. Find people in each sampled frame with a person detector. On Colab this is YOLOX-L
     (yzd-v/DWPose yolox_l.onnx, the detector the reference stage already uses, through its own
     pre- and post-processing in scripts/reference/people.py). The main subject is the largest box.
  3. Crop the main subject (box padded by CROP_PAD) and embed the crop with CLIP ViT-L/14
     (scripts/stills/graders.ClipEmbedder, the same embedder the stills stage scores with).
  4. identity_to_keyframe = mean over sampled frames t > 0 of 100 * max(cos(crop_t, crop_0), 0):
     how much the subject still matches the first frame, which is the keyframe. Also reported:
     identity_pairwise, the mean over all pairs (graders.mean_pairwise_similarity), and
     identity_min, the worst frame (catches a single morphing moment the mean hides).

A clip only counts when its shot has a character and the detector finds a person in at least
MIN_FRAMES_WITH_PERSON sampled frames, so ECS inserts of objects and empty landscapes are left out
and n is reported. Caveat: YOLOX was trained on photos, so on anime frames it may miss characters;
the per-mode n shows how often.

Everything is injectable (detect, embed), so the math is tested on CPU with fakes.
"""

import numpy as np

from scripts.stills.graders import l2_normalize, mean_pairwise_similarity

SAMPLE_FRAMES = 8
CROP_PAD = 0.1
MIN_FRAMES_WITH_PERSON = 2
MIN_BOX_FRACTION = 0.02  # boxes under 2% of the frame area are background figures


def sample_indices(n_frames: int, k: int = SAMPLE_FRAMES) -> list[int]:
    """k frame indices spread evenly over the clip, first and last included."""
    if n_frames <= k:
        return list(range(n_frames))
    return sorted({int(round(i)) for i in np.linspace(0, n_frames - 1, k)})


def main_box(boxes: np.ndarray, frame_shape) -> np.ndarray | None:
    """The largest box (x0, y0, x1, y1), or None if there is no box big enough to be a subject."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) == 0:
        return None
    h, w = frame_shape[:2]
    areas = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    i = int(areas.argmax())
    if areas[i] < MIN_BOX_FRACTION * h * w:
        return None
    return boxes[i]


def crop(frame: np.ndarray, box: np.ndarray, pad: float = CROP_PAD) -> np.ndarray:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    px, py = pad * (x1 - x0), pad * (y1 - y0)
    x0, y0 = int(max(0, x0 - px)), int(max(0, y0 - py))
    x1, y1 = int(min(w, x1 + px)), int(min(h, y1 + py))
    return frame[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]


def identity_scores(embeddings: np.ndarray) -> dict:
    """Scores from crop embeddings in time order (row 0 is the first sampled frame)."""
    e = l2_normalize(np.asarray(embeddings, dtype=np.float64))
    to_first = 100.0 * np.clip(e[1:] @ e[0], 0.0, None)
    return {"identity_to_keyframe": float(to_first.mean()),
            "identity_min": float(to_first.min()),
            "identity_pairwise": mean_pairwise_similarity(e)}


def clip_identity(frames: np.ndarray, detect, embed, *, k: int = SAMPLE_FRAMES) -> dict:
    """Identity scores for one clip.

    detect(rgb frame) -> (n, 4) boxes; embed(list of RGB crops) -> (n, d) embeddings.
    Returns the scores plus n_sampled and n_with_person; scores are None when too few frames
    have a person.
    """
    idx = sample_indices(len(frames), k)
    crops, used = [], []
    for i in idx:
        box = main_box(detect(frames[i]), frames[i].shape)
        if box is not None:
            crops.append(crop(frames[i], box))
            used.append(i)
    out = {"n_sampled": len(idx), "n_with_person": len(crops), "frames_used": used}
    if len(crops) < MIN_FRAMES_WITH_PERSON or used[0] != idx[0]:
        # no person in the first frame: nothing to compare the rest against
        return {**out, "identity_to_keyframe": None, "identity_min": None, "identity_pairwise": None}
    return {**out, **identity_scores(embed(crops))}


# --- the real detector and embedder (Colab) ----------------------------------------------------

class PersonBoxes:
    """YOLOX-L person boxes through ONNX Runtime, with the reference stage's pre/post-processing.

    Downloads yzd-v/DWPose yolox_l.onnx (Colab only; the pose model is not needed here).
    """

    def __init__(self, providers=("CUDAExecutionProvider", "CPUExecutionProvider")):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        from scripts.reference import people

        self._people = people
        avail = set(ort.get_available_providers())
        self.session = ort.InferenceSession(hf_hub_download(people.REPO, people.DET_FILE),
                                            providers=[p for p in providers if p in avail])

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        x, ratio = self._people.det_preprocess(rgb)
        out = self.session.run(None, {self.session.get_inputs()[0].name: x})[0]
        boxes, _scores = self._people.det_postprocess(out, ratio)
        return np.asarray(boxes).reshape(-1, 4)


def clip_crop_embedder(device: str = "cuda"):
    """CLIP ViT-L/14 image embeddings of RGB crops (graders.ClipEmbedder). Colab only."""
    from PIL import Image

    from scripts.stills.graders import ClipEmbedder

    emb = ClipEmbedder(device=device)
    return lambda crops: emb.pictures(Image.fromarray(np.ascontiguousarray(c)) for c in crops)
