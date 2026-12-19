"""
The camera grader: reads a clip and says which camera move it shows. It scores every animate tier and
every video model, so it has to be checked before its numbers mean anything.

How it reads a clip
  1. For each consecutive frame pair, dense Farneback optical flow (grayscale, resized to
     ANALYSIS_WIDTH, a 6% border dropped because flow is unreliable at the edges).
  2. Three numbers per pair:
       dx, dy      mean flow, as a fraction of frame width and height
       divergence  the radial outward component around the frame center: the least-squares rate s
                   in (flow - mean flow) ~ s * (p - center). A zoom by factor z between two frames
                   gives s ~ z - 1. Positive means the content expands (camera moving in).
                   (For a pure zoom the textbook divergence of the flow field is 2s.)
  3. Summed over the clip: tx = sum dx, ty = sum dy (net fraction of the frame the content
     crossed) and zoom = sum divergence (~ log of the total zoom factor).
  4. Classified into the seven graded classes from camera_moves.py. Each total is divided by its
     threshold; if all three ratios are under 1 the clip is static, otherwise the largest ratio
     wins and its sign picks the direction:
       zoom > 0 -> in,    zoom < 0 -> out
       tx > 0 -> left,    tx < 0 -> right   (content flows right when the camera moves left)
       ty > 0 -> up,      ty < 0 -> down    (content flows down when the camera moves up)

Known limits
  - 2D flow has no parallax model, so a pan and a lateral dolly look the same, as do a tilt and a
    jib. That is why the grader scores graded classes, not the eleven moves (see camera_moves.py).
  - Mean flow counts subject motion as camera motion. A person walking across a static shot can
    read as a pan. Medians are recorded per pair for error analysis, but the class uses the mean.
  - Thresholds are tuned on synthetic Ken Burns clips, so the naive tier is graded by an instrument
    tuned on its own kind of motion. Its camera accuracy is close to guaranteed and says nothing
    about realism.

The instrument check (instrument_check(), run by `python -m scripts.animate.camera_grader`)
tunes the two thresholds on synthetic Ken Burns clips of textured images (multi-scale noise and
checkerboards, so flow is well defined), then reports accuracy and the confusion matrix on a
held-out synthetic set with different textures, frame size and clip length. Static training clips
carry a slow drift (a slide of up to STATIC_DRIFT of the frame, or a zoom of up to 1 + STATIC_DRIFT),
which is what "static" means here: a locked-off shot may wobble a little, while a camera move
crosses at least MIN_TRAVEL of the frame or zooms at least MIN_ZOOM.

Temporal consistency is measured separately: mean SSIM between consecutive frames (CPU), and an
optional CLIP version (cosine similarity of consecutive frame embeddings, needs torch on Colab).
"""

import json
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from scripts.animate.camera_moves import GRADED_CLASS, GRADED_CLASSES
from scripts.animate.ken_burns import ken_burns_frames
from src.almighty import runlog

ANALYSIS_WIDTH = 256
BORDER_FRACTION = 0.06
GRADER_FLOW = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)

# Synthetic move strengths. Moves cross 6% to 25% of the frame (zoom 1.08x to 1.4x); static clips
# drift at most 1% (slide) or 1.01x (zoom).
MIN_TRAVEL, MAX_TRAVEL = 0.06, 0.25
MIN_ZOOM, MAX_ZOOM = 1.08, 1.40
STATIC_DRIFT = 0.01

TRANSLATE_GRID = np.geomspace(0.002, 0.2, 61)
ZOOM_GRID = np.geomspace(0.002, 0.3, 61)

CHECK_NAME = "animate_grader_check"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"


@dataclass(frozen=True)
class Thresholds:
    translate: float  # net fraction of the frame crossed
    zoom: float  # summed divergence, ~ log zoom factor


# Built-in fallback only. evaluate_bakeoff.py uses the thresholds stored in
# data/outputs/animate_grader_check.json when that file exists. These are the values
# instrument_check() picked on 2026-10-15 with its defaults (84 train clips, seed 0), rounded to
# 4 significant digits; rerun `python -m scripts.animate.camera_grader` to regenerate them.
DEFAULT_THRESHOLDS = Thresholds(translate=0.02518, zoom=0.02663)


# --- motion features ------------------------------------------------------------------------

def _gray_small(frame: np.ndarray, analysis_width: int) -> np.ndarray:
    g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    if w > analysis_width:
        g = cv2.resize(g, (analysis_width, max(8, round(h * analysis_width / w))),
                       interpolation=cv2.INTER_AREA)
    return g


def pair_motion(a: np.ndarray, b: np.ndarray) -> dict:
    """Flow statistics for one frame pair (grayscale uint8, same size)."""
    flow = cv2.calcOpticalFlowFarneback(a, b, None, **GRADER_FLOW)
    h, w = a.shape
    by, bx = max(1, int(h * BORDER_FRACTION)), max(1, int(w * BORDER_FRACTION))
    f = flow[by:h - by, bx:w - bx]
    ys, xs = np.mgrid[by:h - by, bx:w - bx].astype(np.float32)
    rx, ry = xs - (w - 1) / 2.0, ys - (h - 1) / 2.0
    fx, fy = f[..., 0], f[..., 1]
    mx, my = float(fx.mean()), float(fy.mean())
    div = float(np.sum((fx - mx) * rx + (fy - my) * ry) / np.sum(rx * rx + ry * ry))
    return {"dx": mx / w, "dy": my / h, "divergence": div,
            "dx_median": float(np.median(fx)) / w, "dy_median": float(np.median(fy)) / h}


@dataclass
class ClipMotion:
    dx: np.ndarray
    dy: np.ndarray
    divergence: np.ndarray
    dx_median: np.ndarray
    dy_median: np.ndarray

    @property
    def tx(self) -> float:
        return float(self.dx.sum())

    @property
    def ty(self) -> float:
        return float(self.dy.sum())

    @property
    def zoom(self) -> float:
        return float(self.divergence.sum())

    def summary(self) -> dict:
        return {"tx": self.tx, "ty": self.ty, "zoom": self.zoom, "n_pairs": int(len(self.dx)),
                "tx_median": float(self.dx_median.sum()), "ty_median": float(self.dy_median.sum())}


def clip_motion(frames, *, analysis_width: int = ANALYSIS_WIDTH, stride: int = 1) -> ClipMotion:
    """Per-pair flow statistics over a clip of (n, h, w, 3) RGB frames."""
    small = [_gray_small(f, analysis_width) for f in frames[::stride]]
    rows = [pair_motion(a, b) for a, b in zip(small[:-1], small[1:])]
    if not rows:
        raise ValueError("a clip needs at least two frames to grade")
    col = lambda k: np.array([r[k] for r in rows], dtype=np.float64)  # noqa: E731
    return ClipMotion(col("dx"), col("dy"), col("divergence"), col("dx_median"), col("dy_median"))


# --- classification -------------------------------------------------------------------------

def _classify_arrays(tx, ty, zm, t_translate, t_zoom) -> np.ndarray:
    """Vectorized classify: returns indices into GRADED_CLASSES."""
    tx, ty, zm = np.asarray(tx), np.asarray(ty), np.asarray(zm)
    ratios = np.stack([np.abs(zm) / t_zoom, np.abs(tx) / t_translate, np.abs(ty) / t_translate])
    which = ratios.argmax(axis=0)
    idx = {c: i for i, c in enumerate(GRADED_CLASSES)}
    out = np.where(which == 0, np.where(zm > 0, idx["in"], idx["out"]),
                   np.where(which == 1, np.where(tx > 0, idx["left"], idx["right"]),
                            np.where(ty > 0, idx["up"], idx["down"])))
    return np.where(ratios.max(axis=0) < 1.0, idx["static"], out)


def classify(motion: ClipMotion | dict, thresholds: Thresholds = DEFAULT_THRESHOLDS) -> str:
    m = motion.summary() if isinstance(motion, ClipMotion) else motion
    i = _classify_arrays([m["tx"]], [m["ty"]], [m["zoom"]], thresholds.translate, thresholds.zoom)
    return GRADED_CLASSES[int(i[0])]


def grade_clip(frames, thresholds: Thresholds = DEFAULT_THRESHOLDS, *,
               analysis_width: int = ANALYSIS_WIDTH, stride: int = 1) -> dict:
    """{'predicted': graded class, plus the motion summary} for one clip."""
    motion = clip_motion(frames, analysis_width=analysis_width, stride=stride)
    return {"predicted": classify(motion, thresholds), **motion.summary()}


def tune_thresholds(summaries: list[dict], labels: list[str], *, translate_grid=TRANSLATE_GRID,
                    zoom_grid=ZOOM_GRID) -> tuple[Thresholds, float, np.ndarray]:
    """Grid search both thresholds for accuracy on labeled clips.

    Many threshold pairs usually tie at the best accuracy (a plateau between the noise floor and
    the weakest real move). The pick is the middle of that plateau in log space, so the margin is
    as large as possible on both sides. Returns (thresholds, best accuracy, accuracy grid).
    """
    tx = np.array([s["tx"] for s in summaries])
    ty = np.array([s["ty"] for s in summaries])
    zm = np.array([s["zoom"] for s in summaries])
    y = np.array([GRADED_CLASSES.index(c) for c in labels])
    acc = np.zeros((len(translate_grid), len(zoom_grid)))
    for i, tt in enumerate(translate_grid):
        for j, tz in enumerate(zoom_grid):
            acc[i, j] = np.mean(_classify_arrays(tx, ty, zm, tt, tz) == y)
    best = acc.max()
    tied = np.argwhere(np.isclose(acc, best))
    ci, cj = np.median(tied[:, 0]), np.median(tied[:, 1])
    i, j = tied[np.argmin((tied[:, 0] - ci) ** 2 + (tied[:, 1] - cj) ** 2)]
    return Thresholds(float(translate_grid[i]), float(zoom_grid[j])), float(best), acc


def confusion(labels: list[str], predicted: list[str]) -> dict:
    """Rows are the requested class, columns the predicted class, both in GRADED_CLASSES order."""
    k = {c: i for i, c in enumerate(GRADED_CLASSES)}
    m = np.zeros((len(GRADED_CLASSES), len(GRADED_CLASSES)), dtype=int)
    for t, p in zip(labels, predicted):
        m[k[t], k[p]] += 1
    recall = {c: (float(m[i, i] / m[i].sum()) if m[i].sum() else None)
              for i, c in enumerate(GRADED_CLASSES)}
    return {"labels": list(GRADED_CLASSES), "matrix": m.tolist(), "recall": recall}


# --- synthetic clips for the instrument check -------------------------------------------------

def textured_image(rng: np.random.Generator, h: int, w: int, kind: str = "noise") -> np.ndarray:
    """A textured RGB uint8 image so optical flow is well defined everywhere.

    noise: multi-scale smoothed color noise. checker: a checkerboard with random cell size and
    colors, plus faint noise so the flat cells are not textureless.
    """
    if kind == "noise":
        img = np.zeros((h, w, 3), np.float32)
        for cells, weight in ((4, 1.0), (12, 0.6), (36, 0.4), (96, 0.25)):
            g = rng.random((max(2, cells * h // w), cells, 3)).astype(np.float32)
            img += weight * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        img -= img.min()
        img = 255.0 * img / max(img.max(), 1e-6)
    elif kind == "checker":
        cell = int(rng.integers(8, 24))
        ys, xs = np.mgrid[0:h, 0:w]
        board = ((ys // cell + xs // cell) % 2).astype(np.float32)[..., None]
        c1, c2 = rng.uniform(20, 120, 3), rng.uniform(140, 240, 3)
        img = board * c2 + (1.0 - board) * c1
        img += rng.normal(0, 12, (h, w, 3))
        img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.8)
    else:
        raise ValueError(f"unknown texture kind {kind!r}")
    return np.clip(img, 0, 255).astype(np.uint8)


@dataclass
class SyntheticClip:
    frames: np.ndarray
    move: str
    label: str
    params: dict


def synthetic_clips(n_per_class: int, seed: int, *, size=(256, 144), fps: float = 24,
                    seconds: float = 2.0, kinds=("noise", "checker"),
                    max_noise_sigma: float = 3.0) -> list[SyntheticClip]:
    """Ken Burns clips of textured images with known moves, n_per_class per graded class."""
    rng = np.random.default_rng(seed)
    moves_by_class = {c: [m for m, g in GRADED_CLASS.items() if g == c] for c in GRADED_CLASSES}
    drift_moves = ["dolly_left", "dolly_right", "jib_up", "jib_down", "dolly_in", "dolly_out"]
    out = []
    for label in GRADED_CLASSES:
        for k in range(n_per_class):
            kind = kinds[k % len(kinds)]
            img = textured_image(rng, int(size[1] * 1.5), int(size[0] * 1.5), kind)
            zoom = float(rng.uniform(MIN_ZOOM, MAX_ZOOM))
            travel = float(rng.uniform(MIN_TRAVEL, MAX_TRAVEL))
            if label == "static":  # a locked-off shot that wobbles: slide or zoom under STATIC_DRIFT
                move = "static"
                render_move = str(rng.choice(drift_moves))
                travel = float(rng.uniform(0, STATIC_DRIFT))
                zoom = 1.0 + float(rng.uniform(0, STATIC_DRIFT))
            else:
                move = render_move = str(rng.choice(moves_by_class[label]))
            frames = ken_burns_frames(img, render_move, fps=fps, seconds=seconds, size=size,
                                      zoom=zoom, travel=travel)
            sigma = float(rng.uniform(0, max_noise_sigma))
            if sigma > 0:
                noisy = frames.astype(np.float32) + rng.normal(0, sigma, frames.shape)
                frames = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
            zooms = label in ("in", "out") or render_move in ("dolly_in", "dolly_out")
            out.append(SyntheticClip(frames, move, label, {
                "texture": kind, "render_move": render_move,
                "zoom_factor": zoom if zooms else None, "travel": None if zooms else travel,
                "noise_sigma": sigma}))
    return out


def instrument_check(*, n_per_class_train: int = 12, n_per_class_test: int = 12, seed_train: int = 0,
                     seed_test: int = 1, train_size=(256, 144), test_size=(320, 180),
                     train_seconds: float = 2.0, test_seconds: float = 3.0, fps: float = 24) -> dict:
    """Tune thresholds on synthetic train clips, then score the held-out synthetic clips."""
    train = synthetic_clips(n_per_class_train, seed_train, size=train_size, fps=fps,
                            seconds=train_seconds)
    test = synthetic_clips(n_per_class_test, seed_test, size=test_size, fps=fps,
                           seconds=test_seconds)
    train_sum = [clip_motion(c.frames).summary() for c in train]
    thresholds, train_acc, _ = tune_thresholds(train_sum, [c.label for c in train])
    test_sum = [clip_motion(c.frames).summary() for c in test]
    labels = [c.label for c in test]
    predicted = [classify(s, thresholds) for s in test_sum]
    test_acc = float(np.mean([p == t for p, t in zip(predicted, labels)]))
    return {
        "thresholds": asdict(thresholds),
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "test_confusion": confusion(labels, predicted),
        "n_train": len(train), "n_test": len(test),
        "train_config": {"n_per_class": n_per_class_train, "seed": seed_train, "size": list(train_size),
                         "seconds": train_seconds, "fps": fps},
        "test_config": {"n_per_class": n_per_class_test, "seed": seed_test, "size": list(test_size),
                        "seconds": test_seconds, "fps": fps},
        "test_clips": [{"move": c.move, "label": c.label, "predicted": p, **c.params, **s}
                       for c, p, s in zip(test, predicted, test_sum)],
    }


def load_thresholds() -> tuple[Thresholds, str]:
    """Thresholds from the saved instrument check if there is one, else the built-in default."""
    path = runlog.OUTPUTS / f"{CHECK_NAME}.json"
    if not path.exists():
        return DEFAULT_THRESHOLDS, "built-in DEFAULT_THRESHOLDS"
    t = json.loads(path.read_text())["config"]["thresholds"]
    return Thresholds(float(t["translate"]), float(t["zoom"])), str(path)


# --- temporal consistency -------------------------------------------------------------------

def temporal_consistency(frames, *, analysis_width: int = ANALYSIS_WIDTH) -> float:
    """Mean SSIM between consecutive frames (grayscale, CPU). 1.0 means nothing changes."""
    from skimage.metrics import structural_similarity

    small = [_gray_small(f, analysis_width) for f in frames]
    if len(small) < 2:
        raise ValueError("temporal consistency needs at least two frames")
    return float(np.mean([structural_similarity(a, b, data_range=255)
                          for a, b in zip(small[:-1], small[1:])]))


def clip_temporal_consistency(frames, *, embed=None, model_id: str = CLIP_MODEL_ID,
                              device: str | None = None) -> float:
    """Mean cosine similarity of CLIP image embeddings of consecutive frames.

    embed maps an (n, h, w, 3) uint8 array to an (n, d) array. Left as None, it loads CLIP from
    model_id (needs torch and transformers, so run it on Colab).
    """
    embed = embed or load_clip_embedder(model_id, device)
    e = np.asarray(embed(np.asarray(frames)), dtype=np.float64)
    e = e / np.linalg.norm(e, axis=1, keepdims=True).clip(min=1e-12)
    return float(np.mean(np.sum(e[:-1] * e[1:], axis=1)))


def load_clip_embedder(model_id: str = CLIP_MODEL_ID, device: str | None = None, batch_size: int = 32):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(model_id).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_id)

    @torch.no_grad()
    def embed(frames: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(frames), batch_size):
            pixels = processor(images=list(frames[i:i + batch_size]), return_tensors="pt")["pixel_values"]
            # vision tower + projection by hand: get_image_features returns a tensor in
            # transformers 4 but an output object in transformers 5.
            pooled = model.vision_model(pixel_values=pixels.to(device)).pooler_output
            out.append(model.visual_projection(pooled).float().cpu().numpy())
        return np.concatenate(out)

    return embed


def main():
    t0 = time.time()
    result = instrument_check()
    path = runlog.save_results(
        CHECK_NAME, stage="animate", model="camera_grader_farneback", split="synthetic_heldout",
        n={"train_clips": result["n_train"], "test_clips": result["n_test"]},
        metrics={"test_accuracy": result["test_accuracy"], "train_accuracy": result["train_accuracy"],
                 "test_confusion": result["test_confusion"]},
        code_files=["scripts/animate/camera_grader.py", "scripts/animate/ken_burns.py",
                    "scripts/animate/camera_moves.py"],
        config={"thresholds": result["thresholds"], "analysis_width": ANALYSIS_WIDTH,
                "border_fraction": BORDER_FRACTION, "farneback": GRADER_FLOW,
                "train": result["train_config"], "test": result["test_config"],
                "move_strengths": {"travel": [MIN_TRAVEL, MAX_TRAVEL], "zoom": [MIN_ZOOM, MAX_ZOOM],
                                   "static_drift_max": STATIC_DRIFT}},
        seed=result["test_config"]["seed"], seconds=time.time() - t0,
        extra={"test_clips": result["test_clips"]},
    )
    print(f"train acc {result['train_accuracy']:.3f}  held-out acc {result['test_accuracy']:.3f}  "
          f"thresholds {result['thresholds']}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
