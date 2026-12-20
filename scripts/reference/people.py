"""People in a frame: YOLOX-L person boxes, then DWPose whole-body keypoints, then the pose image.

Top-down pose estimation. A detector finds each person; the pose model (DWPose, an RTMPose-l student
distilled from a larger teacher) reads 133 COCO-WholeBody keypoints inside each padded box. RTMPose
predicts coordinates by SimCC: each keypoint's x and y are two 1-D classifications over bins at twice
the input resolution, so the coordinate is argmax / 2 and the confidence is the smaller of the two
peaks.

The pre- and post-processing follows the DWPose reference code (github.com/IDEA-Research/DWPose,
Apache-2.0: `cv_ox_det.py`, `cv_ox_pose.py`, `wholebody.py`, `util.py`), rewritten here because the
weights ship as bare ONNX files (yzd-v/DWPose: yolox_l.onnx, dw-ll_ucoco_384.onnx). Drawing uses the
OpenPose layout and colors, the format pose ControlNets are trained on.

Input images are RGB uint8 arrays. YOLOX was trained on BGR without normalization, so the detector
gets BGR; the pose model takes RGB with ImageNet mean and std.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

DET_FILE, POSE_FILE, REPO = "yolox_l.onnx", "dw-ll_ucoco_384.onnx", "yzd-v/DWPose"
DET_SIZE = (640, 640)               # (h, w)
POSE_SIZE = (288, 384)              # (w, h)
SIMCC_SPLIT = 2.0
BOX_PADDING = 1.25
NMS_IOU, PRE_SCORE, PERSON_SCORE = 0.45, 0.1, 0.3   # DWPose's thresholds
KEYPOINT_SCORE = 0.3
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


@dataclass
class Person:
    box: np.ndarray        # (4,) x0 y0 x1 y1 in pixels
    score: float           # detector confidence
    keypoints: np.ndarray  # (134, 2) OpenPose-ordered whole body (neck inserted), pixels
    scores: np.ndarray     # (134,)


# --- detector ---------------------------------------------------------------------------------

def det_preprocess(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Resize into a 640x640 canvas padded with 114, top-left aligned, BGR, CHW float."""
    h, w = rgb.shape[:2]
    r = min(DET_SIZE[0] / h, DET_SIZE[1] / w)
    canvas = np.full((*DET_SIZE, 3), 114, np.uint8)
    canvas[: int(h * r), : int(w * r)] = cv2.resize(rgb[..., ::-1], (int(w * r), int(h * r)),
                                                    interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)[None], r


def det_grid(outputs: np.ndarray) -> np.ndarray:
    """Decode YOLOX's anchor-free outputs (cx, cy, w, h relative to grid cells) into pixels."""
    grids, strides = [], []
    for s in (8, 16, 32):
        hs, ws = DET_SIZE[0] // s, DET_SIZE[1] // s
        xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
        grids.append(np.stack((xv, yv), 2).reshape(1, -1, 2))
        strides.append(np.full((1, hs * ws, 1), s))
    grid, stride = np.concatenate(grids, 1), np.concatenate(strides, 1)
    out = outputs.copy()
    out[..., :2] = (out[..., :2] + grid) * stride
    out[..., 2:4] = np.exp(out[..., 2:4]) * stride
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    x0, y0, x1, y1 = boxes.T
    areas = (x1 - x0 + 1) * (y1 - y0 + 1)
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx0, yy0 = np.maximum(x0[i], x0[order[1:]]), np.maximum(y0[i], y0[order[1:]])
        xx1, yy1 = np.minimum(x1[i], x1[order[1:]]), np.minimum(y1[i], y1[order[1:]])
        inter = np.maximum(0, xx1 - xx0 + 1) * np.maximum(0, yy1 - yy0 + 1)
        order = order[1:][inter / (areas[i] + areas[order[1:]] - inter) <= iou]
    return keep


def det_postprocess(outputs: np.ndarray, ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """Person boxes (n, 4) in original pixels and their scores: NMS over every box whose person
    score (objectness x class 0) is above 0.1, then keep those above 0.3, as DWPose does."""
    p = det_grid(outputs)[0]
    score = p[:, 4] * p[:, 5]                        # COCO class 0 is person
    cxcywh = p[:, :4]
    boxes = np.stack([cxcywh[:, 0] - cxcywh[:, 2] / 2, cxcywh[:, 1] - cxcywh[:, 3] / 2,
                      cxcywh[:, 0] + cxcywh[:, 2] / 2, cxcywh[:, 1] + cxcywh[:, 3] / 2], 1) / ratio
    m = score > PRE_SCORE
    if not m.any():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    b, s = boxes[m], score[m]
    keep = nms(b, s, NMS_IOU)
    b, s = b[keep], s[keep]
    m = s > PERSON_SCORE
    return b[m].astype(np.float32), s[m].astype(np.float32)


# --- pose -------------------------------------------------------------------------------------

def pose_affine(box: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center, scale (box padded 1.25x, widened to the input aspect) and the 2x3 warp to 288x384."""
    x0, y0, x1, y1 = box
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2], np.float32)
    w, h = (x1 - x0) * BOX_PADDING, (y1 - y0) * BOX_PADDING
    aspect = POSE_SIZE[0] / POSE_SIZE[1]
    scale = np.array([w, w / aspect] if w > h * aspect else [h * aspect, h], np.float32)
    s = POSE_SIZE[0] / scale[0]
    warp = np.array([[s, 0, POSE_SIZE[0] / 2 - s * center[0]], [0, s, POSE_SIZE[1] / 2 - s * center[1]]],
                    np.float32)
    return center, scale, warp


def pose_preprocess(rgb: np.ndarray, box: np.ndarray):
    center, scale, warp = pose_affine(box)
    crop = cv2.warpAffine(rgb, warp, POSE_SIZE, flags=cv2.INTER_LINEAR).astype(np.float32)
    return ((crop - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32), center, scale


def simcc_decode(simcc_x: np.ndarray, simcc_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, K, Wx), (N, K, Wy) -> keypoints (N, K, 2) in input pixels and scores (N, K)."""
    n, k, _ = simcc_x.shape
    sx, sy = simcc_x.reshape(n * k, -1), simcc_y.reshape(n * k, -1)
    locs = np.stack([sx.argmax(1), sy.argmax(1)], -1).astype(np.float32)
    vals = np.minimum(sx.max(1), sy.max(1))
    locs[vals <= 0] = -1
    return locs.reshape(n, k, 2) / SIMCC_SPLIT, vals.reshape(n, k)


def to_openpose(keypoints: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """COCO-WholeBody (133) -> OpenPose order with a neck inserted at 17 (134 points)."""
    info = np.concatenate([keypoints, scores[..., None]], -1)
    neck = info[:, [5, 6]].mean(1)
    neck[:, 2] = np.minimum(info[:, 5, 2], info[:, 6, 2])
    info = np.insert(info, 17, neck, axis=1)
    mmpose = [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3]
    openpose = [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17]
    info[:, openpose] = info[:, mmpose]
    return info[..., :2], info[..., 2]


# --- runtime ----------------------------------------------------------------------------------

def weight_paths() -> dict[str, str]:
    from huggingface_hub import hf_hub_download
    return {"det": hf_hub_download(REPO, DET_FILE), "pose": hf_hub_download(REPO, POSE_FILE)}


class PeopleFinder:
    """Detector + pose model in ONNX Runtime. providers: ["CPUExecutionProvider"] or CoreML first."""

    def __init__(self, providers=("CPUExecutionProvider",), threads: int = 0):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        paths = weight_paths()
        self.det = ort.InferenceSession(paths["det"], opts, providers=list(providers))
        self.pose = ort.InferenceSession(paths["pose"], opts, providers=list(providers))
        self.providers = self.det.get_providers()

    def boxes(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, r = det_preprocess(rgb)
        return det_postprocess(self.det.run(None, {self.det.get_inputs()[0].name: x})[0], r)

    def __call__(self, rgb: np.ndarray) -> list[Person]:
        boxes, det_scores = self.boxes(rgb)
        people = []
        for box, ds in zip(boxes, det_scores):
            x, center, scale = pose_preprocess(rgb, box)
            sx, sy = self.pose.run(None, {self.pose.get_inputs()[0].name: x})
            kp, sc = simcc_decode(sx, sy)
            kp = kp / np.array(POSE_SIZE, np.float32) * scale + center - scale / 2
            kp, sc = to_openpose(kp, sc)
            people.append(Person(box=box, score=float(ds), keypoints=kp[0], scores=sc[0]))
        return people


# --- who counts -------------------------------------------------------------------------------

MAIN_HEIGHT = 0.5   # a person counts when their box is at least half as tall as the tallest one


def main_people(people: list[Person]) -> list[bool]:
    """Which detected people are subjects of the shot rather than background.

    Raw box counts include bystanders and crowds (2026-12-19 probe: one CS face plus three small
    background figures; an FS party with 11 tiny guests). Relative height drops them, keeps a true
    two-shot, and keeps a crowd of similar-sized people as a crowd.
    """
    if not people:
        return []
    heights = np.array([p.box[3] - p.box[1] for p in people])
    return list(heights >= MAIN_HEIGHT * heights.max())


# --- drawing ----------------------------------------------------------------------------------

LIMBS = [[2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10], [10, 11], [2, 12], [12, 13],
         [13, 14], [2, 1], [1, 15], [15, 17], [1, 16], [16, 18]]
COLORS = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0],
          [0, 255, 0], [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255],
          [0, 0, 255], [85, 0, 255], [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85]]
HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [0, 9], [9, 10], [10, 11],
              [11, 12], [0, 13], [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20]]


def _hsv(i: float) -> tuple[int, int, int]:
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[[int(i * 179), 255, 255]]]), cv2.COLOR_HSV2RGB)[0, 0])


def draw_pose(people: list[Person], height: int, width: int) -> np.ndarray:
    """OpenPose-style RGB pose image: body limbs and joints, hand skeletons, face dots, on black."""
    canvas = np.zeros((height, width, 3), np.uint8)
    for p in people:
        body, ok = p.keypoints[:18], p.scores[:18] > KEYPOINT_SCORE
        for i, (a, b) in enumerate(LIMBS):
            if not (ok[a - 1] and ok[b - 1]):
                continue
            (xa, ya), (xb, yb) = body[a - 1], body[b - 1]
            length = math.hypot(xa - xb, ya - yb)
            angle = math.degrees(math.atan2(ya - yb, xa - xb))
            poly = cv2.ellipse2Poly((int((xa + xb) / 2), int((ya + yb) / 2)), (int(length / 2), 4),
                                    int(angle), 0, 360, 1)
            cv2.fillConvexPoly(canvas, poly, COLORS[i])
    canvas = (canvas * 0.6).astype(np.uint8)
    for p in people:
        for i in range(18):
            if p.scores[i] > KEYPOINT_SCORE:
                cv2.circle(canvas, tuple(int(v) for v in p.keypoints[i]), 4, COLORS[i], -1)
        for hand in (slice(92, 113), slice(113, 134)):
            kp, ok = p.keypoints[hand], p.scores[hand] > KEYPOINT_SCORE
            for e, (a, b) in enumerate(HAND_EDGES):
                if ok[a] and ok[b]:
                    cv2.line(canvas, tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b]),
                             _hsv(e / len(HAND_EDGES)), 2)
            for j in np.flatnonzero(ok):
                cv2.circle(canvas, tuple(int(v) for v in kp[j]), 4, (0, 0, 255), -1)
        face, ok = p.keypoints[24:92], p.scores[24:92] > KEYPOINT_SCORE
        for j in np.flatnonzero(ok):
            cv2.circle(canvas, tuple(int(v) for v in face[j]), 3, (255, 255, 255), -1)
    return canvas
