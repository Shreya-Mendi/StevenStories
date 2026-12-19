"""
The classical animate tier: optical-flow frame interpolation between two keyframes.

Given a start keyframe A and an end keyframe B, the in-between frames come from dense optical flow
instead of a learned model:
  1. Global motion first. Farneback alone fails when keyframes are far apart: on a 125 px lateral
     move at 832 px wide it returned a median flow of ~0 px, so the clip became a cross-fade (and
     OpenCV 5 still returned ~0 when given the right answer as OPTFLOW_USE_INITIAL_FLOW). So the
     camera's global motion is estimated first, as a similarity transform T (shift, scale,
     rotation) from SIFT matches (David Lowe, "Distinctive Image Features from Scale-Invariant
     Keypoints", IJCV 2004) with Lowe's ratio test and RANSAC, or by phase correlation (shift
     only) when there are too few matches.
  2. Residual dense flow with Farneback's polynomial-expansion method (Gunnar Farneback, "Two-Frame
     Motion Estimation Based on Polynomial Expansion", Scandinavian Conference on Image Analysis
     (SCIA), 2003, LNCS 2749, pp. 363-370). B is first resampled into A's frame through T, so
     Farneback only has to find the small local residual r (parallax, a subject that moved), and
     the full flow is F_AB(p) = T(p + r(p)) - p. Farneback approximates each neighborhood by a
     quadratic polynomial and solves the displacement from how the polynomial coefficients shift
     between frames, coarse to fine over an image pyramid (cv2.calcOpticalFlowFarneback). Flow is
     computed both ways, A to B and B to A.
  3. Bidirectional backward warping. For time t in (0, 1), pixel p of the in-between frame is read
     from A at the point q with q + t * F_AB(q) = p, and from B at the point r with
     r + (1 - t) * F_BA(r) = p. Both are solved by a few fixed-point iterations starting from
     q = p - t * F_AB(p) (the one-step version assumes the flow at p equals the flow at the source
     point, which drifts on zooms).
  4. Blending. The two warps are mixed with weights (1 - t) and t, each scaled by a forward-backward
     consistency confidence: where F_AB and F_BA do not undo each other, the pixel is probably
     occluded in that keyframe, so the other keyframe is trusted more.

Where the keyframes come from. keyframe_clip() takes the start still and an optional end keyframe.
With no end keyframe it builds one from the move geometry (the last Ken Burns framing), so the tier
runs on the same one-still-per-shot eval set as the others. In that mode it differs from Ken Burns
only in how the in-betweens are made (estimated flow instead of exact geometry), so expect it to be
slightly worse on camera accuracy, not better. The tier earns its place when the end keyframe is a
second generated still in which the subject itself has moved, which Ken Burns cannot show.
"""

import cv2
import numpy as np

from scripts.animate.ken_burns import (
    DEFAULT_FPS, DEFAULT_SECONDS, DEFAULT_SIZE, DEFAULT_TRAVEL, DEFAULT_ZOOM, as_rgb_array,
    crop_windows, prepare_still, ease_in_out, num_frames_for, render_window,
)

# Farneback only refines the residual left after global alignment, so moderate settings suffice.
FARNEBACK = dict(pyr_scale=0.5, levels=4, winsize=21, iterations=5, poly_n=7, poly_sigma=1.5, flags=0)
CONSISTENCY_SIGMA_PX = 1.5
MIN_INLIERS = 8  # a similarity has 4 degrees of freedom; 8 RANSAC inliers at 3 px is enough
WARP_ITERATIONS = 3


def to_gray(frame: np.ndarray) -> np.ndarray:
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)


def global_motion(a_gray: np.ndarray, b_gray: np.ndarray) -> tuple[np.ndarray, str]:
    """2x3 similarity transform T with b(T p) ~ a(p), and how it was found.

    SIFT matches (ratio test 0.75) + RANSAC when there are enough inliers, else phase
    correlation (shift only).
    """
    sift = cv2.SIFT_create()
    ka, da = sift.detectAndCompute(a_gray, None)
    kb, db = sift.detectAndCompute(b_gray, None)
    if da is not None and db is not None and len(ka) >= 2 and len(kb) >= 2:
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) >= MIN_INLIERS:
            pa = np.float32([ka[m.queryIdx].pt for m in good])
            pb = np.float32([kb[m.trainIdx].pt for m in good])
            m, inliers = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC,
                                                     ransacReprojThreshold=3.0)
            if m is not None and inliers is not None and int(inliers.sum()) >= MIN_INLIERS:
                return m.astype(np.float32), "sift_ransac"
    (dx, dy), _ = cv2.phaseCorrelate(a_gray.astype(np.float64), b_gray.astype(np.float64))
    return np.float32([[1, 0, dx], [0, 1, dy]]), "phase_correlation"


def dense_flow(a: np.ndarray, b: np.ndarray, params: dict | None = None, *,
               global_init: bool = True) -> np.ndarray:
    """Flow from a to b, shape (h, w, 2) float32, content displacement in pixels.

    With global_init: align b to a through the global transform T, Farneback on the residual r,
    then F(p) = T(p + r(p)) - p. Without it: plain Farneback.
    """
    ga, gb = to_gray(a), to_gray(b)
    p = dict(params or FARNEBACK)
    if not global_init:
        return cv2.calcOpticalFlowFarneback(ga, gb, None, **p)
    m, _ = global_motion(ga, gb)
    h, w = ga.shape
    b_aligned = cv2.warpAffine(gb, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)  # b_aligned(p) = b(T p)
    r = cv2.calcOpticalFlowFarneback(ga, b_aligned, None, **p)
    gx, gy = _grid(h, w)
    qx, qy = gx + r[..., 0], gy + r[..., 1]
    fx = m[0, 0] * qx + m[0, 1] * qy + m[0, 2] - gx
    fy = m[1, 0] * qx + m[1, 1] * qy + m[1, 2] - gy
    return np.dstack([fx, fy]).astype(np.float32)


def _grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return gx, gy


def _remap(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    return cv2.remap(image, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def backward_warp(image: np.ndarray, flow: np.ndarray, factor: float,
                  iterations: int = WARP_ITERATIONS) -> np.ndarray:
    """out(p) = image(q) where q + factor * flow(q) = p, by fixed-point iteration.

    iterations=1 is the plain one-step warp image(p - factor * flow(p)).
    """
    h, w = flow.shape[:2]
    gx, gy = _grid(h, w)
    f = np.float32(factor)
    qx, qy = gx - f * flow[..., 0], gy - f * flow[..., 1]
    for _ in range(iterations - 1):
        fq = _remap(flow, qx, qy)
        qx, qy = gx - f * fq[..., 0], gy - f * fq[..., 1]
    return _remap(image, qx, qy)


def consistency(flow_ab: np.ndarray, flow_ba: np.ndarray,
                sigma: float = CONSISTENCY_SIGMA_PX) -> np.ndarray:
    """Confidence in [0, 1] per pixel of A: does F_BA, sampled where F_AB lands, point back?"""
    h, w = flow_ab.shape[:2]
    gx, gy = _grid(h, w)
    back = _remap(flow_ba, gx + flow_ab[..., 0], gy + flow_ab[..., 1])
    err2 = np.sum((flow_ab + back) ** 2, axis=-1)
    return np.exp(-err2 / (2.0 * sigma ** 2)).astype(np.float32)


def interpolate(a: np.ndarray, b: np.ndarray, times, *, params: dict | None = None) -> np.ndarray:
    """In-between frames of two RGB uint8 keyframes at the given times in [0, 1].

    Returns (len(times), h, w, 3) uint8. Flow is computed once each way and reused for every t.
    """
    if a.shape != b.shape:
        raise ValueError(f"keyframes differ in shape: {a.shape} vs {b.shape}")
    f_ab = dense_flow(a, b, params)
    f_ba = dense_flow(b, a, params)
    c_a = consistency(f_ab, f_ba)
    c_b = consistency(f_ba, f_ab)
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    out = []
    for t in np.asarray(times, dtype=np.float64):
        warp_a = backward_warp(a32, f_ab, t)
        warp_b = backward_warp(b32, f_ba, 1.0 - t)
        w_a = (1.0 - t) * backward_warp(c_a, f_ab, t) + 1e-4
        w_b = t * backward_warp(c_b, f_ba, 1.0 - t) + 1e-4
        mix = (w_a[..., None] * warp_a + w_b[..., None] * warp_b) / (w_a + w_b)[..., None]
        out.append(np.clip(np.rint(mix), 0, 255).astype(np.uint8))
    return np.stack(out)


def flow_clip(start: np.ndarray, end: np.ndarray, num_frames: int, *, ease: bool = True,
              params: dict | None = None) -> np.ndarray:
    """A clip from start to end keyframe, both included, in-betweens by flow interpolation."""
    t = np.linspace(0.0, 1.0, num_frames)
    if ease:
        t = ease_in_out(t)
    frames = interpolate(start, end, t[1:-1], params=params) if num_frames > 2 else np.empty(
        (0, *start.shape), dtype=np.uint8)
    return np.concatenate([start[None], frames, end[None]])[:num_frames]


def keyframe_clip(image, move: str, *, end_image=None, fps: float = DEFAULT_FPS,
                  seconds: float = DEFAULT_SECONDS, size: tuple[int, int] = DEFAULT_SIZE,
                  zoom: float = DEFAULT_ZOOM, travel: float = DEFAULT_TRAVEL,
                  ease: bool = True) -> np.ndarray:
    """Still + move (+ optional end keyframe) -> (n, h, w, 3) uint8 frames.

    The start keyframe is the move's first framing of the still. The end keyframe is end_image
    (resized to size) when given, else the move's last framing of the same still.
    """
    img = prepare_still(image, size, zoom)
    n = num_frames_for(fps, seconds)
    windows = crop_windows(move, max(n, 2), (img.shape[1], img.shape[0]), size, zoom=zoom,
                           travel=travel, ease=ease)
    start = render_window(img, windows[0], size)
    if end_image is not None:
        end = cv2.resize(as_rgb_array(end_image), size, interpolation=cv2.INTER_AREA)
    else:
        end = render_window(img, windows[-1], size)
    return flow_clip(start, end, n, ease=ease)
