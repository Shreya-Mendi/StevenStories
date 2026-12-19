"""
Shotcheck, anime extension, step 2: one frame per chosen Sakugabooru clip, streamed, nothing stored.

The Mac had ~15 GB free (97% full) on 2026-12-17 and the chosen clips sit in ~57 GB of tars, so the
tars are never downloaded. Each tar is opened over HTTP range reads (huggingface_hub HfFileSystem):
tarfile reads the 512-byte member headers and seeks past every clip we did not choose, and reads the
bytes of a chosen clip in one request (checked on tar 5: 302 headers read in 26 s, 9.9 MB fetched).
A chosen clip is written to a temp file, decoded, and deleted; only the frame is kept.

Which frame. A Sakugabooru clip often strings several cuts together, and a frame from across a cut
mixes two framings. So the clip is decoded twice at low cost:
  1. pass one reads every frame as a 64x36 thumbnail and marks a cut where the HSV color histogram
     changes sharply (correlation under CUT_CORR). Anime holds drawings for 2-3 frames ("on twos")
     and flashes white on impacts, so a "shot" shorter than MIN_SHOT_FRAMES is not trusted as a shot.
  2. pass two decodes up to the middle frame of the longest shot and keeps it.
Frames that cannot be labeled are dropped here with the reason logged: unreadable clip, no shot of
MIN_SHOT_FRAMES, near-black (99th-percentile gray under BLACK_P99, the trailer rule), or flat (gray
standard deviation under FLAT_STD: white flashes, solid color cards). Text cards and other unlabelable
frames are left to the labelers, who can mark a frame "drop".

Saved as data/raw/sakuga/frames/<post_id>.jpg, longest side MAX_SIDE, JPEG quality 92; paths in the
log are relative to the data root (data/raw), like the trailer frames, so frames.load_frame and its
black-bar trim work unchanged. The run is resumable: data/processed/anime/frames_log.csv has one row
per clip tried, and a clip already in it is skipped.

Writes data/raw/sakuga/frames/*.jpg, data/processed/anime/frames_log.csv and
data/outputs/anime_frames_report.json.
"""

import argparse
import csv
import json
import os
import re
import tarfile
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from scripts.shotcheck.anime_catalog import OUT as ANIME_DIR
from src.almighty.runlog import ROOT, save_results

REPO = "datasets/trojblue/sakugabooru2025"
DATA_ROOT = ROOT / "data" / "raw"
FRAMES_REL = Path("sakuga") / "frames"
FRAMES_DIR = DATA_ROOT / FRAMES_REL
TMP_DIR = ANIME_DIR / "_clips_tmp"
LOG = ANIME_DIR / "frames_log.csv"
LOG_FIELDS = ["post_id", "tar", "status", "reason", "n_frames", "n_shots", "shot_len", "frame_idx",
              "width", "height", "path", "clip_mb", "seconds"]

THUMB = (64, 36)
CUT_CORR = 0.6          # histogram correlation below this between consecutive frames = a cut
MIN_SHOT_FRAMES = 6     # ~0.25 s at 24 fps; shorter runs are flashes or smears, not shots
MAX_FRAMES = 3000       # ~2 min at 24 fps; longer clips are read only this far
BLACK_P99 = 20          # same rule as the trailer frames (make_dataset.BLACK_P99)
FLAT_STD = 6.0
MAX_SIDE = 640
JPEG_QUALITY = 92
MEMBER = re.compile(r"^(?:.*/)?sakuga_(\d+)\.(mp4|webm)$")


# --- frame choice (pure functions, unit-tested) ---------------------------------------------

def thumb_hist(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(cv2.resize(bgr, THUMB, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, h).flatten()


def shots_from_hists(hists: list[np.ndarray], cut_corr: float = CUT_CORR) -> list[tuple[int, int]]:
    """[start, end) frame ranges between cuts."""
    if not hists:
        return []
    bounds = [0]
    for i in range(1, len(hists)):
        if cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_CORREL) < cut_corr:
            bounds.append(i)
    bounds.append(len(hists))
    return [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]


def pick_frame(shots: list[tuple[int, int]], min_len: int = MIN_SHOT_FRAMES) -> tuple[int, int] | None:
    """(frame index, shot length) of the middle of the longest shot, or None if every shot is too short.
    Ties go to the earlier shot."""
    if not shots:
        return None
    a, b = max(shots, key=lambda s: (s[1] - s[0], -s[0]))
    if b - a < min_len:
        return None
    return (a + b) // 2, b - a


def frame_problem(bgr: np.ndarray) -> str | None:
    gray = cv2.cvtColor(cv2.resize(bgr, (128, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    if np.percentile(gray, 99) < BLACK_P99:
        return "black"
    if gray.std() < FLAT_STD:
        return "flat"
    return None


def resize_max_side(bgr: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    h, w = bgr.shape[:2]
    s = max_side / max(h, w)
    return bgr if s >= 1 else cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def frame_from_clip(path: str | Path) -> tuple[np.ndarray | None, dict]:
    """Decode a clip file, return (chosen frame BGR or None, info with the reason when None)."""
    info = {"n_frames": 0, "n_shots": 0, "shot_len": 0, "frame_idx": -1}
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None, {**info, "reason": "unreadable"}
    hists = []
    while len(hists) < MAX_FRAMES:
        ok, bgr = cap.read()
        if not ok:
            break
        hists.append(thumb_hist(bgr))
    cap.release()
    info["n_frames"] = len(hists)
    if not hists:
        return None, {**info, "reason": "no_frames"}
    shots = shots_from_hists(hists)
    info["n_shots"] = len(shots)
    pick = pick_frame(shots)
    if pick is None:
        return None, {**info, "reason": "no_long_shot"}
    idx, info["shot_len"] = pick
    info["frame_idx"] = idx
    cap = cv2.VideoCapture(str(path))
    frame = None
    for _ in range(idx + 1):
        ok, frame = cap.read()
        if not ok:
            frame = None
            break
    cap.release()
    if frame is None:
        return None, {**info, "reason": "seek_failed"}
    problem = frame_problem(frame)
    if problem:
        return None, {**info, "reason": problem}
    return frame, {**info, "reason": ""}


# --- streaming ------------------------------------------------------------------------------

class Log:
    """Append-only CSV, safe across threads; remembers which clips are done."""

    def __init__(self, path: Path = LOG):
        self.path = path
        self.lock = threading.Lock()
        self.done = set()
        if path.exists():
            self.done = set(pd.read_csv(path, usecols=["post_id"])["post_id"].astype(int))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, LOG_FIELDS).writeheader()

    def write(self, row: dict) -> None:
        with self.lock:
            with open(self.path, "a", newline="") as f:
                csv.DictWriter(f, LOG_FIELDS).writerow({k: row.get(k, "") for k in LOG_FIELDS})
            self.done.add(int(row["post_id"]))


def clip_row(post_id: int, tar: int, ext: str, data: bytes) -> dict:
    """Runs in a worker process: clip bytes -> saved frame + one log row. Never raises."""
    t0 = time.time()
    row = {"post_id": post_id, "tar": tar, "clip_mb": round(len(data) / 1e6, 2)}
    try:
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=f".{ext}", dir=TMP_DIR)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            frame, info = frame_from_clip(tmp)
        finally:
            os.unlink(tmp)
        row.update(info)
        if frame is None:
            row["status"] = "dropped"
        else:
            frame = resize_max_side(frame)
            FRAMES_DIR.mkdir(parents=True, exist_ok=True)
            ok = cv2.imwrite(str(FRAMES_DIR / f"{post_id}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:   # imwrite returns False instead of raising, e.g. on a full disk
                raise OSError("frame not written")
            row.update(status="kept", width=frame.shape[1], height=frame.shape[0],
                       path=(FRAMES_REL / f"{post_id}.jpg").as_posix())
    except Exception as e:  # one bad clip must not stop a 3,000-clip run
        row.update(status="dropped", reason=f"error:{type(e).__name__}")
    row["seconds"] = round(time.time() - t0, 2)
    return row


def stream_tar(tar: int, wanted: set[int], log: Log, pool, max_pending: int = 6) -> dict:
    """Read one tar's headers over HTTP, hand each wanted clip's bytes to the decode pool."""
    from huggingface_hub import HfFileSystem
    todo = wanted - log.done
    stats = {"tar": tar, "wanted": len(wanted), "todo": len(todo), "found": 0, "headers": 0}
    if not todo:
        return stats
    t0 = time.time()
    fs = HfFileSystem()
    pending = []
    with fs.open(f"{REPO}/train/{tar}.tar", "rb", block_size=64 * 1024, cache_type="readahead") as f:
        with tarfile.open(fileobj=f, mode="r:") as tf:
            for m in tf:
                stats["headers"] += 1
                hit = MEMBER.match(m.name)
                if not (m.isfile() and hit and int(hit.group(1)) in todo):
                    continue
                data = tf.extractfile(m).read()
                stats["found"] += 1
                fut = pool.submit(clip_row, int(hit.group(1)), tar, hit.group(2), data)
                fut.add_done_callback(lambda f: log.write(f.result()))
                pending.append(fut)
                if len(pending) >= max_pending:
                    pending.pop(0).result()
                if stats["found"] == len(todo):
                    break
    for p in pending:
        p.result()
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tars", type=int, nargs="*", help="only these tars (default: every tar in the catalog)")
    ap.add_argument("--workers", type=int, default=8, help="decode processes (the Mac has 10 cores)")
    ap.add_argument("--parallel-tars", type=int, default=3)
    args = ap.parse_args(argv)
    t0 = time.time()
    catalog = pd.read_csv(ANIME_DIR / "catalog.csv")
    tars = sorted(set(catalog["tar"]) if not args.tars else set(args.tars))
    log = Log()
    stats = []
    with ProcessPoolExecutor(args.workers) as pool, ThreadPoolExecutor(args.parallel_tars) as readers:
        jobs = {t: readers.submit(stream_tar, t, set(catalog.loc[catalog["tar"] == t, "post_id"]), log, pool)
                for t in tars}
        for t, j in jobs.items():
            s = j.result()
            stats.append(s)
            print(json.dumps(s), flush=True)
    done = pd.read_csv(LOG)
    done = done[done["post_id"].isin(catalog["post_id"])]
    report = {
        "clips_in_catalog": int(len(catalog)),
        "clips_tried": int(len(done)),
        "kept": int((done["status"] == "kept").sum()),
        "dropped_by_reason": dict(Counter(done.loc[done["status"] == "dropped", "reason"])),
        "not_found_in_tar": int(len(catalog) - len(done)),
        "clip_gb_streamed": round(float(done["clip_mb"].sum()) / 1e3, 2),
        "median_frames_per_clip": float(done["n_frames"].median()),
        "median_shots_per_clip": float(done["n_shots"].median()),
        "tar_stats": stats,
    }
    save_results("anime_frames_report", stage="shotcheck", model="anime_frames", split="all",
                 n={"kept": report["kept"], "tried": report["clips_tried"]}, metrics={},
                 code_files=[__file__], seconds=time.time() - t0,
                 config={"cut_corr": CUT_CORR, "min_shot_frames": MIN_SHOT_FRAMES, "black_p99": BLACK_P99,
                         "flat_std": FLAT_STD, "max_side": MAX_SIDE, "max_frames": MAX_FRAMES},
                 extra=report)
    print(json.dumps({k: v for k, v in report.items() if k != "tar_stats"}, indent=1))


if __name__ == "__main__":
    main()
