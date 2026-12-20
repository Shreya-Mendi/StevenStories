"""Build the reference frame index: one cropped middle frame per train and val trailer shot.

Per frame (feature extraction with frozen pretrained models, no training):
  people  YOLOX-L boxes + DWPose whole-body keypoints (ONNX Runtime, CPU), main-people count
  depth   Depth-Anything-V2-Small relative depth, near = bright, as an 8-bit PNG (MPS)
  clip    CLIP ViT-L/14 image embedding, the same model the stills graders use (MPS)

Passes run one model at a time (the 16 GB Mac) and each saves its output, so a stopped build resumes
at the next pass. Writes data/processed/reference/ (git-ignored: derived from unlicensed trailer
frames, structure only) and data/outputs/reference_index.json.

    python -m scripts.reference.build_index            # every pass not yet done
    python -m scripts.reference.build_index --force people depth
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from scripts.reference import frames as F
from scripts.reference import people as P
from scripts.stills.graders import CLIP_MODEL_ID
from src.almighty.runlog import save_results

OUT = F.ROOT / "data" / "processed" / "reference"
DEPTH_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DEPTH_WIDTH = 768
PASSES = ("frames", "people", "depth", "clip")
CLASSES = ("ECS", "CS", "MS", "FS", "LS")
CODE = [Path(__file__), Path(F.__file__), Path(P.__file__), F.ROOT / "scripts" / "stills" / "graders.py"]


def paths(out: Path = OUT) -> dict[str, Path]:
    return {"index": out / "index.parquet", "people": out / "people.parquet", "poses": out / "poses.jsonl",
            "depth": out / "depth", "depth_done": out / "depth" / "_done", "clip": out / "clip_image.npy",
            "log": out / "build_log.json"}


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def free(dev: str):
    import gc
    import torch
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()


# --- passes -----------------------------------------------------------------------------------

def pass_frames(p: dict, limit: int | None = None) -> dict:
    frames = F.split_frames()
    index = F.index_shots(frames)
    if limit:                                   # smoke runs: a few shots per class, their films' frames
        index = index.groupby("label5").head(max(1, limit // 5)).reset_index(drop=True)
        frames = frames[frames.film.isin(index.film)]
    index = F.crop_fractions(index, frames)
    sizes = [Image.open(F.RAW / path).size for path in index.path]
    boxes = [F.crop_box(w, h, tb, lr) for (w, h), tb, lr in zip(sizes, index.crop_tb, index.crop_lr)]
    index["width"] = [b[2] - b[0] for b in boxes]
    index["height"] = [b[3] - b[1] for b in boxes]
    index.to_parquet(p["index"], index=False)
    return {"frames_measured": len(frames)}


def pass_people(p: dict, index: pd.DataFrame) -> dict:
    finder = P.PeopleFinder(["CPUExecutionProvider"])
    rows = []
    with open(p["poses"], "w") as f:
        for i, r in enumerate(index.itertuples(), 1):
            pic = np.asarray(F.load_picture(r))
            h, w = pic.shape[:2]
            found = finder(pic)
            main = P.main_people(found)
            scale = np.array([w, h], np.float32)
            f.write(json.dumps({"ref_id": r.ref_id, "people": [
                {"box": np.round((q.box / np.tile(scale, 2)).astype(float), 4).tolist(), "score": round(q.score, 4),
                 "main": bool(m),
                 "keypoints": np.round(np.c_[q.keypoints / scale, q.scores].astype(float), 4).tolist()}
                for q, m in zip(found, main)]}) + "\n")
            heights = [(q.box[3] - q.box[1]) / h for q in found]
            rows.append({"ref_id": r.ref_id, "n_boxes": len(found), "people": int(sum(main)),
                         "top_box_h": float(max(heights, default=0.0)), "mean_gray": float(pic.mean())})
            if i % 250 == 0:
                print(f"  people {i}/{len(index)}", flush=True)
    pd.DataFrame(rows).to_parquet(p["people"], index=False)
    return {"providers": finder.providers}


def pass_depth(p: dict, index: pd.DataFrame) -> dict:
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    dev = device()
    proc = AutoImageProcessor.from_pretrained(DEPTH_ID)
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_ID).to(dev).eval()
    p["depth"].mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(index.itertuples(), 1):
        pic = F.load_picture(r)
        size = (round(DEPTH_WIDTH * pic.height / pic.width), DEPTH_WIDTH)
        with torch.no_grad():
            d = model(**proc(images=pic, return_tensors="pt").to(dev)).predicted_depth
            d = torch.nn.functional.interpolate(d[:, None], size=size, mode="bilinear", align_corners=False)[0, 0]
        d = d.float().cpu().numpy()
        d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
        Image.fromarray((d * 255).round().astype(np.uint8)).save(p["depth"] / f"{r.ref_id}.png")
        if i % 250 == 0:
            print(f"  depth {i}/{len(index)}", flush=True)
    p["depth_done"].write_text(str(len(index)))
    del model
    free(dev)
    return {"device": dev}


def pass_clip(p: dict, index: pd.DataFrame) -> dict:
    from scripts.stills.graders import ClipEmbedder
    dev = device()
    clip = ClipEmbedder(device=dev, batch_size=16)
    emb = clip.pictures(F.load_picture(r) for r in index.itertuples())
    np.save(p["clip"], emb.astype(np.float32))
    del clip
    free(dev)
    return {"device": dev, "dim": int(emb.shape[1])}


def done(p: dict, name: str) -> bool:
    return {"frames": p["index"], "people": p["people"], "depth": p["depth_done"], "clip": p["clip"]}[name].exists()


# --- summary ----------------------------------------------------------------------------------

def summarize(index: pd.DataFrame, people: pd.DataFrame) -> dict:
    d = index.merge(people, on="ref_id")
    per = {}
    for c in CLASSES:
        g = d[d.label5 == c]
        per[c] = {"n": len(g), "any_box": round(float((g.n_boxes > 0).mean()), 4),
                  "people": {str(k): int(v) for k, v in g.people.clip(upper=3).value_counts().sort_index().items()},
                  "median_top_box_h": round(float(g.top_box_h.median()), 4)}
    heights = [per[c]["median_top_box_h"] for c in reversed(CLASSES)]
    aspect = d.width / d.height
    return {"per_class": per,
            "box_height_rises_LS_to_ECS": bool(all(a <= b for a, b in zip(heights, heights[1:]))),
            "cropped_top_bottom": round(float((d.crop_tb > 0).mean()), 4),
            "cropped_sides": round(float((d.crop_lr > 0).mean()), 4),
            "picture_aspect": {k: round(float(v), 3) for k, v in aspect.describe()[["min", "50%", "max"]].items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--force", nargs="*", default=[], choices=PASSES)
    ap.add_argument("--out", type=Path, default=OUT, help="smoke runs write elsewhere")
    ap.add_argument("--limit", type=int, default=None, help="smoke run on about this many frames")
    a = ap.parse_args(argv)
    p = paths(a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    log = json.loads(p["log"].read_text()) if p["log"].exists() else {"seconds": {}, "info": {}}
    seconds, info = log["seconds"], log["info"]
    for name in PASSES:
        if done(p, name) and name not in a.force:
            print(f"[reference] {name}: already built")
            continue
        print(f"[reference] {name} ...", flush=True)
        t = time.time()
        if name == "frames":
            info[name] = pass_frames(p, a.limit)
        else:
            info[name] = globals()[f"pass_{name}"](p, pd.read_parquet(p["index"]))
        seconds[name] = round(time.time() - t, 1)
        print(f"[reference] {name}: {seconds[name]} s", flush=True)
        p["log"].write_text(json.dumps({"seconds": seconds, "info": info}, indent=1))

    index, people = pd.read_parquet(p["index"]), pd.read_parquet(p["people"])
    clip = np.load(p["clip"])
    if len(clip) != len(index) or len(people) != len(index):
        raise RuntimeError("index, people and clip rows disagree; rebuild with --force")
    from huggingface_hub import hf_hub_download
    weights = {f"{CLIP_MODEL_ID}/model.safetensors": hf_hub_download(CLIP_MODEL_ID, "model.safetensors"),
               f"{DEPTH_ID}/model.safetensors": hf_hub_download(DEPTH_ID, "model.safetensors"),
               **{f"{P.REPO}/{k}": v for k, v in zip((P.DET_FILE, P.POSE_FILE), P.weight_paths().values())}}
    metrics = summarize(index, people)
    if a.out != OUT:
        print(json.dumps(metrics, indent=1))
        return
    save_results("reference_index", stage="reference",
                 model=f"{CLIP_MODEL_ID} + {P.REPO} ({P.DET_FILE}, {P.POSE_FILE}) + {DEPTH_ID}",
                 split="train+val middle frames", n={"frames": len(index), "films": int(index.film.nunique()),
                                                     "by_split": index.split.value_counts().to_dict()},
                 metrics=metrics, code_files=CODE, seconds=sum(seconds.values()) or None,
                 config={"bar_mean": F.BAR_MEAN, "bar_p98": F.BAR_P98, "person_score": P.PERSON_SCORE,
                         "nms_iou": P.NMS_IOU, "main_height": P.MAIN_HEIGHT, "keypoint_score": P.KEYPOINT_SCORE,
                         "depth_width": DEPTH_WIDTH},
                 extra={"pass_seconds": seconds, "pass_info": info,
                        "weights_sha256": {k: sha256(v) for k, v in weights.items()}})
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
