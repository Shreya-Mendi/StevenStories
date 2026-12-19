"""
Shotcheck, anime extension: Claude labels the anime frames from the same guide Shreya uses.

Option B (her call, 2026-12-17): Shreya labels the anime test split by hand, blind. Claude labels every
split. Agreement on the test split (anime_labels.py) decides whether Claude's train/val labels are
good enough to train on. Every reported test number uses her labels, never Claude's.

What Claude sees per frame:
  - system: the labeling guide, docs/anime_label_guide.md, word for word.
  - reference frames: EXAMPLES_PER_CLASS live-action frames per class from the shotcheck train split
    (hand-checked list below), shrunk to longest side REF_MAX_SIDE (the size of the anime frames),
    uploaded once through the Files API and referenced by id. They anchor Claude's class
    boundaries to the same labels the live-action ResNet was trained on, so both modes share one
    convention. --examples 0 turns them off (a pilot can compare the two).
  - the anime frame, inline, at the stored size (longest side 640).
  - output forced to a JSON schema: label (ECS CS MS FS LS DROP), confident (bool), reason (short).
Model claude-opus-5-5 by default, adaptive thinking (always on for this model), effort low by default: a
one-frame classification needs little reasoning. --effort raises it (the effort pilot, 2026-12-18, tests
whether more thinking on boundary calls lifts agreement with her labels). Prompt caching marks the end of the shared prefix
(guide + reference frames).

Two modes, both cost money, neither runs without Shreya's go:
  --pilot N   N test frames through the normal Messages API (full price, answers in minutes). Prints
              measured tokens and dollars per frame, and the projected cost of the full batch.
              Server-side refusal fallback is on (the claude-api default for this model).
  --submit    every frame in train/val/test as Message Batches (half price, done within 24 h; the
              Batches API does not take the fallbacks parameter). Batch ids are saved.
  --collect   fetch finished batches into labels_claude.csv.
Credentials come from the environment (ANTHROPIC_API_KEY, or an `ant auth login` profile); this
module never reads or stores a key.

Each pilot run is named <model>_<effort>_ex<per class>_ref<side>_g<guide sha256[:8]> and writes its own
data/processed/anime/labels_claude_pilot_<run>.csv and data/outputs/anime_claude_pilot_<run>.json, so
runs with different prompts or models never mix. Also writes labels_claude.csv, claude_batches.json and
claude_example_files.json.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from scripts.shotcheck.anime_catalog import OUT as ANIME_DIR
from scripts.shotcheck.anime_frames import DATA_ROOT
from scripts.shotcheck.frames import resolve_frame
from scripts.shotcheck.labels import SCALE5
from src.almighty.runlog import ROOT, save_results

MODEL = "claude-opus-5-5"
EFFORT = "low"
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
MAX_TOKENS = 2048
EXAMPLES_PER_CLASS = 2
# Reference frames are shrunk to the size of the anime frames being labeled. At full size (1280-1920 px)
# they were ~2,000 tokens each and made the shared prefix 20.8k tokens, ~73% of the pilot's cost per
# frame, and a batch that missed the cache would have paid all of it on every frame.
REF_MAX_SIDE = 640
SEED = 0
GUIDE = ROOT / "docs" / "anime_label_guide.md"
CHOICES = SCALE5 + ["DROP"]
BATCH_CHUNK = 1000                   # ~110 KB per request -> ~110 MB per batch, under the 256 MB cap
EXAMPLE_FILES = ANIME_DIR / "claude_example_files.json"
BATCHES = ANIME_DIR / "claude_batches.json"
FULL_OUT = ANIME_DIR / "labels_claude.csv"
OUT_FIELDS = ["post_id", "label", "confident", "reason", "model", "stop_reason", "input_tokens",
              "output_tokens", "cache_read_tokens", "cache_write_tokens", "mode"]

# $ per million tokens, from the claude-api skill's model table (cached 2026-11-03). Cache writes are
# 1.25x input; the Batches API halves everything.
PRICES = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01},
}

SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": CHOICES},
        "confident": {"type": "boolean"},
        "reason": {"type": "string", "description": "at most 15 words: where the frame cuts the main character"},
    },
    "required": ["label", "confident", "reason"],
    "additionalProperties": False,
}

SYSTEM = ("You label the shot size of single anime frames for a film-analysis dataset. Follow the "
          "labeling guide below exactly. Answer DROP only for the cases the guide lists. Set confident "
          "to false when the frame sits between two classes.\n\n")


# --- request building (pure, unit-tested) ----------------------------------------------------

def image_block_b64(path: Path) -> dict:
    data = base64.standard_b64encode(Path(path).read_bytes()).decode("utf-8")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def example_blocks(examples: list[dict]) -> list[dict]:
    """examples: [{"file_id": ..., "label": ...}]. The last block carries the cache marker."""
    if not examples:
        return []
    blocks = [{"type": "text", "text": "Reference frames from live-action films, labeled with the same "
                                       "five classes. Use them to calibrate the class boundaries."}]
    for ex in examples:
        blocks.append({"type": "image", "source": {"type": "file", "file_id": ex["file_id"]}})
        blocks.append({"type": "text", "text": f"Label: {ex['label']}"})
    blocks[-1]["cache_control"] = {"type": "ephemeral"}
    return blocks


def request_params(frame_path: Path, examples: list[dict], guide: str, model: str = MODEL,
                   effort: str = EFFORT) -> dict:
    system = [{"type": "text", "text": SYSTEM + guide}]
    if not examples:
        system[0]["cache_control"] = {"type": "ephemeral"}
    content = example_blocks(examples) + [
        {"type": "text", "text": "The anime frame to label:"},
        image_block_b64(frame_path),
    ]
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": system,
        "messages": [{"role": "user", "content": content}],
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
    }


def parse_message(msg, post_id: int, mode: str) -> dict:
    """One output row from a Message (sync or batch). Refusals and cut-offs keep an empty label."""
    u = msg.usage
    row = {"post_id": post_id, "model": msg.model, "stop_reason": msg.stop_reason, "mode": mode,
           "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
           "cache_read_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
           "cache_write_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
           "label": "", "confident": "", "reason": ""}
    if msg.stop_reason != "end_turn":
        return row
    text = next((b.text for b in msg.content if getattr(b, "type", "") == "text"), "")
    try:
        out = json.loads(text)
    except json.JSONDecodeError:
        row["stop_reason"] = "unparsed"
        return row
    if out.get("label") in CHOICES:
        row.update(label=out["label"], confident=int(bool(out.get("confident"))), reason=out.get("reason", "")[:200])
    return row


def dollars(rows: pd.DataFrame, model: str, batch: bool) -> float:
    p = PRICES[model]
    cost = (rows["input_tokens"].sum() * p["input"] + rows["output_tokens"].sum() * p["output"]
            + rows["cache_read_tokens"].sum() * p["cache_read"]
            + rows["cache_write_tokens"].sum() * p["input"] * 1.25) / 1e6
    return float(cost * (0.5 if batch else 1.0))


# --- frames and examples ---------------------------------------------------------------------

def all_frames() -> pd.DataFrame:
    parts = [pd.read_csv(ANIME_DIR / f"frames_{s}.csv").assign(split=s) for s in ("test", "val", "train")]
    return pd.concat(parts, ignore_index=True)


# Reference frames, two per class, from the live-action train split (never val or test). Chosen by
# Claude on 2026-12-17 by eye: 6 seeded candidates per class (seed 1; 8 more full shots, seed 2), keeping
# frames whose trailerShotScale label clearly matches the guide. trailerShotScale has label noise (a
# waist-up "CS", a whole-body "MS", a bridge with no person as "FS"), and a wrong reference would teach
# Claude the wrong boundary.
EXAMPLES = [
    ("ECS", "trailershotscale/images/tt2180317_shot_0081_3.jpg"),
    ("ECS", "trailershotscale/images/tt2180317_shot_0031_3.jpg"),
    ("CS", "trailershotscale/images/tt2195652_shot_0026_3.jpg"),
    ("CS", "trailershotscale/images/tt2224307_shot_0050_3.jpg"),
    ("MS", "trailershotscale/images/tt2225628_shot_0042_3.jpg"),
    ("MS", "trailershotscale/images/tt2145903_shot_0035_3.jpg"),
    ("FS", "trailershotscale/images/tt2272350_shot_0024_3.jpg"),
    ("FS", "trailershotscale/images/tt2172127_shot_0008_3.jpg"),
    ("LS", "trailershotscale/images/tt2233406_shot_0020_3.jpg"),
    ("LS", "trailershotscale/images/tt2292679_shot_0008_3.jpg"),
]


def pick_examples(per_class: int = EXAMPLES_PER_CLASS) -> pd.DataFrame:
    rows = pd.DataFrame(EXAMPLES, columns=["label5", "path"])
    return rows.groupby("label5", sort=False).head(per_class).reset_index(drop=True)


def reference_jpeg(path: Path, max_side: int = REF_MAX_SIDE) -> bytes:
    """The reference frame as JPEG bytes, longest side at most max_side, aspect ratio kept."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def upload_examples(client, per_class: int) -> list[dict]:
    """Upload the shrunk reference frames once; reuse ids until they expire (7 days)."""
    if per_class == 0:
        return []
    if EXAMPLE_FILES.exists():
        saved = json.loads(EXAMPLE_FILES.read_text())
        if (saved["per_class"] == per_class and saved.get("ref_max_side") == REF_MAX_SIDE
                and saved["expires"] > time.time() + 86400):
            return saved["examples"]
    out = []
    for r in pick_examples(per_class).itertuples():
        data = reference_jpeg(resolve_frame(r.path))
        f = client.files.upload(file=(Path(r.path).name, data, "image/jpeg"), expires_in_seconds=7 * 86400)
        out.append({"file_id": f.id, "label": r.label5, "path": r.path})
    EXAMPLE_FILES.write_text(json.dumps({"per_class": per_class, "ref_max_side": REF_MAX_SIDE,
                                         "expires": time.time() + 7 * 86400, "examples": out}, indent=1))
    return out


def guide_version() -> str:
    """First 8 hex digits of the guide's sha256: a guide edit makes a new run, never overwrites one."""
    return hashlib.sha256(GUIDE.read_bytes()).hexdigest()[:8]


def run_name(model: str, per_class: int, effort: str = EFFORT) -> str:
    return f"{model}_{effort}_ex{per_class}_ref{REF_MAX_SIDE}_g{guide_version()}"


def pilot_path(run: str) -> Path:
    return ANIME_DIR / f"labels_claude_pilot_{run}.csv"


def write_rows(path: Path, rows: list[dict]) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, OUT_FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in OUT_FIELDS})


# --- the three modes -------------------------------------------------------------------------

def pilot(client, n: int, per_class: int, model: str, effort: str = EFFORT) -> dict:
    guide = GUIDE.read_text()
    examples = upload_examples(client, per_class)
    frames = pd.read_csv(ANIME_DIR / "frames_test.csv").head(n)

    def one(r):
        params = request_params(DATA_ROOT / r.path, examples, guide, model, effort)
        msg = client.beta.messages.create(**params, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        return parse_message(msg, int(r.shot), "pilot")

    run = run_name(model, per_class, effort)
    t0 = time.time()
    first = one(next(frames.itertuples()))          # writes the cache before the rest run
    with ThreadPoolExecutor(4) as pool:
        rows = [first] + list(pool.map(one, list(frames.itertuples())[1:]))
    out = pilot_path(run)
    if out.exists():
        out.unlink()                                # a rerun replaces its own run, never appends
    write_rows(out, rows)
    df = pd.DataFrame(rows)
    n_all = len(all_frames())
    per_frame_sync = dollars(df, model, batch=False) / len(df)
    report = {
        "run": run, "model": model, "effort": effort, "examples_per_class": per_class,
        "ref_max_side": REF_MAX_SIDE, "frames": len(df),
        "labels": df["label"].value_counts().to_dict(), "stop_reasons": df["stop_reason"].value_counts().to_dict(),
        "mean_tokens": {c: round(float(df[c].mean()), 1) for c in
                        ["input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"]},
        "pilot_dollars": round(dollars(df, model, batch=False), 3),
        "dollars_per_frame_sync": round(per_frame_sync, 5),
        "frames_in_all_splits": n_all,
        "projected_full_batch_dollars": round(per_frame_sync * 0.5 * n_all, 2),
        "seconds": round(time.time() - t0, 1),
    }
    save_results(f"anime_claude_pilot_{run}", stage="shotcheck", model=f"claude_labeler_{model}", split="test",
                 n={"frames": len(df)}, metrics={}, seed=SEED, code_files=[__file__, GUIDE],
                 config={"effort": effort, "max_tokens": MAX_TOKENS, "examples_per_class": per_class,
                         "ref_max_side": REF_MAX_SIDE},
                 seconds=time.time() - t0, extra=report)
    return report


def submit(client, per_class: int, model: str, effort: str = EFFORT) -> list[str]:
    guide = GUIDE.read_text()
    examples = upload_examples(client, per_class)
    frames = all_frames()
    ids = []
    for start in range(0, len(frames), BATCH_CHUNK):
        chunk = frames.iloc[start:start + BATCH_CHUNK]
        reqs = [{"custom_id": f"sakuga-{int(r.shot)}",
                 "params": request_params(DATA_ROOT / r.path, examples, guide, model, effort)}
                for r in chunk.itertuples()]
        batch = client.messages.batches.create(requests=reqs)
        ids.append(batch.id)
    saved = json.loads(BATCHES.read_text()) if BATCHES.exists() else []
    saved.append({"model": model, "effort": effort, "examples_per_class": per_class, "batch_ids": ids,
                  "frames": len(frames), "run": run_name(model, per_class, effort),
                  "submitted": time.strftime("%Y-%m-%dT%H:%M:%S")})
    BATCHES.write_text(json.dumps(saved, indent=1))
    return ids


def collect(client) -> dict:
    run = json.loads(BATCHES.read_text())[-1]
    rows, status = [], {}
    for bid in run["batch_ids"]:
        b = client.messages.batches.retrieve(bid)
        status[bid] = b.processing_status
        if b.processing_status != "ended":
            continue
        for res in client.messages.batches.results(bid):
            post_id = int(res.custom_id.split("-", 1)[1])
            if res.result.type == "succeeded":
                rows.append(parse_message(res.result.message, post_id, "batch"))
            else:
                rows.append({"post_id": post_id, "stop_reason": res.result.type, "mode": "batch"})
    if rows and all(s == "ended" for s in status.values()):
        if FULL_OUT.exists():
            FULL_OUT.unlink()       # one complete, consistent file per collected run
        write_rows(FULL_OUT, rows)
    done = pd.DataFrame(rows) if rows else pd.DataFrame(columns=OUT_FIELDS)
    cost = dollars(done.fillna(0), run["model"], batch=True) if len(done) else 0.0
    return {"status": status, "rows": len(rows), "dollars": round(cost, 2)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", type=int, metavar="N")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--collect", action="store_true")
    ap.add_argument("--examples", type=int, default=EXAMPLES_PER_CLASS, help="reference frames per class")
    ap.add_argument("--model", default=MODEL, choices=sorted(PRICES))
    ap.add_argument("--effort", default=EFFORT, choices=EFFORTS)
    args = ap.parse_args(argv)
    import anthropic                       # imported here so tests and the rest of shotcheck never need it
    client = anthropic.Anthropic()
    if args.pilot:
        print(json.dumps(pilot(client, args.pilot, args.examples, args.model, args.effort), indent=1))
    elif args.submit:
        print("submitted:", submit(client, args.examples, args.model, args.effort))
    else:
        print(json.dumps(collect(client), indent=1))


if __name__ == "__main__":
    main()
