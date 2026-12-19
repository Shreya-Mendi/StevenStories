"""
Shotcheck stage: look at the frames before any model.

Answers: image sizes, how many frames carry letterbox or pillarbox bars (trimmed before every model),
whether any ShotBench frame is a near-duplicate of a trailerShotScale frame (trailers are cut from
films, so the cross-dataset test could leak), and a contact sheet of 5 frames per class per source.

Near-duplicates use a difference hash (dHash: 8x9 grayscale gradient signs, 64 bits); a Hamming
distance <= DUP_BITS between two frames counts as the same picture.
Writes data/outputs/shotcheck_data_report.json and data/outputs/figures/shotcheck_samples.jpg.
"""

import json
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from scripts.shotcheck.frames import load_frame, resolve_frame
from scripts.shotcheck.labels import SCALE5
from scripts.shotcheck.make_dataset import load_split
from src.almighty.runlog import OUTPUTS

DUP_BITS = 6
SAMPLE_FRAMES = 1500   # bar check sample size per source


def dhash(path) -> int:
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def has_bars(path) -> bool:
    with Image.open(path) as im:
        raw = np.asarray(im.convert("RGB"))
    return load_frame(path).shape != raw.shape


def contact_sheet(rows: list[tuple[str, list]], path, thumb=(192, 108)) -> None:
    w, h = thumb
    sheet = Image.new("RGB", (120 + 5 * (w + 4), len(rows) * (h + 4)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (title, paths) in enumerate(rows):
        draw.text((4, r * (h + 4) + h // 2), title, fill="black")
        for c, p in enumerate(paths[:5]):
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail(thumb)
                sheet.paste(im, (120 + c * (w + 4), r * (h + 4)))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=85)


def main():
    rng = np.random.default_rng(0)
    trailer = {s: load_split(s) for s in ("train", "val", "test")}
    shotbench = load_split("shotbench")
    report = {}

    sizes = Counter()
    for df in list(trailer.values()) + [shotbench]:
        for p in df.sample(min(300, len(df)), random_state=0)["path"]:
            with Image.open(resolve_frame(p)) as im:
                sizes[f"{df['source'].iloc[0]} {im.size[0]}x{im.size[1]}"] += 1
    report["image_sizes_sampled"] = dict(sizes.most_common(12))

    t_all = trailer["train"]
    for name, df in (("trailershotscale", t_all), ("shotbench", shotbench)):
        sample = df.sample(min(SAMPLE_FRAMES, len(df)), random_state=0)
        report[f"bars_trimmed_share_{name}"] = round(float(np.mean([has_bars(resolve_frame(p)) for p in sample["path"]])), 4)

    every = [df for df in trailer.values()]
    import pandas as pd
    every = pd.concat(every)
    t_hash = np.array([dhash(resolve_frame(p)) for p in every["path"]], dtype=np.uint64)
    s_hash = np.array([dhash(resolve_frame(p)) for p in shotbench["path"]], dtype=np.uint64)
    dups = []
    for i, h in enumerate(s_hash):
        dist = np.array([bin(int(x)).count("1") for x in np.bitwise_xor(t_hash, h)])
        j = int(dist.argmin())
        if dist[j] <= DUP_BITS:
            dups.append({"shotbench": shotbench["path"].iloc[i], "trailer": every["path"].iloc[j],
                         "split": "train" if j < len(t_all) else "val/test", "bits": int(dist[j])})
    report["shotbench_near_duplicates_in_trailer"] = {"threshold_bits": DUP_BITS, "count": len(dups),
                                                       "items": dups[:20]}

    rows = []
    for label in SCALE5:
        pick = t_all[t_all["label5"] == label].drop_duplicates(["film", "shot"]).sample(5, random_state=1)
        rows.append((f"trailer {label}", [resolve_frame(p) for p in pick["path"]]))
    for label in SCALE5:
        pick = shotbench[shotbench["label5"] == label].sample(5, random_state=1)
        rows.append((f"shotbench {label}", [resolve_frame(p) for p in pick["path"]]))
    fig = OUTPUTS / "figures" / "shotcheck_samples.jpg"
    contact_sheet(rows, fig)
    report["contact_sheet"] = str(fig.relative_to(OUTPUTS.parent.parent))

    (OUTPUTS / "shotcheck_data_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "shotbench_near_duplicates_in_trailer"}, indent=1))
    d = report["shotbench_near_duplicates_in_trailer"]
    print(f"ShotBench frames with a near-duplicate in trailerShotScale (<= {DUP_BITS} bits): {d['count']}")
    for item in d["items"][:5]:
        print("  ", item)


if __name__ == "__main__":
    main()
