"""Contact sheet of planned shots next to their retrieved reference frames, for a human check.

One row per shot: the planned shot as text, the top-1 frame (bars cropped), its pose image, its depth
map, and the next four candidates as thumbnails. The sheet shows trailer pixels, so it stays local
(git-ignored); only the structure ever reaches generation.

    python -m scripts.reference.contact_sheet --slug round-one
    python -m scripts.reference.contact_sheet --slug eval --per-scale 2
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.reference import frames as F
from scripts.reference import people as P
from scripts.reference.build_index import CLASSES, paths
from scripts.reference.find_reference import load_index

ROOT = F.ROOT
PANEL = (320, 180)
TEXT_W = 380


def fit(im: Image.Image, size=PANEL) -> Image.Image:
    """Letterbox an image into a fixed panel on black."""
    im = im.copy()
    im.thumbnail(size)
    out = Image.new("RGB", size)
    out.paste(im, ((size[0] - im.width) // 2, (size[1] - im.height) // 2))
    return out


def load_poses(ref_ids: set[str], poses_path: Path) -> dict[str, list[dict]]:
    out = {}
    with open(poses_path) as f:
        for line in f:
            j = json.loads(line)
            if j["ref_id"] in ref_ids:
                out[j["ref_id"]] = j["people"]
    return out


def pose_image(people: list[dict], w: int, h: int) -> Image.Image:
    found = [P.Person(np.array(q["box"]) * [w, h, w, h], q["score"],
                      np.array(q["keypoints"])[:, :2] * [w, h], np.array(q["keypoints"])[:, 2]) for q in people]
    return Image.fromarray(P.draw_pose(found, h, w))


def text_panel(r: dict, font, small) -> Image.Image:
    im = Image.new("RGB", (TEXT_W, PANEL[1]), (24, 24, 24))
    d = ImageDraw.Draw(im)
    t = r["refs"][0]
    d.text((8, 6), f"{r['shot_id']}  {r['scale']}  people {r['people']}", fill=(255, 220, 90), font=font)
    d.text((8, 28), f"{r['fallback']}: {r['candidates']} of {r['size_pool']} {r['scale']} frames | clip {t['clip']:.3f}",
           fill=(170, 170, 170), font=small)
    y = 48
    for line in textwrap.wrap(r["beat"], 46)[:7]:
        d.text((8, y), line, fill=(235, 235, 235), font=small)
        y += 17
    d.text((8, PANEL[1] - 18), f"top 1: {t['ref_id']} ({t['people']} people)", fill=(150, 150, 150), font=small)
    return im


def thumbs(refs: list[dict], index_by_id) -> Image.Image:
    out = Image.new("RGB", PANEL)
    for k, ref in enumerate(refs[1:5]):
        out.paste(fit(F.load_picture(index_by_id[ref["ref_id"]]), (160, 90)), (160 * (k % 2), 90 * (k // 2)))
    return out


def sheet(results: list[dict], out_path: Path):
    index, _ = load_index()
    by_id = {r.ref_id: r for r in index.itertuples()}
    p = paths()
    poses = load_poses({r["refs"][0]["ref_id"] for r in results}, p["poses"])
    font, small = ImageFont.load_default(size=16), ImageFont.load_default(size=13)
    rows = []
    for r in results:
        row = by_id[r["refs"][0]["ref_id"]]
        pic = F.load_picture(row)
        panels = [text_panel(r, font, small), fit(pic), fit(pose_image(poses.get(row.ref_id, []), *pic.size)),
                  fit(Image.open(p["depth"] / f"{row.ref_id}.png").convert("RGB")), thumbs(r["refs"], by_id)]
        strip = Image.new("RGB", (TEXT_W + 4 * PANEL[0] + 4 * 4, PANEL[1]), (40, 40, 40))
        x = 0
        for im in panels:
            strip.paste(im, (x, 0))
            x += im.width + 4
        rows.append(strip)
    page = Image.new("RGB", (rows[0].width, len(rows) * (PANEL[1] + 4)), (40, 40, 40))
    for k, strip in enumerate(rows):
        page.paste(strip, (0, k * (PANEL[1] + 4)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    page.save(out_path, quality=85)
    return out_path


def pick(results: list[dict], per_scale: int | None) -> list[dict]:
    """All shots, or the first few of each size in story order."""
    if not per_scale:
        return results
    return [r for c in CLASSES for r in [x for x in results if x["scale"] == c][:per_scale]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slug", required=True)
    ap.add_argument("--per-scale", type=int, default=None)
    a = ap.parse_args(argv)
    results = json.loads((ROOT / "data" / "outputs" / f"reference_{a.slug}_queries.json").read_text())["shots"]
    out = sheet(pick(results, a.per_scale), ROOT / "data" / "outputs" / "figures" / f"reference_{a.slug}.jpg")
    print(out)


if __name__ == "__main__":
    main()
