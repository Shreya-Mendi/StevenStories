"""
The shoot on Kaggle's free GPUs: two T4s, 30 GPU hours a week, counted per hour of session.

One notebook cell fetches the code zip from the private Hugging Face repo and calls this file, so nothing
is typed into Kaggle that is not in git. Started with Save Version, it runs in the background with the
browser closed, and the session (and the hours it uses) ends when the cell does.

  python scripts/shoot/kaggle_shoot.py --check                      installs, then the CPU tests; no GPU needed
  python scripts/shoot/kaggle_shoot.py --stop-after speed_test      stills and one clip, then stop
  python scripts/shoot/kaggle_shoot.py --spent-before 2.1           the rest, counting earlier hours
  python scripts/shoot/kaggle_shoot.py --chosen --spent-before 2    music, 12 clips and effects from stories/<slug>/chosen
  python scripts/shoot/kaggle_shoot.py --retakes                    the second round of stills only (story_stills.RETAKES)
  python scripts/shoot/kaggle_shoot.py --ami                        the shots with her, from stories/<slug>/characters/AMI.png, and shot 12
  python scripts/shoot/kaggle_shoot.py --again S01_05 S01_08        these shots once more, six pictures each
  python scripts/shoot/kaggle_shoot.py --pickups                    pictures for the pickup shots (stories/round-one-pickups)
  python scripts/shoot/kaggle_shoot.py --pickups --chosen           their clips, from its chosen pictures (no music or effects)
  python scripts/shoot/kaggle_shoot.py --fixes                      Ami alone, and the shots without her that have their own prompt line

The cap is 10 GPU hours for the whole shoot (Shreya, 2026-12-24); another project of hers uses the same 30.
HF_TOKEN comes from a Kaggle secret through the environment and is never printed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

HF_REPO = "ShreyaMendi/almighty-steven-runs"
PICKUPS = "round-one-pickups"      # a small story of its own: shots added or shot again after the first cut
CAP_HOURS = 10.0
PAIR_GB = 14.0                    # a T4 reports ~15.8 GB
STARTUP_MIN = 3.0                 # session start and code download, before this file runs (inferred)
TESTS = ["tests/test_two_small_gpus.py", "tests/test_shoot.py"]
RETAKE_TESTS = ["tests/test_stills_story.py", "tests/test_stills.py"]
STILLS_MIN = 9.0                  # model download, tests and grading, before and after the pictures (inferred)
STILL_MIN = 0.75                  # one picture on a T4 (44 s measured)
WITH_AMI = ("S01_12",)            # drawn in her round too, without her: a smartphone, to match shot 11
ADAPTER_MIN = 2.0                 # the 3.4 GB reference adapter (inferred)
AGAIN_SEEDS = 6                   # pictures per shot in --again
RETAKE_MIN = 45.0                 # 48 pictures took 37.6 min in the first round, model download and grading included


def packages() -> list[str]:
    from scripts.stills.renderers import colab_packages
    return colab_packages() + ["imageio-ffmpeg", "scikit-image", "psutil", "uv"]


def install() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages()], check=True)


def run_tests(files=TESTS) -> None:
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", *files], cwd=ROOT, check=True)


def main(argv=None) -> dict | None:
    ap = argparse.ArgumentParser(description="Shoot round-one on Kaggle's two T4s")
    ap.add_argument("--check", action="store_true", help="install and run the tests, then stop (works without a GPU)")
    ap.add_argument("--stop-after", choices=["speed_test"], default=None)
    ap.add_argument("--retakes", action="store_true", help="draw the second round of stills and stop")
    ap.add_argument("--fixes", action="store_true", help="draw Ami alone and the fixed shots without her, then stop")
    ap.add_argument("--ami", action="store_true", help="draw the shots with Ami from her picked picture, then stop")
    ap.add_argument("--again", nargs="+", metavar="SHOT", help="draw these shots once more from their own lines, then stop")
    ap.add_argument("--pickups", action="store_true", help="work on the pickup shots instead of the film")
    ap.add_argument("--chosen", action="store_true", help="shoot from the pictures in stories/<slug>/chosen, as a new take")
    ap.add_argument("--spent-before", type=float, default=0.0, help="GPU hours earlier sessions of this shoot used")
    ap.add_argument("--cap-hours", type=float, default=CAP_HOURS)
    args = ap.parse_args(argv)
    t0 = time.time()
    if not args.check and not os.environ.get("HF_TOKEN"):
        raise SystemExit("no HF_TOKEN: add it in the notebook under Add-ons -> Secrets and tick it for this notebook")

    install()
    stills_only = args.retakes or args.fixes or args.ami or args.again or (args.pickups and not args.chosen)
    run_tests(RETAKE_TESTS if stills_only else TESTS)
    if args.check:
        return None

    from scripts import colab_session as cs
    from scripts.colab_run import HubStore
    from scripts.shoot.colab_shoot import chosen_lines, chosen_stills, shoot
    print("GPU:", cs.require_gpu(min_gb=PAIR_GB) if stills_only else cs.require_gpu(min_gb=22, pair_gb=PAIR_GB),
          flush=True)
    store = HubStore(HF_REPO, token=os.environ["HF_TOKEN"])       # checks owner and write access first
    print("results ->", store.describe(), flush=True)
    if stills_only:
        from scripts.shoot.colab_shoot import Budget
        from scripts.stills.story_stills import DESIGN_SEEDS, FIXES, RETAKES, SLUG, run_story_stills
        from scripts.stills.story_stills import character_picture, shot_sheet, with_character, without
        from scripts.stills import structure
        from scripts.stills.shot_list import load_story
        part = without if args.fixes else with_character
        slug = PICKUPS if args.pickups else SLUG
        sheet = None if args.retakes else part(shot_sheet(), load_story(structure.story_path(SLUG)), "AMI")
        if args.pickups:
            sheet = shot_sheet(slug)
        if args.ami:
            sheet |= {k: shot_sheet()[k] for k in WITH_AMI}
        if args.again:
            sheet = {k: shot_sheet()[k] for k in args.again}
        her_shots = (args.ami or args.again) and any("doll_box" in line for line in sheet.values())
        reference = character_picture("AMI") if her_shots else None
        designs = shot_sheet(slug, "designs") if args.fixes or args.pickups else None
        name, takes = ("retakes", RETAKES) if args.retakes else ("fixes" if args.fixes else "ami", FIXES)
        if args.again:
            name, takes = "again", tuple((None, k) for k in range(AGAIN_SEEDS))
        if args.pickups:
            name, takes = "film", tuple((None, k) for k in range(AGAIN_SEEDS))
        pictures = len(sheet or {}) * len(takes) + len(designs or {}) * DESIGN_SEEDS
        minutes = RETAKE_MIN if args.retakes else STILLS_MIN + STILL_MIN * pictures + ADAPTER_MIN * bool(reference)
        Budget(args.cap_hours, 1.0, spent_before=args.spent_before, unit="GPU hours",
               already_min=STARTUP_MIN + (time.time() - t0) / 60).check(name, minutes)
        return run_story_stills(store, slug=slug, name=name, takes=takes, sheet=sheet, designs=designs, reference=reference,
                                 run_tests_first=False)
    return shoot(store, units_per_hour=1.0, cap_units=args.cap_hours, unit="GPU hours",
                 already_min=STARTUP_MIN + (time.time() - t0) / 60, spent_before=args.spent_before,
                 stop_after=args.stop_after, download=False,
                 **({"slug": PICKUPS, "render_stills": chosen_stills, "drawn": chosen_lines(PICKUPS), "music": None,
                     "effects": None}
                    if args.pickups else {"render_stills": chosen_stills, "take": "final", "drawn": chosen_lines("round-one")}
                    if args.chosen else {}))


if __name__ == "__main__":
    main()
