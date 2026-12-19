"""
Almighty Steven: Setup Script
Installs requirements, creates folders, and runs each modeled stage's pipeline.

Modeled stages (each compares a naive, a classical/middle, and a deep learning model):
    breakdown   NLP: story -> scenes and shots
    shotcheck   CV: shot-scale classifier that grades generated frames
    stills      Generative: one image per shot, consistent characters
    animate     Animation: still -> short clip with the shot's camera move
    writer      NLP generation: scene card -> scene in Fountain, fine-tuned on acclaimed screenplays

Usage:
    python setup.py --install                              # pip install -r requirements.txt
    python setup.py --dirs                                 # create the folder layout
    python setup.py --stage breakdown --all                # full pipeline for one stage
    python setup.py --stage breakdown --data               # make_dataset.py only
    python setup.py --stage breakdown --features           # build_features.py only
    python setup.py --stage breakdown --train              # all three models
    python setup.py --stage breakdown --train-naive        # naive model only
    python setup.py --stage breakdown --train-classical    # classical model only
    python setup.py --stage breakdown --train-dl           # deep learning model only
    python setup.py --stage breakdown --evaluate           # score all three on the same test split
"""

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

STAGES = ["breakdown", "shotcheck", "stills", "animate", "writer"]

DIRECTORIES = [
    "data/raw",
    "data/processed",
    "data/outputs",
    "data/examples",
    "models",
    "notebooks",
    "paper",
    "slides",
    "stories",
    *[f"scripts/{s}" for s in STAGES],
]


def install_requirements():
    """Install required packages into the active environment."""
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


def create_directories():
    """Create the project folder layout."""
    for d in DIRECTORIES:
        Path(d).mkdir(parents=True, exist_ok=True)
    print("Folders ready.")


def run_step(stage: str, step: str):
    """Run scripts/<stage>/<step>.py main(). Says so plainly if the step is not built yet."""
    module = f"scripts.{stage}.{step}"
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as e:
        if e.name == module:
            print(f"[{stage}] {step}.py is not built yet.")
            return
        raise
    print("=" * 60)
    print(f"[{stage}] {step}")
    print("=" * 60)
    mod.main()


def main():
    parser = argparse.ArgumentParser(description="Almighty Steven setup and training pipeline")
    parser.add_argument("--install", action="store_true", help="Install requirements")
    parser.add_argument("--dirs", action="store_true", help="Create folder layout")
    parser.add_argument("--stage", choices=STAGES, help="Which modeled stage to run")
    parser.add_argument("--all", action="store_true", help="Data, features, train all, evaluate")
    parser.add_argument("--data", action="store_true", help="Download and prepare data")
    parser.add_argument("--features", action="store_true", help="Build features")
    parser.add_argument("--train", action="store_true", help="Train all three models")
    parser.add_argument("--train-naive", action="store_true", help="Train naive model")
    parser.add_argument("--train-classical", action="store_true", help="Train classical model")
    parser.add_argument("--train-dl", action="store_true", help="Train deep learning model")
    parser.add_argument("--evaluate", action="store_true", help="Score all three models")
    args = parser.parse_args()

    if args.install:
        install_requirements()
    if args.dirs:
        create_directories()

    steps = []
    if args.all or args.data:
        steps.append("make_dataset")
    if args.all or args.features:
        steps.append("build_features")
    if args.all or args.train or args.train_naive:
        steps.append("train_naive")
    if args.all or args.train or args.train_classical:
        steps.append("train_classical")
    if args.all or args.train or args.train_dl:
        steps.append("train_deep_learning")
    if args.all or args.evaluate:
        steps.append("evaluate")

    if steps and not args.stage:
        parser.error("pick a --stage for data, features, train or evaluate")
    for step in steps:
        run_step(args.stage, step)

    if not (args.install or args.dirs or steps):
        parser.print_help()


if __name__ == "__main__":
    main()
