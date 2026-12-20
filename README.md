# Almighty Steven

From a one-line story idea to an animated, narrated storyboard: interview, write, break into scenes and
shots, generate, animate.

Work in progress. Sections fill in as results land; every table is generated from `data/outputs/`.

## Problem & Motivation

## System Architecture

## Data Sources

## Data Processing Pipeline

## Three Modeling Approaches per Stage

## Evaluation Strategy & Metrics

## Hyperparameter Tuning

## Results

## Error Analysis

## Focused Experiment

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python setup.py --install --dirs
```

## Running the App

```bash
.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8611
```

Then open http://127.0.0.1:8611. With `ANTHROPIC_API_KEY` set, Claude runs the interview, the script
and the shot plan. Without it, saved stories still open, and you can paste your own script and get a
shot plan by rules. `STEVEN_REHEARSAL=1` swaps Claude for a canned stand-in that costs nothing, for
trying the screens. Stills and clips are made on Colab and played from `stories/<slug>/` and
`data/outputs/media/`.

## Deployment

## Repository Structure

## Commercial Viability

## Ethics Statement

## Future Work

## Citation
