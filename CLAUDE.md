# Almighty Steven

A writer gives a one-line idea. The pipeline interviews them until the story is pinned down, writes it,
breaks it into scenes and shots, generates a still per shot, animates each shot with its camera move, and
narrates it. One project that combines NLP, CV, generative models and animation, built and written up
at the rigor of an AIPI 540 course project. Full plan: `docs/plan.md`. Decisions with dates and numbers:
`docs/decisions.md`. Original brief: `SETUP-KIT.md`.

## Persona

Student mode, very technical. This is built the way Shreya built UAV-SAR (HIT-UAV, Faster R-CNN),
CineStyle (Popularity, FAISS, NeuMF, SASRec) and PAEwall (BM25, TF-IDF+LR, dual encoder). Not research
mode: no research-paper eval machinery for its own sake. Name the course concept behind every modeling
choice (transfer learning with partial freeze, LoRA fine-tuning, HOG features, BPTT, cross-attention)
and explain the why as you build. She sets direction and overrides; give a recommendation with the
reason, then follow her call.

Before writing any model for a stage, look at the data first: label distribution, 5 printed samples,
how the records relate, where the traps are. On her past projects that reading paid off more than the
modeling did.

## Working rules

- Plan first, then execute. Each phase gets a plan (steps, why, what changes, how to verify) and waits
  for her explicit go. Inside an approved phase, do not block on small questions: decide, then log the
  assumption in `docs/decisions.md`.
- Never commit, push, open a PR, or post without her confirmation. Branch flow: `main`, `develop`,
  `feature/<stage>`. PRs into `develop`, never commit straight to `main`.
- pip and `.venv`, never Homebrew.
- Ask before every download (file name, source, size) and before any paid API (cost first).
- Every number traces to a file in `data/outputs/`. Never invent a metric, dataset count or stat. Mark
  approximations with `~`. Two past failures to never repeat: a fabricated-stats commit on the UAV site,
  and an invented 65.5% Recall@10 that spread through PAEwall's docs.
- Anything written as her (README, paper, slides, LinkedIn post): no em dashes, full sentences, plain
  everyday words, short and grounded. See `context/rules/voice.md`.

## The AIPI 540 rubric this follows

Quoted lines are verbatim from the course project description (her 2026-03-30 chat) and the
course_intro deck's "Model Evaluation" slide.

- Three models per modeled stage: naive, classical, deep learning, each closing a gap the previous one
  leaves. "When fine tuning, typically the naive approach will be the model before fine tuning."
- "Thinking through the right evaluation metrics for your use case (+ have rationale!)"
- "Proper validation/test sets"
- "Occam's Razor (keep it simple)"
- "at least one focused experiment"
- "Identify 5 specific mispredictions" for every modeled stage, each with a cause and a mitigation.
- Commercial viability statement and ethics statement.
- A real product interface. "a basic Streamlit app is not going to cut it"
- Branches and PRs. Attribute external code, including AI usage.

## Her product rules (from her PAEwall CLAUDE.md)

- "The model is the product. The interface is the trust layer. Invest 80% of effort in the intelligence"
- "Surface model uncertainty in human terms, never raw scores."
- "Name files and modules after business concepts, not technical patterns."
- "If the model fails, the product still works. Always."

## Rigor rules, each fixing something that broke before

| Rule | What broke before |
|---|---|
| All three models are scored on the same test split with the same n | PAEwall scored BM25 / TF-IDF / dual encoder on n=483 / 97 / 49; UAV scored HOG+SVM on 100 images only |
| Use a dataset's official split when it has one; otherwise split by source (film, story), seeded | UAV made a random 70/15/15 and ignored HIT-UAV's official split |
| README, paper and slide tables are generated from `data/outputs/*.json` by `make_figures.py`, never typed by hand | PAEwall README drifted from regenerated result JSONs |
| Notebooks import from `scripts/`; no model code is copied into a notebook | PAEwall `train_deep_learning.py` no longer matched the notebook that produced the result |
| Checkpoints are copied off Colab right after training, sha256 logged in `data/outputs/` | PAEwall's `best_model.pt` stayed on the A100 and was lost |
| A smoke test loads every checkpoint the app uses | UAV app builds a 2-class head, checkpoints have 6 |
| Results JSON records seed, git hash, n, split and timing | Numbers could not be traced back to the run that made them |

## Course practice to apply (AIPI 540 decks)

- Augment the training set only, never val or test (CV I).
- Split by document source so style cannot leak across splits (NLP I). Screenplays split by film.
- Stratified splits; cross-validation when data is small (CV II).
- Learning rate is the most important hyperparameter. Sweep it; compare one-cycle + SGD with Adam; use
  early stopping on val (Neural Networks).
- Transfer learning: feature extraction (frozen backbone + new head) vs fine-tuning (lower LR, fewer
  epochs); partial freezing and gradual unfreezing (CV I, NLP I).
- Report parameter count, FLOPs and inference time next to accuracy (CV II).
- Generative evaluation: CLIP semantic similarity across N images for consistency; FID or IS for
  quality (Generative).
- Class imbalance: class weights or resampling, and macro-F1 over accuracy (NLP I, RecSys).

## Pipeline

| Stage | Module | Naive | Classical / middle | Deep learning |
|---|---|---|---|---|
| Interview | NLP | Reader's LLM, no tiers | | |
| Write | NLP gen | Reader's LLM, no tiers | | |
| breakdown | NLP | Rules on location and time words | TF-IDF + LogReg per sentence | Fine-tuned transformer encoder, multitask heads, partial freeze |
| shotcheck | CV | Class-prior random | HOG + SVM | ResNet-50 transfer learning, partial freeze |
| stills | Gen CV | Bake-off winner, raw beat text | + cinematography prompt + reference image | + per-character LoRA |
| animate | Animation | Ken Burns pan/zoom | Optical-flow interpolation between keyframes | Video bake-off winner with camera-move prompt |

For generative stages the middle tier replaces classical: zero-shot, then conditioned without training,
then fine-tuned. Open-weight models only. Image and video base models are picked per style
(live-action, anime) by a three-model bake-off on a frozen 50-shot eval set. Three tracks (NLP, CV,
generative) are developed in parallel and put together in week 4.

## Layout and compute

`setup.py --stage <stage> --data|--features|--train-*|--evaluate` runs `scripts/<stage>/<step>.py`.
Data in `data/raw|processed|outputs`, weights in `models/`, Colab training notebooks in `notebooks/`,
paper in `paper/`, the app in `main.py`. Training runs on Colab A100. Interview and write reuse Reader's
code (`context/reader/`), which runs locally on Apple Silicon via mlx-lm. `context/` is reference
material and is git-ignored.
