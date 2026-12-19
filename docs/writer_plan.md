# Writer plan (Stage 2): a shooting-script writer trained on acclaimed screenplays

Drafted 2026-12-09 after Shreya's go on: (1) fine-tune the writer, (2) run the current A100 notebook
first, then the writer as the next A100 session with multi-genre eval stories, (3) IMDb ratings to
define "acclaimed". Each step below still waits for her go before code is written or run.

## Goal

Turn a signed-off bible into a **shooting script** the video stack can execute one shot at a time: a
real screenplay, plus a shot list with continuity state for every scene. The video model only ever sees
one shot (a keyframe plus a short instruction), so the precision of this script caps the film's quality.

## The output contract

1. **Fountain** screenplay text (fountain.io, the standard plain-text screenplay format): scene headings
   (`INT. HARBOR OFFICE - NIGHT`), action, CHARACTER cues, dialogue, parentheticals, transitions. Our
   MovieSum parser already splits scripts into exactly these elements, so training targets convert
   directly.
2. A **shot block** after each scene, in the shot vocabulary the image and video stages already use:
   scale (ECS / CS / MS / FS / LS), angle, lens, lighting, composition, camera move (the 11 moves),
   characters in frame, the beat, plus **continuity state**: each character's wardrobe and condition,
   props in frame, time of day, screen direction (who faces left or right, for the 180-degree rule).
3. A deterministic **parser and validator** (pydantic). Output that does not parse fails fast and is
   counted, never silently fixed.

**Design decision, from the data:** the screenplay and the shot block come from two different steps.
Acclaimed screenplays almost never list their shots (camera directions appear in ~3.3% of action lines:
42,433 of 1,283,968 in the data look, `data/outputs/breakdown_data_report.json`). So the writer learns
screenplay craft from real scripts, and a separate **shot planner** turns each scene into shots with
film-grammar rules and our breakdown model's shot head. Training targets stay real text; no
machine-written shot lists are passed off as ground truth.

## Data

- **MovieSum** (Saxena and Keller, ACL Findings 2024): 2,200 screenplays, official split 1800 / 200 /
  200, CC BY-NC 4.0, each with an IMDb id and a Wikipedia plot summary. Already on the Mac.
- **"Acclaimed"**, checkable and joined by IMDb id (`data/outputs/writer_acclaimed_counts.json`,
  `data/processed/writer_acclaimed_films.csv`):
  - an Oscar nomination or win for original screenplay, adapted screenplay or cinematography (Wikidata,
    `data/raw/wikidata/oscar_nominees.csv`; spot-checked on Chinatown, Pulp Fiction, The Silence of the
    Lambs, Blade Runner 2049, The Shawshank Redemption), **or**
  - IMDb rating >= 7.5 with >= 100,000 votes (`data/raw/imdb/title.ratings.tsv.gz`, non-commercial use).
  - Acclaimed before cleaning: train 500, val 42, test 77 films. Caveat: the IMDb half admits popular
    films (The Butterfly Effect, 7.6); the thresholds are a knob, and the Oscar-only subset is
    reported separately.
- **Built (2026-12-09, `data/outputs/writer_dataset_stats.json`):** English only. After dropping
  scripts with cut or non-English text and scripts whose XML lost its scene tags: **train 1,669 films
  (446 acclaimed, 254 Oscar craft), 225,736 scenes (64,319 acclaimed); val 191 films (40 acclaimed);
  test 190 films (73 acclaimed, 11,196 scenes).** Rules and counts: `docs/decisions.md`, 2026-12-09.
- **Conversion:** MovieSum XML to Fountain in `scripts/writer/fountain.py`. Unlike the breakdown input,
  scene headings, camera directions and transitions are kept: they are the target, not a leak. Every
  scene is written to Fountain and parsed back (100% on val and test).
- **Two-level generation**, as in Dramatron (Mirowski et al., CHI 2023): the bible first becomes an
  outline of **scene cards**, then each card is expanded into a full scene. For training, each real
  scene gets an automatic card built from the scene itself, with no language model involved: heading,
  characters present, first action sentence, scene length. One training example is:
  `story summary + scene card + previous scene (truncated)  ->  the scene in Fountain`.
- **Splits:** the official split, by film. Test films never appear in training or in retrieval.

## Models: three tiers on the same base model, same test set, same n

Base model picked by a short **zero-shot bake-off on val** (format validity plus judge preference),
among open models that fine-tune on one A100 80GB. Licenses verified 2026-12-09: Qwen3.5-9B and
Gemma 4 12B are Apache 2.0. A larger Qwen3.6 model is checked on its card before entering.

| Tier | What | Course concept |
|---|---|---|
| Naive | Base instruct model, zero-shot, told the format and given the scene card | "The model before fine-tuning" |
| Middle | Same model plus the 3 most similar acclaimed train scenes as in-context examples (retrieval over scene cards) | Retrieval, few-shot |
| Deep learning | **QLoRA SFT** (Dettmers et al. 2023) on the acclaimed train scenes; rank and LR swept on a subset; selected on val | Transfer learning, parameter-efficient fine-tuning |

**Focused experiment:** does fine-tuning on the 500 acclaimed films beat fine-tuning on all 1,800 at
the same number of training steps? Quality against quantity of data, the writer's version of the UAV
augmentation trade-off.

## Evaluation (test acclaimed films' scene cards, 73 films)

- **Format validity:** share of scenes that parse (heading, cues, dialogue blocks) and shot blocks that
  validate.
- **Card fidelity:** required characters present; location and day/night match the heading.
- **Real-or-generated test:** a judge from a *different model family* than the writer sees a generated
  scene and the real held-out scene for the same card, order swapped, and picks the real one. A writer
  that fools it half the time writes like the acclaimed film. Reported with both orders.
- **Self-consistency:** our trained breakdown model reads the generated script; its scene boundaries and
  INT/EXT should agree with the writer's own headings.
- **Downstream (later):** do its shot lists give better stills and clips (shotcheck scale match, camera
  move match, character consistency)?
- **Error analysis:** 5 specific failures per tier with cause and mitigation; Shreya reads 5 scenes per
  tier blind.

## Multi-genre eval stories

The single mystery fixture is replaced by stories across genres, built from test-split films' real
summaries and genres (Wikidata P136) rather than invented ones: e.g. 6 genres x 2 films, outlined into
scene cards. `data/examples/eval_shots.json` stays as the frozen visual fixture until the shot planner
produces new ones.

## Compute, storage, licensing

- Runs on the A100 through the same resumable drivers: a new `writer` stage in `scripts/colab_run.py`
  with gate (loss falls on 200 examples), LR sweep, full SFT, evaluation. LoRA adapters (~100 to 300
  MB, inferred) go to the private repo `ShreyaMendi/almighty-steven-runs`.
- Time (inferred): QLoRA on a 9 to 12B model over ~25K examples of ~1.5K tokens, ~2 to 4 h on an
  A100 80GB.
- MovieSum is CC BY-NC, so the fine-tuned writer is non-commercial: fine for the portfolio demo, and the
  repo stays private.
- Deployment: Railway can host the app, but as far as known it has no GPUs; the writer needs a GPU host
  (or pre-generated demo outputs). To verify before deployment.

## Order of work (each waits for a go)

1. Run the current A100 notebook (shotcheck + breakdown).
2. Writer data build on the Mac: XML to Fountain, scene cards, acclaimed filter, data look report. Done 2026-12-09.
3. Base-model zero-shot bake-off on val (A100).
4. Tiers, evaluation harness, SFT with the focused experiment (A100).
5. Shot planner with continuity fields, after the video-model research decides the continuity stack.
