# Plan v2 (drafted 2026-12-17, adopted 2026-12-19)

Adopted on Shreya's go (2026-12-19, "continue the full product dev"). The October plan is kept as
`docs/plan_v1.md`. Persona: student, very technical (see `CLAUDE.md`). Numbers marked `~` or
"inferred" are estimates; every other number traces to a file or a run named next to it.

## What changed since the October plan

| Change | Decided | Why |
|---|---|---|
| Writer SFT skipped; Claude writes the script and the shot plan | Shreya, 2026-12-17 | Saves ~13 h of A100 and ~161 GB of downloads; the film matters more than a trained writer |
| Code-drawn plates dropped; layouts come from real film frames (CV retrieval) | Shreya, 2026-12-17 | Use the labeled frame corpus and the trained classifier instead of drawing layouts by hand |
| Two modes: live-action and anime | Shreya, 2026-12-17 | Both modes get a labeled test set for the grader (anime: our own set from Sakugabooru, below) |
| FLUX.2 [klein] out of the image bake-off | Read-only check, 2026-12-17 | No pose or depth ControlNet found for it on Hugging Face |
| Claude does not rerank retrieved frames | Shreya, 2026-12-17 | Kept the pipeline simple; retrieval is our own CV |
| Dialogue as per-character voice-over, no lip-sync (option B) | Shreya, 2026-12-10 | The writer outputs Fountain with dialogue; lip-sync fights the planned camera move |
| Deliverable: one scene per mode, then one ~3-minute story | Shreya, 2026-12-17 | Modeled on her SCAI film and on "Fable" (claudia.gallery: 4:03, 49 shots) |
| World-model / RL idea moved to its own session | Shreya, 2026-12-17 | Separate project |

Open reading to confirm: the storybook/doodle look is a prompt style inside the anime mode, graded
with the anime-domain grader.

## Question

Can a one-line idea become a short film (one scene, then ~3 minutes), in live-action or anime, where
every shot keeps its planned shot size and camera move and the characters stay recognizable from shot
to shot?

Focused experiment: does conditioning an open image model on the pose and depth of a real
cinematographer's frame make it hit the planned shot size more often than the text prompt alone?

## Two arms

- **Findings:** the modeled stages, each with three tiers on one test split with one n, a metric
  rationale, and 5 mispredictions: breakdown, shotcheck (now two domains), stills, animate.
- **Build:** the film itself, put together from every stage, shown in the app.

## Pipeline

| # | Stage | Job | Modeled? | Models | Status |
|---|---|---|---|---|---|
| 1 | interview | One-line idea to premise, characters (each with a `voice`), 5 beats | No | Claude Opus 5.5, Reader's premise prompt adapted | New |
| 2 | write | Premise to Fountain scenes | No (measured) | Claude Opus 5.5 with the 3 nearest acclaimed MovieSum scenes as examples (`scripts/writer/retrieval.py`) | New, reuses writer modules |
| 3 | breakdown | Script to scenes and units | Yes | Rules; TF-IDF + LogReg; ModernBERT | Naive and classical done; DL reruns in the A100 run |
| 4 | shot plan | Each beat to shots: size (5 classes), move (7 classes), who is in frame, the line, a visual description, duration | No | Claude Opus 5.5, structured JSON output | New |
| 5 | shotcheck | Shot size of a frame, live-action and anime | Yes | Class prior; HOG + SVM; ResNet-50 (3 transfer modes); VLM reference rows | Both domains done (anime 2026-12-19, `shotcheck_anime_test_summary.json`) |
| 6 | reference retrieval | Find a real frame with the planned size, people count and content | Component | Shot-size labels, CLIP, DWPose, Depth-Anything-V2 | New |
| 7 | stills | Shot to keyframe, conditioned on the reference frame's structure | Yes | Bake-off per mode, then 3 tiers on the winner | Code built for the old plan; changes below |
| 8 | animate | Keyframe to clip with the planned camera move | Yes | Ken Burns; flow interpolation; video bake-off winner | Code built; video model list out of date |
| 9 | voice, music, edit | Per-character voice-over, upbeat music, cut, film-reel open and close | No | edge-tts voices (Reader's `tts.py`), SCAI film's numpy synth and reel code, ffmpeg | New, reuses SCAI film code |
| 10 | app | Idea in, film out, with every shot's framing check visible | No | FastAPI app | New |

### What the writer work still does

Kept: `fountain.py` (parses and validates Claude's scenes, feeds breakdown), `score.py` (format
validity, card fidelity, 8-gram copy rate against MovieSum, so Claude cannot copy the examples it is
shown), `retrieval.py` (in-context examples), and the data pipeline that builds the acclaimed scene
corpus (`acclaimed.py`, `genres.py`, `quality.py`, `make_dataset.py`, `manifest.py`, `chat_data.py`).
Shelved as future work: `train_lora.py`, `stage.py`, `bakeoff.py`, `judge.py`, `generate.py`,
`pack.py`. The writer data stays in the private HF repo.

## Data

| Data | Size | Used for | Terms |
|---|---|---|---|
| MovieSum | 2,200 screenplays | Breakdown; writer examples and copy check | CC BY-NC 4.0 |
| trailerShotScale | 782 films, 14,608 frames, 3,327 shots, 5 size classes (`shotcheck_dataset_stats.json`) | Shotcheck train/val/test; retrieval index (train + val shots only, 2,813) | No license stated (likely a MovieShots re-upload); structure only, never pixels, in generation |
| ShotBench | 477 expert-labeled frames | Second live-action test set | Research benchmark |
| Our anime set (Sakugabooru2025) | 3,293 clips from 726 franchises chosen (posts 2014-2024), one frame each, 5 classes; split by franchise 70/15/15 | Anime train and test for shotcheck | Compilation MIT, anime owned by studios: private, research only, never uploaded anywhere public. Test labels by Shreya (blind), train/val by Claude if kappa >= 0.7 on test (decisions.md, 2026-12-17) |
| Hand-labeled generated stills | ~100 per mode | Grader check on generated images (covers the doodle look too) | Ours |
| `data/examples/eval_shots.json` | 50 frozen shots, 20 in `video_subset` | Stills and video bake-offs | Ours |

Anime grading runs at the 3-class level (close / medium / wide), which our `label3` already defines
(close = ECS + CS, medium = MS, wide = FS + LS). Live-action keeps 5 classes.

## Stage details

### Shotcheck, anime extension

1. Build the set (done 2026-12-17 except labels): catalog, streamed frame extraction, dedup, split by
   franchise. Shreya labels the test split on the local page; Claude labels all splits after a
   50-frame pilot she approves (cost first). Agreement (kappa) decides if Claude's train labels are used.
   Data look on the labels: class distribution, 5 printed samples, the sakuga bias toward action.
2. Domain-shift number: the trained live-action ResNet, zero-shot on the anime test split, at 5 and 3
   classes.
3. Fine-tune with partial freezing and an LR sweep, early stopping on val: (a) anime only, (b) live-action
   and anime mixed. Optional if (b) drops on doodles: stylized copies of labeled trailer frames,
   made by our own stills pipeline from each frame's pose and depth (the label carries over),
   added to the training set only.
4. Report both domains with the same n per row. 5 mispredictions on anime. Claude's labels on the
   test split also give a Claude reference row, scored against Shreya's labels.

### Reference retrieval

- Index: one middle frame per train and val trailer shot (2,813). Per frame: size label, CLIP image
  embedding, person boxes and count, DWPose skeleton, Depth-Anything-V2 depth map.
- Query: filter by planned size, then by planned people count, then rank by CLIP similarity to the
  shot's description. Top-1 drives the still; top-5 kept for error analysis.
- Test frames stay out of the index so shotcheck's test numbers stay clean.
- Check: a contact sheet of 10 planned shots next to their retrieved frames, for Shreya.

### Stills

- Bake-off per mode on the 50 eval shots, at the middle-tier setting (structure + reference):
  - live-action: Qwen-Image-2.1 + Fun ControlNet Union, Z-Image-Turbo + Fun ControlNet Union 2.1, SDXL
    base + xinsir ControlNet Union (third candidate, size to be measured);
  - anime: Qwen-Image-2.1 + CN, Z-Image-Turbo + CN, Animagine XL 4.0 + xinsir CN.
- Metrics and why: shot-size match by shotcheck (the planned framing is the product); pose agreement
  between the reference frame and the still (did the control hold); CLIP prompt match (did it draw the
  beat); character identity across shots (CLIP image similarity of character crops); seconds per image.
- Pick rule: highest shot-size match among models above a prompt-match floor; speed breaks ties.
- Tiers on each winner: naive = text only; middle = + reference structure + character reference
  image; DL = + per-character LoRA trained on our generated character sheets.
- Focused experiment: text only vs structure; ablation pose vs depth vs both; control strength 0.5 /
  0.75 / 1.0.
- 5 mispredictions per mode.

### Animate

- Update `scripts/animate/models.py` to the 2026-12-10 lineup: LTX-2.5 22B, Wan2.1-VACE-14B,
  HunyuanVideo-1.5 I2V 480p.
- Time one clip per model first, then size the bake-off (planned: 20 shots x 2 modes).
- Tiers on the winner: Ken Burns; flow interpolation; video model with the camera-move prompt.
- Metrics: camera grader match (the planned move), frame-to-frame consistency, character identity,
  seconds per clip. Clip length follows the voice line (at least ~3 s).

### Voice, music, edit

- Each character's lines in its own edge-tts voice, mapped from the `voice` field. edge-tts is a free
  Microsoft service, so the lines leave the machine.
- Upbeat music from the SCAI film's synth (`~/LAW/scai-2027/art/gen_audio5.py`), no download.
- Cut with ffmpeg; film-reel opening and ending from the SCAI film's HTML, rendered with Playwright.

### App

Idea in, interview chat, script, shot list (each shot with its reference frame, its still, and a
framing check in plain words such as "matches the planned close-up" or "looks wider than planned"),
then the film. If a model fails, the product still works: Ken Burns if a clip fails, a text-only
still if control fails, paste-your-own-script if Claude is unreachable. Heavy generation runs on
Colab, so the demo plays cached results for its stories.

## Phases

Each phase ends with Shreya's check. Nothing is committed, pushed, downloaded or billed without her
go on that item.

| Phase | Work | Verify | Needs (inferred unless stated) |
|---|---|---|---|
| P0 | This plan replaces `plan.md`; decisions logged | She reads it | Nothing |
| P1 | Findings A100 run (prepared notebook): ShotVL regrade, ResNet experiment, breakdown ModernBERT | `evaluate_r2` results and breakdown `full.done` in the store | ~2 to 2.5 h A100 |
| P2 | Anime shotcheck: our own set (built), her test labels (~40 min, inferred), Claude labels, zero-shot, fine-tune | Results JSON for both domains, same n; kappa JSON | Claude credentials on the Mac (she sets them); ~$ from the pilot; ~1 h A100 |
| P3 | Interview, write, shot plan with Claude; CPU tests with a fake client first | Scene parses as Fountain, card fidelity and copy rate printed, shot plan validates | ~$0.20 per scene (Opus 5.5 at $4 / $20 per M tokens) |
| P4 | Retrieval index | Contact sheet of 10 queries | Depth-Anything-V2-Small 0.10 GB, DWPose ONNX 0.35 GB (yolox_l + dw-ll_ucoco_384), CLIP ViT-L/14 1.71 GB (the 1.21 GB base model from October was deleted), onnxruntime; a Mac run (2026-12-19) |
| P5 | Stills: registry update, bake-offs, tiers, experiment, mispredictions; she hand-labels ~100 stills per mode | Results JSONs; contact sheets | Qwen-Image-2.1 33.1 + 7.6 GB, Z-Image-Turbo 32.9 + 6.7 GB, Animagine ~7 + 2.5 GB, SDXL base (to measure), VideoX-Fun code; ~4 to 6 h A100 |
| P6 | Animate: lineup update, timing probe, bake-off, tiers | Results JSONs; clips | LTX-2.5 needed files 69.8 GB bf16 (38.3 GB int8), Wan2.1-VACE-14B 75.1 GB repo, HunyuanVideo-1.5 34.6 GB; A100 hours sized after the probe |
| P7 | One scene in each mode, with voice, music, edit | Two MP4s she watches | Small |
| P8 | The ~3-minute story (mode her pick), ~36 shots at ~5 s | The film | ~$1 to $5 Claude; A100 from P5 and P6 timings |
| P9 | App, paper, slides, README tables from JSON via `make_figures.py`, ethics and commercial statements, attributions (Claude, VideoX-Fun, every dataset) | Smoke test loads every checkpoint the app uses | Small |

## Risks

- Claude may agree with Shreya's labels below kappa 0.7. Then she labels more of train, or the anime
  grader runs at 3 classes only.
- Sakugabooru favors standout action animation: calm dialogue framing is rarer than in a typical
  episode. The class counts after labeling show how much.
- The 40 GB A100 is tight for Qwen-Image-2.1 + its ControlNet (~41 GB of weights) and for the video
  models: int8 weights or CPU offload, checked in each timing probe.
- The two alibaba-pai ControlNets load through VideoX-Fun code, not diffusers.
- Licenses: Qwen-Image-2.1 research license, anime frames research only (studio-owned), MovieSum NC, HunyuanVideo-1.5
  excludes EU / UK / South Korea, trailer frames unlicensed (structure only). The commercial
  viability statement says what a product would swap.
- The doodle look is outside the Sakugabooru set too; the hand-labeled stills cover it.
- Steven ran far past its two-week slot. First commit and branches made 2026-12-19 (`develop`,
  `feature/shotcheck-anime`); there is no GitHub remote yet, so no PRs until one exists.
