# Plan v1 (October 2026)

Superseded by `docs/plan.md` (v2) on 2026-12-19. Kept for the record.

Agreed 2026-10-15. Four weeks, Colab A100, open-weight models only, built like an AIPI 540 project.
Persona and rigor rules live in `CLAUDE.md`; this file is the what and when.

## Question

Can a written story be turned into an animated storyboard, in live-action or anime style, where every
shot matches its planned framing and camera move and the characters stay recognizable from shot to
shot?

## How newer models change the design

2025-26 open image and video models already render modern cinematography and anime well. So the
project does not train them on old film. The work is what they still cannot do alone: plan the right
shot for each story beat, write it in cinematographer language, keep characters consistent, and verify
the result with our own CV model. Base models are chosen by a bake-off: three open models on the same
frozen eval set, best one wins, per style.

## Three tracks, developed in parallel

Each track goes data, train, test, optimize. Week 4 puts them together.

### Track A: NLP (story to shots)

| Part | Job | Models | Trained on |
|---|---|---|---|
| breakdown | Scene boundaries, INT/EXT, DAY/NIGHT | Naive: rules on location and time cues. Classical: TF-IDF + LogReg. DL: ModernBERT-base fine-tune, multitask heads, partial freeze vs full | MovieSum, 2,200 real screenplays, official split 1800/200/200 |
| shot planner | Per beat: scale, angle, lens, lighting, composition, camera move, following film grammar (establishing wide, coverage, close-up on the reveal) | Open LLM, zero-shot | Not trained |
| prompt compiler | Each shot to a prompt written like a director of photography, for live-action or anime | Rules + open LLM | Not trained |
| write | Shooting script in Fountain, multi-genre, English only (replaced 2026-12-09; full plan in `docs/writer_plan.md`) | Naive zero-shot, retrieval few-shot, QLoRA SFT on acclaimed MovieSum screenplays, packed 4 scenes per example | Trained on the A100 |

### Track B: CV (the grader)

| Part | Job | Models | Trained on |
|---|---|---|---|
| shotcheck | Shot scale of a frame | Naive: class prior. Classical: HOG + color histograms + LinearSVC. DL: ResNet-50, layers 1-3 frozen. Reference rows: Qwen3-VL-8B zero-shot (general) and ShotVL-7B (specialist, fine-tuned on ShotQA) | trailerShotScale (785 films' trailers, 3,378 shots, MovieShots classes), split by film |

Test sets: held-out trailer films (in-domain), ShotBench's 477 expert-labeled shot-size frames
(another dataset), and 100 generated images per style hand-labeled by Shreya. Anime gets its own set
because a classifier trained on live-action may fail on it. ShotVL is replicated on ShotBench's
original questions first (published 81.2) as an instrument check.

### Track C: Generative

| Part | Candidates | Picked by |
|---|---|---|
| Image bake-off | FLUX.2 [klein] 9B, Qwen-Image-2.1 (up to 10 reference images), Z-Image Turbo; Animagine XL 4.0 as the anime control. Licenses checked on each model card 2026-10-15 | 50 shots x 2 styles: shot-scale accuracy, prompt match, speed |
| stills tiers (on each style's winner) | Naive: raw beat text. Middle: cinematography prompt + reference image. DL: + per-character LoRA trained on our own generated character sheets | Same eval set |
| Video bake-off (lineup changed 2026-12-10 for cross-shot continuity) | LTX-2.5 22B (keyframe guides, reference-sheet IC-LoRA-Ingredients, Blender-layout IC-LoRA-Layout-To-Render), Wan2.1-VACE-14B (reference images plus first/last frame), HunyuanVideo-1.5 I2V 480p (keyframe-only control). Every shot gets its keyframe plus the character and location reference sheets from the image stage | 20 shots x 2 styles: camera-move match via optical flow, frame-to-frame consistency, character identity across shots |
| animate tiers | Naive: Ken Burns. Classical: optical-flow interpolation between keyframes. DL: video winner with a camera-move prompt | Same eval set |

Until shotcheck's ResNet is trained, an open vision-language model grades shot scale; Track C numbers
are re-run with shotcheck in week 3.

## Focused experiment

Does writing prompts in cinematographer language make open models hit the planned shot scale and
camera move, in both live-action and anime? Second question: does the character LoRA cost shot
accuracy?

## Schedule

| Week | Dates | A: NLP | B: CV | C: Generative |
|---|---|---|---|---|
| 1 | Oct 15 to 21 | MovieSum + data look; naive and classical breakdown | trailerShotScale + ShotBench; naive and HOG+SVM | Freeze the 50-shot eval set; image and video bake-offs |
| 2 | Oct 22 to 28 | ModernBERT; shot planner and compiler v1 | ResNet-50; VLM reference row | Character LoRA on the winning image model |
| 3 | Oct 29 to Nov 4 | Sweeps; 5 mispredictions per part | Sweeps; hand-labeled test sets | LoRA rank and scale sweep; focused experiment |
| 4 | Nov 5 to 11 | Put together: full pipeline, app, paper, post draft | | |

GPU steps run as Colab notebooks that clone the repo and call `scripts/`. Shreya presses Run; results
land in Drive or HF and get pulled back.

## Paper sections

Problem Statement, Data Sources, Related Work, Evaluation Strategy and Metrics (with rationale),
Modeling Approach, Data Processing Pipeline, Hyperparameter Tuning Strategy, Models Evaluated, Results,
Error Analysis, Experiment, Conclusions, Future Work, Commercial Viability Statement, Ethics Statement.

## Later, not in these four weeks

Per-character voices, MP3 export, Instant4D novel-view rendering on generated clips (MoviePOV), Reader's
goosebumps branching mode, a cinematic LoRA trained on film frames (see `docs/films.md`).
