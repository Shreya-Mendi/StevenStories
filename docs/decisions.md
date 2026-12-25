# Decisions

Newest at the bottom. Each entry: date, decision, who made it, why, and the run or file behind it
once there is one.

## 2026-10-15

- **Four weeks, not two.** Shreya. Four modeled stages with three models each is ~12 models solo.
  Uses the two spare weeks on the board.
- **Colab A100 for training.** Shreya. Same setup as her AIPI 540 projects.
- **Built as an AIPI 540 project, student persona.** Shreya. Naive, classical and deep learning per
  modeled stage, one focused experiment, five mispredictions per stage, paper, real app.
- **Interview and write get no model tiers.** Claude proposed, Shreya did not object. No labeled
  data for either. Revisit if she wants them tiered.
- **Repo layout follows PAEwall and HIT-UAV** (`setup.py` with per-step flags, `scripts/`, `main.py`
  app), replacing `cli.py` from SETUP-KIT.md. One `scripts/<stage>/` folder per modeled stage.
- **Shot vocabulary follows MovieShots labels** so the CV model can grade the generator. Pending a
  dataset access check.
- **Demo is a real web app, not GitHub Pages contact sheets.** The rubric says a basic app will not
  do.
- **`context/` is git-ignored.** It holds copies of Shreya's personal working rules and memory notes,
  which must not land in a public repo.

- **Stills DL tier adds a cinematic shot LoRA trained on real film frames.** Shreya. Before this,
  only breakdown and shotcheck touched real film data; the generator learned nothing from film.
  Source is public-domain color films only (Wikipedia PD list + archive.org PD license fields),
  because CineScale's research agreement forbids derivative works. Colorized re-uploads excluded.

- **Superseded the same day: newer open models instead of the public-domain film LoRA.** Shreya:
  "use newer data", "the newer models are pretty good at these", open-weight only. 2025-26 open
  image and video models already render modern cinematography and anime; training on 1937-1964 film
  would pull them backwards. `docs/films.md` kept as a fallback.
- **Base models picked by bake-off, per style.** Three open models on the same frozen 50-shot eval
  set; best scorer wins. Her "3 models compared, verified, chose" rule applied to model choice.
- **Two render styles: live-action and anime.** Shreya. Animagine XL 4.0 joins the image bake-off as
  the anime specialist; each style can pick a different winner.
- **Prompts written in cinematographer language; writing gets mystery craft.** Shreya. New Track A
  parts: shot planner, prompt compiler, and a write-stage bake-off of three open LLMs.
- **Three tracks (NLP, CV, generative) developed in parallel, integrated in week 4.** Shreya.

- **Bake-off lineup, from official model cards.** Images: FLUX.2 [klein] 9B (non-commercial,
  ~29 GB VRAM), Qwen-Image-2.1 (Shreya picked it over Qwen-Image + Edit-2511: newer, up to 10
  reference images, research license fits), Z-Image Turbo (Apache), Animagine XL 4.0 anime control.
  Video: Wan2.2-TI2V-5B (Apache), HunyuanVideo-1.5 I2V 480p (excludes EU/UK/South Korea), LTX-2 19B
  with official dolly/jib camera LoRAs (only dedicated camera control in the set; no pan or tilt).
  Wan2.2-I2V-A14B dropped: card needs 80 GB even with offload. A100 has no FP8 compute, so FP8 files
  only save memory. Downloads exceed 150 GB in total, so Colab runs one model per session.
- **Breakdown dataset rules (from the data look).** Remove the 3 train films whose IMDb id is also in
  test. Drop films with under 20 parsed scenes from every split. Detokenize action text. No
  `stage_direction` text reaches model input (every one is a heading, intercut, shot heading or
  transition). Camera words stripped from input; close/medium/wide shot labels kept as weak labels.
- **Dataset built; two parser problems found by the leak audit and fixed.** (1) MovieSum tags some
  scene headings as `<character>`; these now start a new scene (recovered 4,211 train / 686 val /
  413 test boundaries). (2) Our own cleaning trimmed sentence-final periods; fixed, test corrected.
  Result: train 1,719 films / 234,820 scenes, val 193 / 26,598, test 196 / 30,331
  (`data/outputs/breakdown_dataset_stats.json`). Known residual noise: heading-like text inside
  0.16% of train units, 0.017% at boundaries (`data/outputs/breakdown_leak_audit.json`). Test has
  only 112 medium and 85 wide shot labels, so shot macro-F1 will be noisy.

- **Breakdown baselines, test split (196 films, 262,827 units, 30,328 scenes).** Files:
  `data/outputs/breakdown_comparison_test.json` and `breakdown_{model}_test.json`.

  | Model | Boundary F1 exact | Boundary F1 within 1 | INT/EXT macro-F1 | DAY/NIGHT macro-F1 | Shot macro-F1 |
  |---|---|---|---|---|---|
  | naive (cue words) | 0.0195 | 0.0215 | 0.2537 | 0.3673 | 0.2989 |
  | naive_structure (action after dialogue) | 0.1744 | 0.3689 | 0.2537 | 0.3673 | 0.2989 |
  | classical (TF-IDF + LogReg + cohesion) | 0.8185 | 0.8233 | 0.5823 | 0.6586 | 0.4969 |
  | classical_text_only (ablation) | 0.7205 | 0.7347 | same | same | same |

  The first classical run scored 0.818 and looked too good, so it was audited: lowercase transitions
  ("Cut to:", "OMITTED", "dissolve") leaked boundary cues. They touched ~1.4% of boundaries, so the fix
  barely moved the number (0.8182 to 0.8185); the score is mostly real signal on screenplays. The
  text-only ablation shows screenplay format (line type, line length) is worth ~0.09 F1. Weak spots:
  INT/EXT class F1 0.108 (1.7% of scenes), medium shot F1 0.229 (n=112). Open question: whether this
  transfers to story prose, which has no screenplay format. Needs the prose test.

- **Stills eval set frozen: `data/examples/eval_shots.json`** (Claude-drafted fixture, for Shreya to
  review). Original mystery "The Stopped Clocks of Saltmere", 10 scenes x 5 shots, a recurring cast
  of 4 with fixed visual descriptions, 10 shots per scale (ECS/CS/MS/FS/LS), all 11 camera moves
  (static 15, others 3 to 6), all four INT/EXT x DAY/NIGHT pairs. `video_subset` = 20 shots, 4 per
  scale, every move. Choices made while building it: the naive prompt opens with "A photo of:" or
  "An anime image of:" so styles differ; CLIPScore is scored against the beat for every tier;
  character consistency uses CS/MS/FS shots only and reports an unrelated-pairs floor (whole-frame
  CLIP also rewards a shared setting); each shot's seed depends only on its id.

- **Shotcheck built against synthetic data; assumptions to check when CineScale arrives.**
  - Frame path pattern `{film}/{seconds:06d}.jpg` is a guess; `time` assumed to be seconds; CSV
    delimiter sniffed. Up to 1% missing frames tolerated, more fails with a listing of what exists.
  - MLS mapped to FS (Full Shot). CineScale does not define MLS; film usage is "knees up", between
    MovieShots MS and FS. Check on real frames. Note CineScale's own "FS" (code 0) means Foreground
    Shot and is dropped.
  - Black bars trimmed only when present on both opposite sides at similar size.
  - Shotcheck macro-F1 averages over classes present in gold or predictions (breakdown uses a fixed
    label list; same result whenever every class appears in test).
  - No scale-changing augmentation (no crops or zoom): cropping changes the shot-scale label.
  - VLM reference row: `Qwen/Qwen3-VL-8B-Instruct` (Apache 2.0, card checked 2026-10-15), needs
    transformers >= 4.57; its batched call has not run yet. The final evaluate runs on the Mac, since
    a scikit-learn version mismatch can break loading the classical model on Colab.

- **Animate built; camera-move grader passes its instrument check.** Graded classes are static,
  in, out, left, right, up, down: 2D optical flow cannot tell a pan from a lateral dolly (no
  parallax model), so those merge. Thresholds (translate 0.0252 of frame, zoom 0.0266) tuned on 84
  synthetic Ken Burns clips, 100% on 84 held-out clips of a different size and length
  (`data/outputs/animate_grader_check.json`). Caveat: Ken Burns scores near 100% by construction;
  subject motion in model clips is the real test. The classical tier (flow interpolation) failed at
  first (1/11: Farneback returns ~0 flow on a 125 px keyframe gap); fixed by global SIFT + RANSAC
  alignment before Farneback refinement (11/11). Clips: 73 frames (~3 s) at 832x480. Wan's diffusers
  image-to-video class, LTX-2 LoRA loading through diffusers and LTX-2 fitting in 40 GB are
  inferred, not verified; the first Colab run checks them.
- **Incident: an agent downloaded `openai/clip-vit-base-patch32` (1.21 GB) into the Mac's Hugging
  Face cache during a test.** Cause: torch was installed mid-build after the agents were told it was
  absent, so an importorskip test ran for real. The test is now opt-in (`ALMIGHTY_MODEL_TESTS=1`).
- **Full suite 2026-10-15: 84 passed, 3 skipped** (two need diffusers, which is Colab only; one
  downloads model weights and is opt-in).

## 2026-10-16

- **CineScale dropped for trailerShotScale + ShotBench.** Shreya: the CineScale form gave no data
  (a Mailchimp list; the frames are sent on request). Replacements, both on Hugging Face, no form:
  - Train / val / test: `emanuelebezzecchi/trailerShotScale`. 20,266 frames, 3,378 shots, 785 films'
    trailers, exactly the MovieShots classes. **No license or source on its card.** Its codes match
    MovieShots (Rao et al., ECCV 2020), so it is treated as research-use and MovieShots is credited;
    this goes in the ethics statement.
  - Cross-dataset test: `Vchitect/ShotBench` (Apache 2.0), shot-size questions only: 485 frames from
    200+ films, mostly Oscar-nominated for cinematography, 7 classes mapped to 5 (Medium Close Up to
    CS, Medium Wide to FS: an assumption). 8 answers spanning two of our classes dropped as
    ambiguous, 477 kept.
- **ShotVL-7B added as a reference row and the default grader for Track C** (Shreya's idea).
  `Vchitect/ShotVL-7B`, Apache 2.0, Qwen2.5-VL-7B fine-tuned on ShotQA; card reports shot-size 81.2 on
  ShotBench vs 69.1 for its base. Both VLMs get the same ShotBench-style 7-option question.
  Instrument check before trusting it: replicate the 81.2 on ShotBench's original 4-option questions.
- **Data look findings and rules** (`data/outputs/shotcheck_data_report.json`,
  `shotcheck_black_frames.json`, `figures/shotcheck_samples.jpg`):
  - 6 near-identical frames per shot, so splits are by film (IMDb id), train keeps all 6 frames, val
    and test keep one middle frame per shot (n counts independent shots).
  - 34% of trailer frames have letterbox bars baked into 16:9 vs 1.5% of ShotBench frames; bars are
    trimmed before every model so "has bars" cannot stand in for "wider shot".
  - 3.6% of train frames are near-black fades that still carry a label; dropped (99th-percentile gray
    under 20). Val/test take the middle visible frame. ShotBench left as labeled.
  - Near-duplicate check (dHash, <= 6 bits) flagged 31 ShotBench frames; the 8 closest were checked
    by eye and none are the same picture (dark, flat frames fool the hash). No evidence of leakage,
    not proof of none.

- **Shotcheck baselines** (`data/outputs/shotcheck_{test,shotbench}_summary.json`). Classical C sweep
  on val: first grid 0.01 / 0.1 / 1 (0.402 / 0.378 / 0.354; C=10 stopped after 10+ min), second grid
  0.001 / 0.003 / 0.01 / 0.03 (0.424 / 0.415 / 0.402 / 0.388). Best C=0.001 sits at the grid edge
  again: heavy regularization helps, so HOG features carry only a weak signal. Test, 5-class
  macro-F1: naive 0.198, classical 0.507. ShotBench: naive 0.193, classical 0.312 (cross-dataset drop).
  3-class: classical 0.614 test, 0.486 ShotBench.

- **First A100 run audited; drivers rebuilt (Shreya approved fixes 1-8).** What happened: the tab
  lost its runtime connection, the queued cells were lost, and a second Run all skipped the cells
  still marked pending (ResNet gate and sweep, VLM grading, shotcheck evaluate); `files.download` was
  blocked, so no result left the runtime before it disconnected. The breakdown stage did run end to
  end there (test boundary F1 0.888 vs classical 0.823, read off the notebook) but its checkpoint and
  predictions were not saved, so those numbers are not citable. Fix: `scripts/colab_run.py` runs each
  stage as one cell, saves every step's outputs to Drive with a `.done` marker (resume after any
  disconnect), writes `run_log.txt` and `last_error.txt` to Drive, deletes frames only when every step
  that reads them is done. Proven end to end on a CPU first, including a resume on a fresh machine
  (`tests/test_colab_drivers.py`). Also: `processor_kwargs` warning fixed in `vlm_reference.py`.

- **Results store: private Hugging Face repo `ShreyaMendi/almighty-steven-runs`, not Drive.** Shreya:
  no Drive space; zip and download each stage, push to HF; repo name and write token confirmed. Each
  step pushes its outputs, `.done` marker and run log in one commit under `runs/a100/<stage>/`; the
  setup cell checks the token owner and write access before any training. Repo stays private: the
  weights were trained on CC BY-NC (MovieSum) and unlicensed (trailerShotScale) data.

## 2026-12-09: writer stage

- **Writer becomes a modeled stage: a shooting-script writer fine-tuned on acclaimed screenplays**
  (Shreya's go on the plan in `docs/writer_plan.md`). Multi-genre, not mystery-only: the mystery
  focus came from reading her Oct 15 line too narrowly. Seedance was dropped: no open weights for
  1.0 / 2.0 / 2.5 as of early Dec 2026, so it can be neither run locally nor fine-tuned.
- **"Acclaimed"** = an Oscar nomination or win for original screenplay, adapted screenplay or
  cinematography (Wikidata), or IMDb >= 7.5 with >= 100k votes (`scripts/writer/acclaimed.py`):
  train 500 / val 42 / test 77 films; Oscar-only 288 / 21 / 48 (`data/outputs/writer_acclaimed_counts.json`).
- **Writer data rules** (data look over 619 acclaimed films, 84,995 raw scenes; code in
  `scripts/writer/fountain.py`; counts below are from the full build over all splits,
  `data/outputs/writer_dataset_stats.json`): a master scene starts at a heading with INT or EXT in it,
  and shot or secondary headings stay inside the scene as a capitalised line (2,207 merged); 4,990
  headings tagged as `<character>` open scenes; cue extensions split into parentheticals go back on
  the cue (24,087 attached: V.O., O.S., O.C.; 32,550 CONT'D and MORE dropped as page-break debris);
  camera directions and transitions are kept, unlike the breakdown input. Targets with no heading,
  no text or over 1,500 words are dropped. Scene cards are built by rules, never by a language model.
  The writer has its own detokenize wrapper: the shared one misses caps contractions and a lone space
  before ! or ?, and fixing it there would change the already-built breakdown dataset. OCR junk before
  headings and cue names is stripped (a leading `!` made Fountain read whole speeches as action).
- **Heading fallback:** a film with fewer than 20 INT/EXT headings is re-read with any heading opening
  a scene, except camera shots, transitions and bare "SCENE n" labels (JFK, Shrek, The Battle of
  Algiers write no INT/EXT). 19 films recovered. About 20 acclaimed films stay lost: MovieSum's own XML
  has 1 to 6 `<scene>` tags for the whole script (Misery, The Princess Bride, Tar).
- **English only, and no cut text (Shreya: "we can focus on english language only").** Reading 5 random
  training scenes found 2 with words cut at the page margin ("Ethan heads toward a servic"). Filter
  (`scripts/writer/quality.py`): share of lowercase words that are not English words but are the start
  of one. Clean scripts 0.3% to 0.9%, cut scripts 2.5% to 2.8% (Mission: Impossible - Fallout,
  Parasite), non-English 14% to 24% (Anatomy of a Fall, Dangal). Films at or above 2% are dropped (35).
  Checked: the only films under 2% with an unknown-word rate above 6% are English (slang, OCR noise).
- **Final writer dataset:** train 1,669 films (446 acclaimed, 254 with an Oscar craft nomination),
  225,736 target scenes (64,319 acclaimed); val 191 films (40 acclaimed), 25,622 scenes; test 190 films
  (73 acclaimed), 29,140 scenes (11,196 acclaimed). Fountain round trip: 100% on val and test, 99.998%
  on train. Token budget (Qwen3 tokenizer, `data/outputs/writer_data_report.json`): the acclaimed
  subset is 84.4M tokens per epoch, and the 827-token story summary is about two thirds of every
  example, so one full epoch is too long for a Colab session; the training plan has to subsample or
  shorten the context.
- **Video research (2026-12-09):** no open Wan 2.5+ or HunyuanVideo 2; LTX-2.5 22B (Jul 2026) adds
  reference-sheet (IC-LoRA-Ingredients) and Blender-layout (IC-LoRA-Layout-To-Render) conditioning;
  MiniMax-H3's license excludes the US. Proposed bake-off: LTX-2.5, Wan2.1-VACE-14B,
  HunyuanVideo-1.5 I2V. Awaiting Shreya's go. The Colab runtime this session is an A100 **40GB**.

## 2026-12-10: writer packing, genres, video lineup (Shreya: "go on all three, A for the writer")

- **Packed writer examples** (`scripts/writer/pack.py`): one chat per pack, the story header (genre,
  main characters, plot summary) once, then up to 4 consecutive card -> scene turns; loss on the scenes
  only. Packs never cross a dropped scene and stop above 4,096 tokens. Acclaimed train: 16,612 packs
  (15,455 with 4 scenes), 37.5M tokens per epoch instead of 84.4M, target share 41% instead of 18%
  (`data/outputs/writer_pack_stats.json`; Qwen3 tokenizer, ~5 tokens per chat message assumed).
- **Genres** (`scripts/writer/genres.py`, Wikidata P136): 2,195 of 2,200 films have a genre, 2,187 map
  to one of 19 coarse genres (drama 1,267, comedy 806, action 611, thriller 564, crime 456, horror 379,
  ...; western 35, sports 29, animation 11). Counts in `data/outputs/writer_genre_counts.json`.
- **Video bake-off lineup:** LTX-2.5 22B, Wan2.1-VACE-14B, HunyuanVideo-1.5 I2V 480p (keyframe-only
  control). `scripts/animate/models.py` still lists the October lineup; it changes in the video
  bake-off build, which gets its own plan (diffusers support, fit on a 40 GB A100, download sizes).

## 2026-12-10: writer training build (Shreya: "go on, push data to hf, keep all three, gate sets budget")

- Base-model candidates stay at three: Qwen3.5-9B, Gemma 4 12B, Qwen3.6-27B (4-bit QLoRA for the 27B).
  The gate's measured tokens per second sets how many packs each full run trains on.
- Loss covers each scene plus the end-of-turn token right after it, so the model learns to stop;
  scenes are found in the rendered chat by text search, so the same code serves Qwen and Gemma
  templates (`scripts/writer/chat_data.py`). Checked on 200 seeded val packs with the Qwen3 template:
  real token counts are 1.006x the pack.py estimate (target tokens 0.975x), none longer than 4,608.
- Retrieval tier shows at most 900 words of example scenes (~1,500 tokens, inferred).
- Writer data goes to the private repo under `data/writer/` with a sha256 manifest (8 files, 323.5 MB
  incl. genres.csv); Colab refuses any file whose hash differs (`scripts/writer/manifest.py`).

## 2026-12-10: shotcheck A100 results and the ShotVL answer fix

- A100 run (A100-SXM4-40GB, 81 min) finished every shotcheck step. Test macro-F1 (5-class), n=514:
  naive 0.198, HOG+SVM 0.507, ResNet-50 frozen 0.831 / partial 0.837 / **full 0.857**, Qwen3-VL-8B
  0.500, ShotVL-7B 0.548. ShotBench frames, n=477: ResNet full 0.559, ShotVL 0.711. Full fine-tuning
  was selected on val (0.845). The ResNet drops ~0.30 macro-F1 from our test to ShotBench: the
  cross-dataset gap flagged earlier is real (`data/outputs/shotcheck_*_summary.json`).
- Where that gap sits (prediction CSVs): the ResNet calls ShotBench's "Wide" FS (56 of 68), "Medium Wide"
  MS (42 of 68) and "Extreme Wide" FS (44 of 70), while ECS / CS / MS keep F1 0.78 / 0.82 / 0.60 (ShotVL
  0.77 / 0.73 / 0.58). A one-step shift at the wide end: our trailer labels draw the full/long boundary
  wider than ShotBench (inferred). The mapping (`SHOTBENCH_TO_SCALE5`, fixed 2026-10-16) is NOT changed
  after seeing these results; this goes into the error analysis instead. On 3 classes the ResNet
  matches ShotVL on ShotBench (0.787 vs 0.784).
- Results were copied in from the downloaded zip (checkpoint hashes match the training logs); the two
  summaries were rebuilt on the Mac by `evaluate` so the naive and HOG+SVM rows sit next to the A100 rows.
  The zip is archived in `dist/a100/` (git-ignored).
- ShotVL replication: 68.2% vs 81.2% published (n=485). 66 answers unparsed: 42 empty, 24 explanations
  that named no option (9 cut off by the 64-token limit). On the 419 readable answers ShotVL scores
  79.0%, so the model and image handling work; the gap is answer reading.
- Fix (Shreya's go): answer limit 64 -> 256 tokens; every run now reports answers that hit the limit and
  saves the raw tokens of empty answers. **ShotBench's own prompt and answer extraction are not copied**
  (Shreya): the replication's job is to show the model and image pipeline work, which the 79.0% on
  readable answers already shows; our grading prompt is our own either way. The report states the gap
  and its cause instead of closing it. Rerun replication, ShotVL grading and evaluate on the A100.

## 2026-12-10: ResNet focused experiment and step versioning (Shreya: "yes build it into the next upload")

- Why: full fine-tuning peaked at epoch 1 (val 0.845) and overfit; its cosine schedule spanned 15
  epochs, so the LR was still 90% of peak when early stopping ended the run (2.71e-5 of 3e-5 at
  epoch 4); one LR served both the random head and the pretrained backbone; and 13,596 train frames
  are only 2,315 shots (2,195 with 6 near-identical frames).
- Design (`scripts/shotcheck/optimize.py`, picked on val at every step): AdamW with discriminative LRs
  (head 1e-3, backbone 1e-5 / 3e-5 / 1e-4), warmup + cosine over 5 epochs stepped per batch; the best
  backbone LR with one random frame per shot (15 short epochs, ~2.5 full epochs of steps); SGD +
  Nesterov momentum + one-cycle at backbone 3e-3 / 1e-2 (head 10x) on the better data setting, the
  course's Adam comparison (two max LRs only, not a full SGD sweep); the winner again with seed 1.
  ~1.5-2 h of A100 (inferred). New options default to the old behaviour, so existing checkpoints load.
- The app keeps the current resnet50_full until Shreya decides; `shotcheck_dl_experiment.json` records
  whether the winner beats it on val.
- Colab steps that change are renamed instead of deleting their markers: VLM steps carry the answer
  limit (`replication_t256`, `grade_vlm_*_t256`; Qwen3-VL is regraded too, so both VLM rows use the same
  settings) and evaluate is `evaluate_r2`. The old markers stay in the store as history. CPU smoke of
  both drivers passes with the 17 shotcheck steps (7.8 min).
- 2026-12-10 ~06:50 UTC the Colab runtime disconnected during breakdown `full` (started 06:36). Gate
  and the 4 sweeps are in the store; rerunning the breakdown cell resumes at `full`.

## 2026-12-10: writer bake-off, generation, judge and Colab driver (Shreya: "continue building the scripts")

Built `scripts/writer/{generate,bakeoff,judge,stage}.py`, `run_writer` in `scripts/colab_run.py` and
`notebooks/writer_train.ipynb`. Assumptions decided inside the approved plan:
- **Evaluation cards** (`generate.eval_cards`): scenes from acclaimed films that have a scene before them
  (the training context always has one), at most 5 per film, stratified by the card's length bucket,
  seed 0. Bake-off: 60 val cards. Test: 300 cards. Every tier writes for the same cards.
- **Decoding:** temperature 0.7, top-p 0.9, seeded per batch (greedy loops on long creative text).
  `MAX_NEW_TOKENS = 1536` covers the val p99 scene (1,424 tokens; p50 131, max 3,283); scenes that hit it
  are counted. Prompts are left-padded and length-sorted. Checked on a tiny Qwen3.5 (hybrid linear
  attention): left-padded prefill logits match single-prompt logits to 1e-7, greedy batched output
  equals one-at-a-time output; `batch_check` repeats this on each real candidate.
- **Format scoring** strips a leading empty think block and a markdown code fence from every tier the
  same way; any other text before the heading stays a format error.
- **Judge:** the A/B answer is read from the next-token logits (`logits_to_keep=1`, so a 262k-vocab
  judge does not build ~5 GB of logits per batch), never parsed from text (the ShotVL lesson). Both
  scenes are cut to 600 words so length alone cannot give the real one away. Loaded in 4-bit. If the
  instrument check fails, the judge tiers are skipped and no fool rate is reported.
- **One writer model per session:** the winner is loaded once with one LoRA adapter, and each step
  resets it to the fresh adapter or loads a trained one. The gate, sweep and both arms start from the
  same adapter, and the naive tier is the base model computed by the same code (B = 0). Saves a reload
  per step (~10 loads, minutes each for the 4-bit 27B).
- **Resuming:** arms push a checkpoint to the repo every 50 steps; a checkpoint whose config or step
  count differs from the current run is refused; a finished arm deletes its checkpoint.
- **Environment:** the writer gets its own notebook and install line (transformers >= 5.20 for
  `qwen3_5` / `gemma4_unified`, peft 0.22.0, accelerate 1.16.0, bitsandbytes 0.50.2,
  flash-linear-attention 0.6.1), so the shotcheck rerun keeps the environment its numbers came from.
  transformers uses `fla` for Qwen3.5's gated delta rule when installed; `causal-conv1d` is skipped (source
  only, compiles CUDA at install; its op is a small conv1d with a plain-torch fallback). The driver
  fails before any download if a package is missing.
- **Disk:** weights measured on the Hub: Qwen3.5-9B 19.3 GB, Gemma 4 12B 24.0 GB, Qwen3.6-27B 55.6 GB,
  judge Gemma 4 31B 62.5 GB (none gated). The losing candidates' weights are deleted after `pick`
  unless one of them is the judge.
- CPU smoke (`python -m scripts.colab_run --smoke-writer`, also in `tests/test_colab_drivers.py`): real
  data from 7 films (packs <= 1,900 tokens), real Qwen tokenizer, a tiny random Qwen3 for every model;
  all 19 steps run in ~1.7 min and a fresh-machine rerun restores 28 files and skips every step.

## 2026-12-17: anime shot-size data, curated and labeled by us (Shreya: "Let's curate the anime dataset ourselves", "option b", "go ahead without me")

- **Why our own set:** the live-action ResNet has almost no animation to learn from (Wikidata: 607 of
  782 trailer films matched, 2 with an animation genre). The only labeled anime shot-scale set found,
  AniFeature (CineScale), needs a research-use agreement that forbids redistribution and derivative
  work, and has 3 classes. Building our own keeps the 5 live-action classes and our own terms.
- **Source: Sakugabooru2025** (huggingface.co/datasets/trojblue/sakugabooru2025, MIT compilation;
  the anime belongs to its studios, so frames stay private, research-only, never in a public repo or
  Space). Google Images was ruled out: scraping it breaks Google's terms, results are mostly fan art
  and posters rather than film frames, and a search for "close-up" picks images by the label we
  predict.
- **Clip rules** (`anime_catalog.py`, 240,242 posts read): video, Safe rating, a series tag, no
  sketch / western / Chinese / CGI / live-action / title tags, and at least one tag that says a
  character is on screen. The character rule came from the data: the first 71 frames, before the
  rule, were about one third effects with no character (no shot size to read); after it, about 3
  in 48. Series tags seen on one post form one franchise (union-find), at most 12 clips each.
  Result: 3,293 clips, 726 franchises, posts from 2014-2024.
- **Disk:** the Mac had ~15 GB free (97% full). Tars are never stored: `anime_frames.py` streams each
  tar over HTTP range reads, reads only headers plus the chosen clips (~26 GB over the network,
  estimated from tar sizes), keeps one 640 px JPEG per clip and deletes the clip. No tar-size limit
  (a 3 GB limit cost ~8 GB less transfer but kept only 2014-2019 posts).
- **Frame:** middle frame of the clip's longest shot. Cuts = HSV-histogram correlation under 0.6
  between consecutive 64x36 thumbnails; runs under 6 frames (impact flashes, smears) are not shots.
  Black (p99 < 20, the trailer rule) and flat (gray std < 6) frames are dropped.
- **Dedup and split** (`anime_dataset.py`): dHash within 6 bits = one picture, lower post id kept,
  across franchises. Split by franchise, seeded, 70/15/15 of franchises (the trailer fractions).
- **Labels, option B:** Shreya labels the test split blind on a local page (`anime_label_app.py`, keys
  1-5, D drop, U unsure). Claude labels every split from the same guide (`docs/anime_label_guide.md`)
  plus 10 live-action reference frames (2 per class). The references were picked by Claude by eye
  from seeded candidates, because random trailerShotScale frames carried label noise (a waist-up
  "CS", a bridge with no person as "FS"). Cohen's kappa on the test split decides whether Claude's
  train/val labels are used: 0.7 on 5 classes. Test numbers always use her labels.
- **Claude settings:** claude-opus-5-5 (the skill default; Haiku 5.5 is 40x cheaper per token and is
  her call after the pilot), effort low, JSON schema output, prompt cache on the shared prefix.
  A 50-frame pilot through the normal API measures real cost before the half-price batch. No API
  call has been made; no credentials are on the machine.
- **Labels kept at 5 classes;** anime stills are graded on the 3 coarse classes (close / medium / wide)
  as planned, and the 5-class numbers are reported too.
- **Run result** (`data/outputs/anime_frames_report.json`): 3,293 clips tried, 3,283 kept, 3 dropped
  black, 7 flat, 0 missing from their tar, 25.85 GB streamed in 8,189 s on 8 worker processes. Frames
  take 155 MB on disk; the temp clip folder ended empty. Median clip: 511 frames, 6 shots.
- **dHash alone was wrong for anime.** The first split run dropped 52 frames as duplicates. A contact
  sheet showed every flagged pair (204 pairs within 6 bits) was two different shots from different
  shows; the highest 32x32 grayscale correlation among them was 0.84. Cause: an 8x8 difference hash
  of a frame with a bright centered subject reads "rising left half, falling right half" whatever
  the picture. Fix: a hash match must also correlate >= 0.9 on 32x32 grayscale thumbnails (a
  re-encode of one frame is ~0.98+, inferred). Result: 204 hash matches rejected, 0 duplicates, all
  726 franchises kept. The same hash rule made the "31 ShotBench frames in trailerShotScale" count
  in `shotcheck_data_report.json`; its 20 stored pairs correlate 0.00-0.71, so that count is likely
  all false matches. Flagged as its own task, not changed here.
- **Splits** (`data/outputs/anime_dataset_stats.json`): train 2,346 / val 472 / test 465 frames over
  508 / 109 / 109 franchises, no franchise in two splits, largest franchise share <= 2.6% of a split.
  Aspect ratios: 16:9 2,220, 4:3 723, wider than 1.85 the rest.
- **Test split by eye:** the first 48 frames in labeling order hold all five classes; ~5 of 48 are
  drop cases (a title card, a page of text, effects with no character), so ~420 of 465 labeled
  frames expected (inferred).
- **Small fixes:** the label page moved to port 8540 (8765 is taken by another local service on this
  Mac); the guide's wrapped lines now render as one paragraph; `anime_frames.py` raises when
  `cv2.imwrite` returns False instead of logging an unsaved frame as kept. 24 tests pass.
- **Pilot 1** (Shreya ran it, `anime_claude_pilot_claude-opus-5-5_ex2_reffull.json`): Opus 5.5,
  effort low, 50 test frames, 50/50 end_turn, $0.42, 28 s. Labels CS 17, MS 15, FS 8, ECS 4, LS 3,
  DROP 3; confident on 25/50; 47 output tokens per frame on average. The shared prefix was 20.8k
  tokens because the 10 references went in at 1280-1920 px (~2k tokens each), ~73% of the $0.0084
  per frame. The $13.85 batch projection assumed every batch request hits the cache, which batches
  do not promise; at zero hits it is ~$135 (inferred).
- **References shrunk to 640 px** (her go): same size as the frames being labeled. Prefix expected
  ~4k tokens (inferred, 640x360 is ~300 tokens). Each pilot run now writes its own files named
  `<model>_ex<n>_ref<side>`, so runs never mix; pilot 1's files were renamed to `..._reffull`.
  25 tests pass.
- **Opus 5.5 only, budget $100-150 for all anime labeling** (Shreya, 2026-12-17: "we stick with opus
  for now, no fable"). Fable 5.2 was offered for a bigger-model pilot and declined; not in the code.
- **Pilot 2** (`anime_claude_pilot_claude-opus-5-5_ex2_ref640.json`): same 50 frames, 640 px references.
  Prefix 4,389 tokens (was 20.8k), $0.00353 per frame (was $0.00844), $0.177 for the pilot, 21.5 s.
  All 50 labels identical to pilot 1 (0 changed); confident on 26/50 (was 25). So the shrink cost no
  labels, only money. Same labels twice shows Claude is consistent, not that it is right; that
  needs her blind labels. Full run, 3,283 frames: $5.80 as a batch with cache hits (script
  projection), ~$11.6 through the normal API, ~$33-40 as a batch with no cache hits (inferred). All
  under her $100-150 cap, so no code-side budget guard; the hard cap is a Console spend limit.
- **Guide rule added while labeling** (her question "what if its just an arm?"): "No face in frame":
  a body part filling the frame is ECS; a headless body is judged by how much of it shows (waist MS,
  knees or feet FS). Both pilots ran on the old guide (sha256 prefix 1be93683); their files now carry
  `_g1be93683`. Run names include the guide version (now gaae454c1), so the rerun after her guide
  questions writes new files. Claude must be rerun on the final guide before agreement is computed,
  so both labelers follow the same written rules. 26 tests pass.
- **2026-12-18, first agreement read** (her 78 blind test labels, the first 78 frames of the test
  split in order; she dropped 6 and marked 3 unsure). Claude was rerun on the current guide
  (gaae454c1) over the same 78 frames at effort low: $0.266. Scored with the new
  `anime_labels.py --score` (data/outputs/anime_label_agreement_pilot_claude-opus-5-5_low_ex2_ref640_gaae454c1.json):
  71 frames neither dropped, kappa_5 0.601 (bootstrap 95% range 0.454 to 0.734), linear-weighted
  kappa_5 0.718 (0.600 to 0.821), kappa_3 0.686, 50 exact / 19 one class apart / 2 two or more.
  Removing her unsure frames barely moves it (0.610). **Fails the 0.7 gate.** The gate stays
  unweighted kappa_5 as set before any labels were seen; weighted kappa is reported next to it, not
  swapped in after the fact.
- **Effort experiment (her go: "yes make both edits and run medium").** Same 78 frames, everything
  fixed but effort low -> medium: $0.432, mean output 45.1 -> 151.5 tokens, all 78 end_turn.
  kappa_5 0.567 (0.421 to 0.705), weighted 0.660, kappa_3 0.643, 48 / 19 / 4. No gain: the change is
  inside the bootstrap range, and if anything it went down. Low and medium give the same label on
  69 of 78 frames, so Claude is self-consistent and its disagreement with her is systematic (a
  different boundary convention), not noise that more thinking removes. Effort stays low. This is a
  candidate for the rubric's focused experiment.
- **Code changes behind those two runs.** `anime_claude_labels.py` takes `--effort` (default low) and
  run names are now `<model>_<effort>_ex..`; the three earlier pilot files were renamed to carry
  `_low_` (all three recorded effort low; file contents untouched, so their JSON `run` field keeps
  the old name). `--submit` records effort and run name in claude_batches.json. `anime_labels.py`
  adds linear-weighted kappa, a seeded 2,000-resample bootstrap range on both kappas, the
  classes-apart count, and `--score PILOT_CSV`, which builds no splits and prints no confusion matrix
  (the JSON holds it) so the printout cannot steer her remaining test labels. The key for these runs
  came from a git-ignored, mode-600 `.env` she wrote herself; Claude never read its value. Full
  suite: 163 passed, 3 skipped (30 in test_anime.py).
- **2026-12-18, Claude's labels used despite the failed gate (Shreya: "we can use claudes labels,
  theyre good", then "take claude's labels on all of them, go ahead with the batch").** She reviewed
  the 25 test frames where her blind label and Claude's (low, gaae454c1) differ. Largest pattern: 8
  frames cut at the shoulders or upper chest, which she called MS and Claude CS; the guide's CS row
  ("head and shoulders down to about the chest") sides with Claude. Claude's own read (not
  independent: same model as the labeler) was guide supports Claude 19, her 1 (#13, chest only),
  ambiguous 5. She took Claude's label on all 25. Recorded in
  `data/processed/anime/labels_shreya_revisions.csv` (blind label, new label, source run, review
  number); `labels_shreya.csv` keeps her 78 blind rows untouched. `anime_labels.py` builds the test
  split from the revised labels and computes agreement only from the blind ones, so the reported
  agreement stays kappa_5 0.601. **Consequence to state in the paper:** on these 78 frames the final
  test labels equal Claude's labels exactly (CS 22, MS 22, FS 16, LS 9, ECS 5, DROP 4), so they are
  Claude labels verified by a human, not independent human labels. The independent measure is the
  blind agreement. Train/val will be built with `--force` (gate overridden by her review).
- **Full batch submitted 2026-12-18 04:25** on the same guide and settings as the accepted pilot
  (claude-opus-5-5, effort low, 2 references per class at 640 px, gaae454c1): 4 batches, 3,283
  frames, ids in `claude_batches.json`. Cost projection from the pilot ~$5.6 if the cached prefix is
  hit, up to ~$33 if not (inferred). The guide clarifications discussed (CS/MS line, thigh cuts,
  credits over a readable character) were not made first, so the batch uses exactly the rules she
  accepted; they only matter if she labels more test frames.
- **Batch collected and splits built, 2026-12-18.** All 4 batches ended, 3,283 of 3,283 succeeded
  (all end_turn), **$5.22** (collect's count from the returned usage; mean cache read 4,508.6 tokens
  per frame, so the shared prefix was hit almost everywhere). Labels: CS 863, MS 788, FS 781, LS 458,
  ECS 275, DROP 118. On the 78 test frames the batch matches the accepted pilot on 77. Agreement of
  the batch labels with her blind labels (data/outputs/anime_label_agreement.json, the number to
  cite since these are the labels trained on): kappa_5 0.586 (bootstrap 0.437 to 0.722), weighted
  0.699, kappa_3 0.666, 49 / 19 / 3. `anime_labels.py --force` (trusted false, forced true) wrote
  data/processed/shotcheck/anime_{train,val,test}.csv: train 2,262 frames / 499 franchises, val 452
  / 102, test 74 / 44, no franchise in two splits. Test is her revised labels (25 revisions), so
  small: ~74 frames.

## 2026-12-18: anime grader, ResNet on the anime splits (Shreya: "go straight to the anime resnet plan", "go in")

Plan she approved: rows naive, classical, live-action ResNet zero-shot (plus AdaBN), and the
ResNet fine-tuned from the live-action checkpoint; selection on val, test once; focused experiment
live-action init vs ImageNet init on nested train slices (ImageNet weights download approved).
Code: `scripts/shotcheck/anime_grader.py`, options added to `train_deep_learning.py` (defaults
unchanged), tests in `tests/test_anime_grader.py`. Full suite after the change: 173 passed, 4
skipped (the 4th is the anime checkpoint smoke test, which skips until the model exists).

- **Mac, not the A100.** Timed on the M4 GPU at batch 32, 224 x 384, one training step per image:
  features 21.1 ms, partial 28.9 ms, full 78.3 ms; full used 6.7 GB of the 16 GB shared memory.
  Frames are studio-owned and research only; on the Mac they never leave the machine. Recipe
  changes from the A100 run: batch 32 (was 64) and fp32 (bf16 autocast is CUDA-only here).
- **Anime files carry an `anime` prefix** (`models/shotcheck_anime_resnet50_*.pt`,
  `data/outputs/shotcheck_anime_*.json`), because `evaluate.py` globs `shotcheck_resnet50_*.pt` and
  would otherwise add anime models to the live-action tables.
- **Warm start keeps the live-action 5-class head** (same classes, same meaning). LRs per freeze
  mode are the live-action ones (features 1e-3, partial 1e-4, full 3e-5); then 3x below and above
  on the winning mode.
- **Black-bar trimming checked on anime first:** it changes 34 of 2,788 frames (1.2%), mostly real
  letterboxes, so the loader stays as it is.
- **Data look** (`shotcheck_anime_look.json`, sheet in `data/processed/anime/sheets/`): 4:3 frames
  are 25.5% of train; Claude's confident flag is lowest on FS (0.435), MS (0.445) and ECS (0.444),
  highest on CS (0.681). ECS mixes eye close-ups with object details (feet, a building wall); LS
  holds some frames with no readable character (a starfield, smoke).
- **Classical C grid extended and converged-only rule.** First grid (0.0003 to 0.1) peaked on its
  top edge (0.1, val macro-F1 0.3739), so it was extended to 1.0. C=1.0 led by 0.002 (0.3760) but
  its solver did not converge in 5,000 iterations (393 s). Rule: pick the best converged fit, ties
  to the smaller C. The curve is flat (0.350 to 0.376 over a 3,000x range of C), so the edge is not
  hiding a better model. Kept: C=0.3, val macro-F1 0.3742 (3-class 0.4932); naive val 0.1855
  (`shotcheck_anime_baselines.json`).
- **Zero-shot** (`shotcheck_anime_zeroshot.json`, anime val, n=452): the live-action ResNet (full,
  0.857 on its own test) gets macro-F1 0.3994 (3-class 0.6949). It calls 87 of 130 close-ups ECS
  and predicts ECS on 184 of 452 frames: flat-shaded anime faces read as closer than they are. With
  AdaBN (BatchNorm statistics recomputed on anime train images, no labels, no weight changes) it
  gets 0.5479 (3-class 0.7368), CS->ECS drops from 87 to 39. A large part of the shift is in the
  low-level image statistics.
- **Freeze sweep from the live-action checkpoint** (`shotcheck_anime_sweep.json`, val n=452): features
  0.6343 (epoch 4 of 7), partial 0.7362 (epoch 5 of 8), full 0.7584 (epoch 7 of 10). Full wins.
  Partial shows the overfitting signature: train loss 0.27 -> 0.13 after epoch 5 while val falls
  to 0.70. Full vs partial is 0.022, close to what one seed can move; the seed step measures that.
  Epochs on the Mac took 197 to 534 s in full mode (benchmark ~177 s of training per epoch); the
  slow ones line up with heavy swap use (19.4 of 20.5 GB), from other apps and from my own 16
  data-loader workers (next entry), not the GPU.
- **Run stalled and was restarted with 4 workers.** The first LR run (full, 1e-5) finished epoch 4
  (val 0.6898) at ~16:31 and then made no progress for 42 min: the process sat in uninterruptible
  page waits, swap reached 19.8 of 20.5 GB, Mac on battery. My change to keep the val loader's
  workers alive meant 16 worker processes with torch loaded (8 train + 8 val). I stopped the run
  (only my processes), reverted that change, set the anime workers to 4, and resumed; the driver
  skips finished steps and runs, so only the partial 1e-5 run was redone. Worker count changes which
  worker draws which augmentation, so runs are not bit-identical to an 8-worker run; MPS is not
  deterministic anyway and the seed step measures run-to-run noise.
- **Memory, second fix.** With 4 workers, epochs still swung from 150 s to 1,832 s. Footprints by
  `top`: my training process 11 GB (the val pass at batch 64 and training each keep cached GPU
  buffers), Docker Desktop's VM 7.1 GB plus 12 GB compressed. Docker is hers, so I asked rather than
  touched it. On my side, `train()` now empties the MPS cache after each val pass (Mac only, no
  effect on results). Applied at a run boundary: the 1e-5 run finished, the driver was stopped
  right after its result was saved, then resumed.
- **LR run at 1e-5** (full, from live-action): val 0.7374 at epoch 9 of 12, below 3e-5 (0.7584). It
  learns more slowly (0.6397 after epoch 1 vs 0.6892 at 3e-5) and peaks lower.
- **LR run at 9e-5**: val 0.7716 at epoch 8 of 11 (train loss 0.074), the best so far; with the
  cache fix every epoch took 114 to 118 s. It won, but 9e-5 is the top of the grid, the same edge
  problem as C. Rule added: if the best LR is the lowest or highest tried, one more 3x step that
  way, at most twice (`MAX_LR_EXTEND`, tested). The driver was stopped about a minute into the seed
  run (nothing of it saved), and the LR step was rerun; finished runs are reused, not retrained.
- **LR run at 2.7e-4**: val 0.7452 at epoch 6 of 9, swinging between 0.699 and 0.745 from epoch to
  epoch, the instability of too large a step on a pretrained backbone. 9e-5 is now inside the grid.
  **Selected model: full fine-tuning from the live-action checkpoint, LR 9e-5, val macro-F1 0.7716**
  (`shotcheck_anime_selection.json`, checkpoint `models/shotcheck_anime_resnet50_full_la_lr9e-05.pt`).
  LR curve on val: 1e-5 0.7374, 3e-5 0.7584, 9e-5 0.7716, 2.7e-4 0.7452.
- **Seed check** (`shotcheck_anime_seed.json`): the selected run with seed 1 gets 0.7562, seed 0
  0.7716, spread 0.0154. So 9e-5 vs 3e-5 (0.013 apart) is inside one seed's noise and should not be
  claimed as a real difference; full vs partial (0.035 with the selected run, 0.022 at the same LR)
  and every fine-tuned run vs zero-shot (0.18 or more) are well outside it.
- **Test, read once** (`shotcheck_anime_test_summary.json`; anime test 74 frames from 44
  franchises; blind columns on the 71 frames Shreya gave a class). Macro-F1 on 5 classes, then 3:
  naive 0.1276 / 0.2927; classical 0.2382 / 0.4053; zero-shot 0.2923 / 0.6352; zero-shot + AdaBN
  0.5026 / 0.6982; fine-tuned features 0.5405 / 0.6408, partial 0.5916 / 0.7454, full 3e-5
  0.6711 / 0.7868, **selected (full 9e-5) 0.7124 / 0.8309, accuracy 0.7432 / 0.8378**. Same order
  as on val. Against her blind labels the selected model gets 0.5691 (accuracy 0.6056); her own
  blind labels against the final labels get 0.6816 (accuracy 0.7042), the human reference.
  With 74 frames, gaps under ~0.1 between rows are not meaningful (inferred, binomial).
- **The Mac reproduces the A100.** The live-action model on the live-action test (n=514) on MPS:
  macro-F1 0.8574, accuracy 0.856, 3-class 0.9149, identical to the A100 run.
- **Anime fine-tuning costs live-action 0.135.** The selected anime model on the live-action test:
  0.7225 (3-class 0.8832) vs 0.8574 for the live-action model. Catastrophic forgetting, so the app
  keeps two graders and routes by mode.
- **Errors** (`shotcheck_anime_errors.json`, notes in `data/processed/anime/misprediction_notes.csv`):
  19 of 74 wrong; 16 are one class off, 2 two classes, 1 four (a frame she marked DROP). 4 errors
  match her blind label, 2 are frames she would drop, 7 disappear at 3 classes, 6 are ECS
  predictions. The 5 written up: effects overlay (135939), anime head proportions (272441),
  horizontal pose (26042), seated-figure label convention (258603), no readable subject (245691).
- **Experiment, live-action start** (val macro-F1 by train frames, nested stratified slices, same
  recipe as the selected run at LR 9e-5): 251 0.6973, 500 0.7232, 1,000 0.7565, 2,262 0.7716 (the
  selected run, reused). ImageNet start at 251: 0.6299. The ImageNet runs use full mode's grid LR
  (3e-5) as planned, not a tuned one; noted as a caveat for the comparison.
- **Weights download** (approved in the plan): torchvision `resnet50-11ad3fa6.pth` from
  download.pytorch.org, 102,540,417 bytes, sha256 prefix 11ad3fa6 matching the published name.
- **Paused on battery.** From ~22:30 the Mac was on battery with swap near full and epochs took 17
  to 28 min. A script of mine stops the chain at the next run boundary if still on battery and
  resumes the experiment step once on AC power; finished runs are reused.
  Paused 23:41 to 01:56; the experiment finished at 03:08 (`[experiment] finished in 4295 s`).
- **Experiment result** (`shotcheck_anime_experiment.json`, val n=452, full mode, 8 runs):

  | Train frames | Live-action start (9e-5) | ImageNet start (3e-5) | Gap |
  |---|---|---|---|
  | 251 | 0.6973 | 0.6299 | +0.067 |
  | 500 | 0.7232 | 0.7136 | +0.010 |
  | 1,000 | 0.7565 | 0.7307 | +0.026 |
  | 2,262 | 0.7716 | 0.7409 | +0.031 |

  The live-action start is ahead at every size. Only the 251-frame gap is clearly bigger than the
  seed noise (0.015, from one seed pair, so itself rough); the others are 1 to 2x it and do not
  shrink steadily, so they should be read as a small, consistent edge, not a measured curve. Part of
  the gap at larger n is the LR: at the same LR (3e-5) on all 2,262 frames the live-action start
  gets 0.7584 against 0.7409, a gap of 0.018. Claim for the paper: warm-starting from the
  live-action grader matters most when anime labels are scarce (+0.067 at 251 frames, about 11% of
  the train split) and gives a small edge after that.

## 2026-12-19: plan v2 adopted, first commit (Shreya: "use Shreya-Mendi with my github noreply email and continue the full product dev")

- **P0 done.** `docs/plan_v2_draft.md` is now `docs/plan.md`; the October plan is `docs/plan_v1.md`.
  The shotcheck status line and the no-commits risk line were updated; nothing else changed.
- **Commit identity**, this repo only: `Shreya-Mendi`, GitHub noreply address with her public user
  id (looked up from api.github.com). Global git config untouched.
- **Branches.** No commit on `main`: the root commit is on `develop` (the rule is never to commit
  straight to `main`; `main` gets created from a reviewed `develop` later). Everything except the 45
  anime-only files is on `develop`; those files are one commit on `feature/shotcheck-anime`. The two
  shared files with anime edits (`train_deep_learning.py`, `decisions.md`) are on `develop` as they
  are: the training code only gained generic options (domain prefix, warm start, AdaBN) and imports
  nothing anime-only. No remote exists, so nothing can be pushed.
- **Left out of git:** `data/outputs/figures/shotcheck_samples.jpg`, a contact sheet of unlicensed
  trailer frames. It stays on disk and is now in `.gitignore`, so it never lands in history if the
  repo goes public.

## 2026-12-19: P3 story stages built and test-run (Shreya: "yes go ahead with steps 0 to 5", "u can do paid calls too", "make the story picker with a little more options", "a story like the bao short film", "take ur picks and finish the test run")

- **Code** on `feature/story` (from `develop`), not committed yet: `scripts/story/claude.py` (one
  door to Claude: claude-opus-5-5, explicit effort, JSON-schema structured output, server-side
  refusal fallback, streaming, refusal and max_tokens raise, tokens and dollars per call),
  `interview.py`, `screenplay.py`, `shot_plan.py`, `make_story.py` (CLI, state in
  `stories/<slug>/state.json`), `tests/test_story.py` (14 tests, fake client, $0).
- **Story picker** (her ask for more options): mode, length (one scene or a ~3 min short), tone,
  genres (the writer's 19), audience, number of premises (2 to 6, default 4), `more` for a new batch
  that avoids earlier titles, and picking two premises to blend them, with a free note.
- **Efforts** (my picks, from the plan): interview and shot plan medium, screenplay high. Up to 3
  question rounds, each question with a suggested answer.
- **Shot plan writes the frozen eval story's schema**, plus `lines`, `duration_s`, `voice`, `mode`,
  `look`, `beats` and each scene's `fountain`, so `shot_list.load_story` reads it unchanged (tested).
  Code, not the model, decides: every dialogue line voiced in exactly one shot in script order, coarse
  from scale, INT/EXT and time from the heading, durations long enough to speak the lines (~2.5 words
  per second, inferred), and `recurring` (a character in 2+ shots).
- **Test run** (`data/outputs/story_round-one_run.json`, `stories/round-one/`): idea written by me in
  the spirit of Bao (a lonely parent re-raises a handmade child, then lets it go), anime mode, one
  scene, family / fantasy / drama, all ages. Bao looked up first (Wikipedia, NPR). Of 4 premises I
  skipped #1 on purpose (a mother whose dumpling comes alive is Bao itself) and picked #2 "The Last
  Row of Stitches" (a father's knitted doll tethered by yarn; two characters, one room). Took the
  suggested answers to the one question round. Result: scene valid with no repair, card fidelity
  speakers 1.0, heading and length match, **copy rate 0.000 against the 3 examples and against all
  65,045 acclaimed train scenes** (9,719,616 unique 8-gram hashes, cached in
  `data/processed/writer/ngram8_acclaimed_train.npy`).
- **Two fixes after reading the first shot plan** (kept as `stories/round-one/story_plan_v1.json`):
  beats packed a montage into one still (41 words, bow + sock + hide and seek), so the prompt now
  asks for one moment per shot and the range is 6 to 12; and `recurring` came back false for every
  character (Claude read it per scene), so code now sets it from the shots. Replan: 12 shots, 47 s,
  beats 6 to 16 words, Tetsuo and Ami recurring.
- **Cost:** $0.3036 over 7 calls (pitch $0.083, questions $0.028, card $0.061, scene $0.024, two shot
  plans $0.108), 115 s of calls for the first 6.
- **Open craft note for Shreya:** the replanned scene has no shot of the snip itself (scissors raised,
  then the window opens), so the climax happens between cuts.

## 2026-12-19: P4 reference index built and queried (Shreya: "yes commit it and go on with P4", "yes and connected too")

- **What it is.** Content-based image retrieval over trailer frames, used for structure only: each
  planned shot gets one real frame whose pose and depth become the ControlNet inputs in P5. Trailer
  pixels never reach generation, the app or anything public.
- **Index** (`data/outputs/reference_index.json`, files in git-ignored `data/processed/reference/`,
  134 MB): 2,813 frames (train 2,315 + val 498, the middle frame of each shot, 664 films); test (514)
  is never indexed, so the shotcheck test split stays clean. Built on the Mac in 1,950.5 s (frames
  81.1, people 878.9, depth 653.6, CLIP 336.9). Weight sha256s are in the results JSON.
- **Models, all zero-shot:** CLIP ViT-L/14 (the same model as the stills grader) for text-to-image
  ranking; Depth-Anything-V2-Small (near is bright); DWPose (YOLOX-L detector + dw-ll_ucoco_384,
  133 whole-body keypoints mapped to OpenPose order). Licenses: Depth-Anything-V2-Small and DWPose
  Apache-2.0, onnxruntime MIT; the CLIP Hugging Face card states no license, the openai/CLIP GitHub
  repo is MIT.
- **Letterbox crop:** 43.9% of index frames are cropped top and bottom, 3.0% at the sides. A first
  rule (per-frame minimum of opposite bars) cut into night scenes, so each frame's crop is capped at
  its film's median bar over all train and val frames.
- **Person detection on CPU, not CoreML:** on a 100-frame probe CoreML was 0.065 s/frame against
  0.296 on CPU and agreed on 99 of 100 counts, but CPU onnxruntime is the reproducible path, and the
  full pass took 879 s.
- **Main people rule:** a box counts when it is at least 0.5 times the tallest box, so extras in the
  background do not count as characters. Frames with any person: LS 0.28, FS 0.85, MS 0.99, CS 0.97,
  ECS 0.80; median tallest box height rises from LS 0.00 to ECS 0.98. Buckets 0 / 1 / 2 / 3+, with 0
  and 1 merged at ECS (a face filling the frame is often missed); fallback exact, then +-1, then any.
- **`people_in_frame` added to the shot plan** (P3 schema) so retrieval filters on the planned count;
  the round-one replan that added it cost $0.0745 (estimate was ~$0.05). Shot plans without it fall
  back to the number of characters.
- **Three retrieval fixes after reading the first contact sheets:** (1) a title plus full name
  ("Inspector Mara Okafor") left the title in the query, so that alias is matched first; (2) the
  same frame topped three round-one medium shots, so a frame now goes to one shot only, in story
  order (eval 6 of 50 and round-one 3 of 12 shots took a later candidate); (3) frames with mean gray
  under 15 stay out of the pool unless nothing else matches: below 15 the detector finds a person in
  83.8% of CS and MS frames, against 97 to 99% in every brighter bin (n=1,241). The filter changed
  1 of 62 top picks.
- **Results** (`data/outputs/reference_eval_queries.json`, `reference_round-one_queries.json`): eval
  50 of 50 shots and round-one 12 of 12 found an exact size and people match; median top-1 CLIP
  similarity 0.211 and 0.210; top-1 frames from 46 and 11 different films; median pool 220 frames.
- **Known weak references, for the mispredictions list:** eval S02_05 (CS) and S01_02 (MS) are dark
  frames just above the cutoff with almost no pose; S02_01 (LS) is an exterior for an interior beat,
  since LS frames are mostly exteriors; round-one S01_10 (FS, people 0) is an out-of-focus surface.
- **Installs for the parallel build:** edge-tts 7.4.2, fastapi 0.168.3, uvicorn 0.58.0, playwright
  1.66.1 with Chromium (593 MB in `~/Library/Caches/ms-playwright`; estimate was ~150 to 200 MB).

## 2026-12-19: P7 tooling: voice, music and edit, proven on a round-one animatic (Shreya's go for the parallel build)

- **Code** on `feature/edit` (from `feature/reference`): `scripts/film/` with `timeline.py` (one frame
  clock for cards, shots and lines), `voice.py` (edge-tts per character, macOS `say` offline, cache,
  measured spoken length), `music.py` (the SCAI film's numpy synth ported into
  `score(seconds, mood, bpm, sections, hooks)`, plus ducking), `reel.py` + `reel.html` (opening and
  closing cards in the SCAI reel look, Playwright + Chromium, ffmpeg), `edit.py` (the cut and the mix,
  H.264 + AAC; CLI for a folder of clips or stills), `animatic.py`. Tests: `tests/test_film.py`, fakes
  only, no network.
- **Voice list check** (`data/outputs/film_voice_check.json`, `edge-tts --list-voices` on 2026-12-19:
  309 voices, 44 English): 5 of the 20 names in `interview.VOICES` are no longer served:
  en-GB-SoniaNeural, en-GB-LibbyNeural, en-GB-RyanNeural, en-GB-ThomasNeural, en-AU-WilliamNeural.
  Replaced in the list by en-GB-HollieNeural, en-US-AvaNeural, en-GB-OliverNeural, en-US-AndrewNeural,
  en-AU-WilliamMultilingualNeural (no second live en-GB voice of either gender exists, so two slots
  went to US voices). `voice.RETIRED_VOICES` maps the old names to the nearest live voice so a story
  written earlier still plays. Round-one's three voices (Roger, Ana, Eric) are all live. Reader's
  `tts.py` narrator (en-GB-RyanNeural) is one of the retired five (inferred: Reader now falls back to
  `say`; not tested, Reader is outside this project).
- **Measured, not estimated, line lengths.** edge-tts pads each file with 1.0 to 1.4 s of silence on round-one, so
  the spoken length is measured on the audio (10 ms frames within 35 dB of the loudest). Round-one
  (`data/outputs/film_round-one_animatic.json`): 6 lines, 7.47 s spoken, 2.28 words per spoken second
  against the shot plan's ~2.5. Largest miss: "Don't. Absolutely not." 2.21 s spoken against a 1.2 s
  estimate (the pause between the sentences); it still ends 1.49 s before its shot does. **No line
  runs past its shot.** A line that would is kept going over the next shot (an L-cut) and listed as an
  overrun; two lines never overlap.
- **Line placement:** 0.3 s after the shot's first frame (the cut lands before the voice), 0.3 s
  between lines in one shot, both inside the shot plan's 0.6 s per line pause budget.
- **Levels and ducking (my picks, documented in `music.py` and `voice.py`):** each line to -20 dBFS
  active speech level (pauses left out, after P.56; plain RMS read the two lines with a pause 2.05 and
  2.17 dB low), peaks caught by a 5 ms lookahead limiter at -2 dBFS. Music bed 4 dB under a line
  (-24.0 dBFS RMS under the shots), louder under the cards (SCAI levels 0.9 cards, 0.55 story). Duck:
  10 dB, offline sidechain keyed by the voice track, gate -45 dBFS, 150 ms lookahead, 50 ms attack,
  400 ms release, 300 ms hold. Achieved on round-one: -9.92 dB under speech, mix peak -1.62 dBFS, no
  trim.
- **Transitions:** hard cuts inside a scene; a 0.5 s dissolve in and out of the reel cards; inside a
  scene a dissolve only where the story says time passes. For round-one I put dissolves into S01_05
  and S01_06, the two montage moments (the screenplay's raising-Ami montage); everything else cuts.
  Overridable per shot (`transition_in`) or by `--dissolve`.
- **Clip conform rule** for when the animate stage delivers clips: longer than the shot, trim the end;
  up to 1.25x shorter, slow it down; shorter than that, play it and hold the last frame. Logged per
  shot.
- **Animatic** (`data/outputs/media/round-one_animatic.mp4`, git-ignored): 54.0 s (4.5 s open, 45.5 s
  of scene, 5.0 s close; four 0.5 s dissolves overlap, two at the cards and two in the montage), 1,296 frames at 24 fps, 1280x720,
  H.264 + AAC 48 kHz stereo. Pictures: the depth map of each shot's top-1 reference from
  `stories/round-one/references.json` (12 of 12 found; sha256 in the results JSON), Ken Burns per
  camera_move, slate with shot id, size, move and beat. Depth maps are derived structure, never trailer
  pixels. Credits on the closing card say what is a placeholder.
- **Not done here:** no `setup.py` stage entry (the film stage has no models to train); P7's two
  finished scenes wait for P5 stills and P6 clips.

## 2026-12-19: animate stage built for one A100 session (P6 code; Shreya approved the build)

Branch `feature/animate`. Nothing ran on a GPU yet; every number below is from the HF API, a model
card or diffusers source read on 2026-12-19, or is marked inferred.

- **Lineup in code** (`scripts/animate/models.py`, `LINEUP`): `ltx25-22b-distilled`
  (`Lightricks/LTX-2.5-Diffusers`, `LTX2ImageToVideoPipeline`, 8 distilled sigmas, guidance 1, 960x544,
  8k+1 frames, 24 fps), `wan21-vace-14b` (`WanVACEPipeline`, keyframe + grey frames + mask as in
  diffusers PR #11582, UniPC flow_shift 3.0, 30 steps, guidance 5, 832x480, 4k+1, 16 fps) and
  `hunyuan15-i2v-480p-distilled` (`HunyuanVideo15ImageToVideoPipeline`, 12 steps, size from the
  image, 4k+1, 24 fps). Classes checked against diffusers main 0a0bdb3. The October entries stay in
  `VIDEO_MODELS`, marked retired, so older code and results still resolve.
- **Download sizes** (`data/outputs/animate_model_files.json`, HF API file list, only the folders the
  pipeline loads): LTX-2.5 **70.1 GB** of a 174.4 GB repo, Wan VACE **75.1 GB**, Hunyuan 480p I2V
  step-distilled **34.6 GB**. LTX is an upper bound: the repo holds two transformer shard sets (37.98
  and 37.99 GB) and two connector sets, and its shard index answers 403 until the license gate is
  accepted, so the code downloads the set the index names and refuses to guess.
- **Hunyuan variant:** the step-distilled 480p I2V (bf16 transformer 16.7 GB, 12 steps) over the base
  480p I2V (fp32 transformer 33.3 GB, 54.2 GB repo). Cheaper to fetch and to run; the trade is that
  distillation may soften motion (inferred), which the camera grader would show.
- **LTX settings:** single stage, distilled, no prompt enhancer (its weights are not fetched). The 7
  LTX camera LoRAs are trained on LTX-2 (19B), not 2.5, so **all three models get the camera move by
  prompt only**. Keyframe-only conditioning for all three (VACE reference images and LTX Ingredients
  are later options).
- **Layout-To-Render is out of scope for this bake-off** (resolves the Open item). From its card it
  is a video-to-video IC-LoRA that needs a 3D layout clip (Blender or Unreal playblast), sizes
  divisible by 64 and a two-stage pass in `ltx_pipelines` or ComfyUI. That is a new input type and a
  new runtime, not a tier of image-to-video.
- **Fit on a 40 GB A100 (inferred from file sizes, the probe measures it):** LTX transformer ~38 GB in
  bf16 fills the card, so it starts with sequential CPU offload; Wan transformer ~31.6 GB bf16 (63.3 GB
  fp32 files) starts with model offload; Hunyuan 16.7 GB starts with model offload. Each falls back
  to the next plan on CUDA OOM. Risk: sequential offload keeps ~70 GB of LTX weights in CPU RAM against
  ~83 GB on a High-RAM Colab (inferred).
- **Timing probe first** (`timing_probe.py`): one clip per model on shot S02_01 (LS, dolly right,
  one character), seconds per clip, peak VRAM, frames, size. A `.started` marker stops a runtime crash
  from looping. **Pick rule:** the 2 fastest models (seconds per second of video) that finished and
  peaked under 40 GB; ties by lineup order.
- **Reduced bake-off shots** (`bakeoff.pick_reduced_shots`): 10 of the 20 `video_subset` shots, 2 per
  shot scale, greedy on the rarest graded move, then shots with a character, then file order:
  S01_04, S02_01, S02_02, S02_03, S03_04, S04_02, S04_04, S07_01, S07_02, S07_03. All 7 graded move
  classes, 8 of 10 with a character. 2 models x 2 modes x 10 shots = 40 clips.
- **Clip length** (`clip_length.py`): the shot's `duration_s`, at least 3 s, rounded up to the model's
  frame rule and capped at its maximum (LTX 241, Wan 81, Hunyuan 121 frames). The eval set has no
  durations, so every bake-off clip is the 3 s minimum (LTX 73, Wan 49, Hunyuan 73 frames).
- **Metrics** (`evaluate_bakeoff.py`): camera grader accuracy and macro-F1, SSIM between frames and
  SSIM resampled to 8 fps (so 16 and 24 fps clips are compared on one time grid), character identity
  (YOLOX-L person crop + CLIP ViT-L/14, mean cosine to the first frame x 100, `identity.py`), seconds per
  clip and per video second. **Winner per mode:** camera accuracy, then identity, then speed.
- **Tiers on the winner:** Ken Burns and flow interpolation on the same shots, at the winner's fps,
  size and frame counts; the deep learning tier reuses the winner's bake-off clips. `tiers_table`
  refuses to build if any tier misses a clip, so n is equal by construction.
- **Input contract** (`keyframes.py`): `<keyframes>/<mode>/<shot_id>.png` (jpg and webp accepted) plus
  the story JSON. The CPU smoke run makes placeholder keyframes (noise, a head and a body per person);
  the probe may also use one if the real keyframe is missing (diffusion cost does not depend on the
  picture), and the record says `keyframe_source: placeholder`.
- **Storage:** no Google Drive. `colab_animate.run_animate` pushes each step to the private HF repo
  (`runs/a100/animate/`): result JSONs, the probe, H.264 clips (libx264 CRF 18) and misprediction
  strips. Weights are never pushed; trailer and anime frames are never read.

## 2026-12-19: the app, first build (P9 code; Shreya approved the parallel build: "paralellize the other stages that are not done yet and conitinue")

- **Names.** The server code is `scripts/producer/` (the desk takes each request, `fallbacks`,
  `framing`, `references`, `screening`, `plain_words`, `rehearsal`) and the front end is `studio/`, a
  hand-written page with no build step. `main.py` only wires routes to the desk. FastAPI and uvicorn
  were already in the venv, so nothing was installed; both are now in `requirements.txt`.
- **Three Claude modes.** Connected when `ANTHROPIC_API_KEY` is set (real client, run JSON written
  through `make_story.save`). Offline without it: every Claude step says so in words and offers the
  fallback from the plan (paste your own script, plan the shots by rules). Rehearsal
  (`STEVEN_REHEARSAL=1`): a FakeClient that answers every schema with canned text at $0.00 and writes
  no run JSON, so trying the screens never touches `data/outputs/`.
- **Plan by rules.** The fallback shot plan is one long establishing shot, then one shot per line
  of dialogue (medium the first time a speaker talks, close-up after), voice-over riding on the
  shot before, and a closing medium shot if action follows the last line. It goes through the same
  `check_shots` and `finish_shots` as Claude's plan. Pasted scripts get a card built by the rules
  scene card; time of day uses `heading_time_of_day`, with CONTINUOUS and LATER carrying the last one.
  Copy rate against example scenes is left empty for pasted scenes (there were none).
- **Framing check.** Runs the two shot-size graders on CPU when asked, caches the probabilities in
  `stories/<slug>/framing.json` keyed by still file size and mtime, and shows only words. Cut-off for
  "the check is not sure": top probability under 0.6 (my pick, not tuned). Track record sentences read
  the logged test JSONs. The anime test summary lives only on `feature/shotcheck-anime` (fbec582); I
  did not merge that branch, so until it lands the anime track record line is hidden. Both
  checkpoints load through `train_deep_learning.load_checkpoint`, the same loader on both branches.
- **References.** Shown as the depth map or a pose drawing (`contact_sheet.pose_image`), never the
  trailer frame. The app reads `stories/<slug>/references.json` and the query JSON for candidate
  counts.
- **Media lookup.** Stills and clips: `stories/<slug>/{stills,clips}/<shot_id>.*`, then
  `data/outputs/media/<slug>/{stills,clips}/`. Films: `data/outputs/media/<slug>*.mp4`, ranked
  finished film, scene, animatic. This is my guess at the convention; the stills and animate stages
  may write elsewhere, and then `scripts/producer/screening.py` is the one place to change.
- **Wikidata guard.** `screenplay.scene_index` calls `fetch_genres`, which goes to Wikidata when
  `data/raw/wikidata/genres.csv` is missing (relative to the working directory). The desk checks for
  that file first and refuses the write step in words instead of fetching.
- **Tables.** `make_figures.py` now writes story cost and scene tables from
  `story_<slug>_run.json`, and reference tables from `reference_index.json` and
  `reference_*_queries.json`, skipping any that are missing.

## 2026-12-19: P5 stills code, ready for one A100 session (approved build; storage rule: "no Google Drive anywhere", push to her private Hugging Face repo)

Built on `feature/stills` (merged `feature/shotcheck-anime` first for the anime grader). Not run on a
GPU yet: every number below marked inferred is arithmetic, not a measurement.

- **Lineup** (`scripts/stills/models.py`, read from the Hugging Face API and model cards 2026-12-19,
  revisions pinned): live-action Qwen-Image-2.1 + alibaba-pai Fun ControlNet Union (40.7 GB),
  Z-Image-Turbo + Fun ControlNet Union 2.1, file `...-2602-8steps` (39.6 GB), SDXL base fp16 +
  fp16-fix VAE + xinsir ControlNet Union (9.8 GB); anime the same two plus Animagine XL 4.0 + xinsir
  (9.5 GB). FLUX.2 klein dropped. Licenses: Qwen Research License for both Qwen files (not
  commercial), Apache-2.0 for Z-Image and xinsir, Open RAIL++-M for SDXL and Animagine. The Fun
  ControlNets load through VideoX-Fun (pinned commit ad03d88, 2026-12-16), as their cards say;
  xinsir through diffusers 0.43.0's union pipeline.
- **One output size for all, 1344 x 768** (divisible by 32 for Qwen-Image's latent grid, 1.75:1), so
  one set of control images serves every candidate.
- **Control images** (`scripts/stills/structure.py`). Keep the reference's full height (shot size
  lives on the vertical axis); crop the sides of wider references around the main people (98.6% of
  the 2,813 index pictures are wider than 1.75:1, measured from `index.parquet`), pad narrower ones
  (1.35%). Pose draws main people only, drops points outside the frame or within 2% of its edge,
  drops hips and below on ECS and CS (DWPose invents them), and drops a person left with under 3
  body points (an arm at the edge after the crop, seen on S05_02). Real build from the finished
  index: 50 eval shots in under 2 s (1.8 s measured), drawn people equal planned people on 46 of 50,
  15 shots with no pose (verified, `structure.json`).
- **Bake-off setting:** cinematic prompt + reference **depth** at each card's strength (Qwen 1.0,
  Z 0.90, xinsir 1.0). Depth, because every shot has one while pose is empty on 15 of 50. Deviation
  from the plan's "middle-tier setting": no character reference image in the bake-off, because the
  two Fun ControlNet pipelines cannot take one (VideoX-Fun's own comment) and the sheets that make it
  come from the winner.
- **Graders.** Shot size by our ResNet-50s (live-action at 5 classes, anime at 3 by summing softmax
  probabilities, never relabeling the top class); both checkpoints load with 5-row heads matching
  their class lists (checked on CPU, sha256 36c00156... and 9dc18d3d...). Pose agreement is PCK@0.2
  of the reference person's box, body points only, people matched one to one (Hungarian), unmatched
  reference people score 0, shots with no drawn pose left out, invented people counted apart.
  Character identity on person crops of single-character shots, as the plan says.
- **Pick rule:** prompt-match floor = 90% of the best mean CLIPScore (relative, inferred: there is no
  published absolute bar); then highest shot-size match; a tie is one shot or less; ties go to speed
  in the bake-off and to character identity among tiers.
- **Experiment in two stages** (6 arms, not a 10-arm grid): text / pose / depth / both at 0.75, then
  the best structure at 0.5 and 1.0. "Both" is native for xinsir and a pose-over-depth composite for
  the one-image Fun ControlNets, which is off their training data; the experiment measures it.
- **Tiers:** naive = beat text, no control; middle = bake-off recipe + character reference
  (IP-Adapter Plus for SDXL models; text only for Qwen and Z, where middle equals the bake-off and is
  copied, not redrawn); deep = middle + one LoRA per recurring character (diffusers DreamBooth
  scripts at v0.43.0, rank 16, alpha 16, lr 1e-4, 500 steps, 1024 px; rank 16 is our pick over the
  README's 4, inferred) on 3 views cut from the most self-consistent of 4 sheets the winner draws.
- **Storage.** No Drive. Every step pushes to `ShreyaMendi/almighty-steven-runs` (private) through
  HubStore: result JSONs, stills, grades, and the LoRAs right after training (needed to resume, and
  CLAUDE.md says checkpoints leave Colab at once). Base weights and frames are never pushed. Control
  images ride in the code zip with the two shotcheck checkpoints (94 MB each).
- **Time (inferred):** ~5 h if Z-Image or an SDXL model wins both modes, ~12 h if Qwen-Image wins both
  (its ~30 to 35 s per image makes the 300-image experiment ~2.7 h per mode). Every part resumes.
- **Not built:** the ~100 hand-labeled stills per mode for checking the grader on generated images.

## 2026-12-19: first film stills, round-one with one model (Shreya, via the coordinator: a real film of round-one tonight, before the bake-off)

- **`scripts/stills/story_stills.py`, `run_story_stills(STORE)`.** Animagine XL 4.0 + xinsir ControlNet
  Union **ProMax** (the coordinator named ProMax; it is xinsir's newer union file in the same repo, so
  both SDXL candidates now use it), anime, 4 seeds per shot, 12 shots, 48 stills. Seed 0 of a shot is the
  bake-off's seed for that shot.
- **Size stays 1344 x 768 (7:4), not exact 16:9.** It is the Animagine card's listed size closest to 16:9
  and the control images are built at it; 16:9 is 1.778 vs 1.75, so a center crop of 6 px top and bottom
  gives exact 16:9 (1344 x 756) if the film step needs it.
- **Control:** depth on every shot; pose added when the reference has a drawn person and the shot has a
  human character. The doll's own tags say "no humans", so the two doll-only shots get depth only. On
  the real build that is 6 shots depth + pose, 6 depth only (verified from `structure.json`).
- **Prompts, two fixes found while checking tonight's prompts.** (1) Every round-one Animagine prompt
  is 122 to 179 CLIP tokens (counted with the CLIP ViT-L/14 tokenizer); diffusers cuts at 77, which
  dropped the action, setting, light and quality tags. The SDXL renderer now encodes prompts in
  comma-split chunks of at most 75 tokens and joins them (the lpw method the Animagine card uses);
  every chunk fits, and the shot size is in the first chunk on all 12 shots. (2) The doll was tagged
  "1girl" (from her gender), which asks Animagine for a human girl; count tags now count humans only,
  and each character's tags go in word for word the same in every shot.
- **Pick:** framing match first (anime shotcheck ResNet-50, 3 classes), then CLIPScore against the beat;
  if no seed matches, best CLIPScore and `framing_matched: false`. The anime checkpoint is pulled from
  the store when the zip lacks it and must match sha256 9dc18d3d... (computed on the Mac).
- **Store:** `runs/a100/round-one/stills/` (done markers, log, `artifacts/<repo path>`); tested twice on a
  CPU with a fake renderer, the second time from a fresh runtime (every step skipped, files restored).

## 2026-12-19: round-one shoot and recut, one model per step (Shreya: "Keep the plan, shrink the GPU work... lets do this and see if it's good, and then we can improve", "lets do chatter box and the audio effects are akso the worst", "yes build it and run the a100, cap too. i like the emtional soud")

Why: the animatic (depth-map placeholders under Ken Burns, edge-tts voices, code music) was a timing check,
not a film. This turns round-one into real footage and sound in one A100 session, one model per step and no
bake-off, then recuts it on the Mac. The bake-offs stay in the plan for after.

- **Code.** `scripts/shoot/` (call sheet, sound models, Colab driver), `notebooks/shoot_round_one.ipynb`,
  `scripts/film/expressive_voice.py` (+ its runner), and in `scripts/film/edit.py` a music-file bed and
  per-shot effects. With neither given, `edit.py` makes the same film as before (its 28 tests unchanged).
- **One diffusers for image and video.** 0.43.0 (PyPI, 2026-11-12) has both
  `pipeline_controlnet_union_sd_xl.py` and `hunyuan_video1_5/pipeline_hunyuan_video1_5_image2video.py`
  (checked in the v0.43.0 source tree), so the stills pin serves the video step too.
- **Video prompts.** The beat with every character name swapped for the character's tag noun (the same
  `find_reference.query_text` the retrieval uses; a video model has never heard of "Tetsuo"), then the shot's
  lighting and the first clause of the story's look; the camera-move and style sentences come from
  `animate.bakeoff.video_prompt`, so the shoot and the bake-off prompt the same way.
- **Budget guard.** Colab's hourly rate is typed in from Runtime -> View resources; minutes already connected
  come from the VM's uptime. Before each step the driver projects its cost and raises `BudgetStop` instead
  of starting a step that would cross the cap (40 units, Shreya). The speed test times one real clip and
  projects the other 11 (+10% for loading). Step minutes before anything is measured are guesses (inferred):
  stills 25, effects 25, music 15.
- **The video model loads once.** The speed test and the clips step share one loaded generator; it is
  released and its Hugging Face cache deleted before the sound models run.
- **Sound effects: HunyuanVideo-Foley xxl** (tencent-hunyuan-community, not gated), code pinned to commit
  df7b005 (main on 2026-12-19). Video-to-audio: it watches the clip (SigLIP2 features, Synchformer for sync)
  and reads a text hint (CLAP). Run as its own `infer.py` over a CSV. Its help text says the columns are
  `video, text`, but at that commit the code reads `row['video']` and `row['prompt']`, so the CSV is
  `index, video, prompt` (a test pins this). The negative prompt adds speech, talking, voices, singing and
  music to its default "noisy, harsh", because voices and score are separate tracks. Steps 50 and guidance
  4.5 are `infer.py`'s defaults. It also downloads `google/siglip2-base-patch16-512` and
  `laion/larger_clap_general` at load.
- **Music: ACE-Step v1 3.5B** (Apache-2.0), package pinned to commit 2571b81. `"[instrumental]"` as the
  lyrics makes an instrumental (its UI help text). Tags fixed for now: film score, solo piano, soft strings,
  warm, gentle, bittersweet, slow tempo, 68 bpm. Three seeds, because its card calls results seed-sensitive;
  Shreya picks one by ear. Length = cards + shots = 4.5 + 46.5 + 5.0 = 56.0 s. Steps 60 and guidance 15
  are the pipeline's defaults.
- **Sound models get their own venvs** (made with `uv`), because Foley pins a SigLIP-2 build of
  transformers 4.49 and ACE-Step pins 4.50.0. Each venv's torch is pinned to the Colab host's own build and
  CUDA index, so no newer CUDA build meets an older driver.
- **The mix.** A music file is cut or padded (never looped) to the film, louder under the cards than under
  the story by the same card_level / scene_level (0.9 / 0.55) the code score uses, then levelled and ducked
  exactly like the code score. Effects sit under their own shot, cut to it, at -30 dBFS RMS (lines are at
  -20), boost capped at +6 dB so near-silent room tone is not pumped up, and dip under a line by half the
  music's duck in dB. The -30 and the half duck are my assumptions; tune by ear. Effects are not
  time-stretched when a clip is retimed; Hunyuan clips are planned at least as long as the shot (frames
  4k+1), so they trim, and trimming keeps sync.
- **Voices: Chatterbox take B** (exaggeration 0.8, cfg_weight 0.3, Shreya by ear). All lines in one
  subprocess in `.venv-voice` (the model loads once). Each line is seeded on its own (seed 0), so the film's
  lines are not bit-identical to the takes she heard (those used one seed for the whole sequence). Each
  character's reference clip is their edge voice reading a neutral sentence, so no real person's voice is
  cloned. Perth watermark left on. If Chatterbox fails, each line falls back to edge-tts, then `say`.
- **Merged feature/stills (2fc44ef) into feature/round-one-film.** Conflicts in `docs/decisions.md` and
  `scripts/colab_bundle.py`, both resolved by keeping both sides. Round-one control images built in the main
  checkout: 12 shots, 6 with a drawn pose (`structure.json`).
- **Known risk, kept for v1.** S01_01's reference (P4) is an outdoor night shot with a walking figure, and the
  story shot is an interior tatami room with a seated man knitting. Depth control runs at 1.0 for every
  step, so this still may take an outdoor layout. Fixes for v2: a better reference, or end the control
  early (`control_guidance_end`) so the prompt sets the content.
- **Stills are 1344x768 (7:4)**, the Animagine size nearest 16:9; HunyuanVideo-1.5 takes its output aspect
  from the image, and the edit scales and crops to 1280x720.

## 2026-12-20: the shoot runs on any GPU with 40 GB or more (Shreya: "yes go with the G4, commit and upload")

- **Why.** Colab would not give an A100. In her Chrome the runtime request (`CreateAssignment`) came back
  HTTP 503 after 180 s, and Colab did not retry. No session was made, so nothing was billed (73.14 units left).
  Reading the 503 as "no A100 free for pay-as-you-go right now" is inferred. The built-in browser showed
  the same hang three times before that.
- **What Colab offers her (Change runtime type, 2026-12-20):** G4, A100, L4, T4, two TPUs; H100 greyed out
  (needs AI Ultra). G4 being an RTX PRO 6000 with ~96 GB is inferred; the setup cell prints the real
  name and memory before anything runs.
- **Change.** New `colab_session.require_gpu(min_gb=40)` checks memory, not the card name. Only the shoot
  notebook uses it. The training notebooks keep `require_a100()`, so their timings stay comparable. The
  video model keeps its first memory plan (model CPU offload), which runs on any card this size; using the
  extra memory on a G4 is a later speed-up, not part of this change.
- **Risk.** G4 is a newer card generation than the pinned sound repos were built on. The budget cap, the
  one-clip speed test and the per-step resume limit what a failure costs.
- **Retries, same night (Chrome):** G4 three times and A100 twice, each HTTP 503 after 180 s. A CPU runtime
  connected in 3 s and was deleted, so the account and notebook work and the big GPUs were simply not
  available. Nothing was billed. Retries stopped at 06:34 UTC.
- **Second night, 2026-12-20 ~23:00 EST (Shreya: "yes delete the L4 and try the A100").** The notebook's runtime
  was an L4 (22.5 GB GPU, ~2.73 units/h), idle and disconnected; I said the shoot needs 40 GB (wrong, see 2026-12-23), so it was deleted
  (73.14 -> 70.98 units since the night before). Two A100 requests: the first allocated ~7.5 min and ended with
  no runtime; the second ~11 min, then Colab connected a T4 on its own ("The selected GPU type was not
  available"). The T4 was deleted within a minute. Colab also switched the notebook's runtime type to T4, so a
  plain Connect now asks for a T4.

## 2026-12-23: the shoot runs on an L4 (Shreya: "yes make the changes and start the L4 run")

- **Correction.** The 40 GB floor was mine, set while planning for an A100, not a need of the models. The
  L4 deleted on 2026-12-20 could probably have been used. What the model pages say: HunyuanVideo-1.5 14 GB
  minimum with offloading; HunyuanVideo-Foley xxl 20 GB, or 12 GB with `--enable_offload`; ACE-Step 8 GB with
  offloading. Stills (SDXL + union ControlNet) ~10 GB is inferred. None of it measured on an L4 yet.
- **Change.** Floor 40 -> 22 GB (`require_gpu`), which still refuses the T4 Colab falls back to. The speed test
  tries the video model's memory plans in order (model offload, then sequential) and the clips step keeps
  the one that worked; before this the shoot only ever tried the first. Sound effects offload on cards under
  30 GB (my cut-off). Offloading changes speed, not the model or its weights.
- **Pause.** `stop_after="speed_test"` ends the run after the stills and one clip, both saved to the store, so
  Shreya can look before the other 11. The first clip used to be saved only with the rest.
- **Cap.** 40 units for the whole shoot: a second runtime passes the first one's units as `spent_before`.
- **Alternatives checked.** GCP free trial excludes GPUs and all four of her billing accounts are closed. Modal
  gives $30 of credit a month (A100 40 GB $0.000608/s on its pricing page, so at most ~13.7 h); kept for the
  video bake-off, whose other two models do not fit an L4 without streaming their weights.

## 2026-12-24: the shoot runs on Kaggle's two free T4s (Shreya: "no i dont wantto use money", "we already have access to kaggle now", "yes make the changes and run it on kaggle")

- **Why Kaggle.** No spending on GPUs (hers), and Colab kept falling back to a T4 or to nothing. Kaggle gives 30
  GPU hours a week, shared with another project of hers. Measured 2026-12-24 in a one-minute check: 2x T4 at 15,360 MiB,
  31 GB of RAM, 4 CPUs, 20 GB in /kaggle/working and terabytes free outside it, internet on.
- **My 22 GB floor was too strict** for the stills, sound and music. For the video model one T4 really is too small:
  transformer 16.7 GB, text encoder 14.1 GB. CPU offload is no way out either, 34.6 GB of weights against 31 GB of RAM.
- **Model parallelism instead of 8-bit** (`scripts/animate/two_small_gpus.py`, plan `two_gpus`). The prompts are encoded
  first and the text encoder dropped, then the 54 transformer blocks are split 23 + 31 over the two cards, then the
  first card's blocks move to CPU memory while the VAE decodes. The cards take turns, so this buys memory, not
  speed. I had proposed 8-bit; the split keeps the full weights and needs no quantization library.
- **fp16 instead of bf16.** Read in PyTorch 2.11's `sdp_utils.cpp`: on cards older than Ampere the memory-efficient
  attention takes only fp16 and fp32, so bf16 would fall back to attention whose memory grows with tokens squared.
  Tencent's pipeline runs the VAE and encoders in fp16 and the transformer in bf16; ComfyUI lists fp16 first for
  this model. fp16 can overflow, so every denoising step is checked and stops at the first NaN or infinity.
- **Attention without the padding mask.** The stock attention builds a tokens x tokens mask to hide padded text; at
  ~50,000 tokens (a 5 s clip) that is ~2.5 GB a copy. `AttendRealTokens` leaves the padded tokens out instead. Same
  numbers for every real token: checked on the Mac against a masked attention written out in the test. The check
  against the real diffusers class (tiny random model) needs diffusers, so it first runs on Kaggle.
- **Decoding** tries 256, 192, then 128 px tiles, moving on only when memory runs out. Smaller tiles can show seams.
- **Stills:** SDXL's parts take turns on a card under 20 GB (model CPU offload); same pictures, a little slower.
- **Budget.** Same guard, counted in GPU hours: 10 for the whole shoot, 3 h hard stop on the test run. Estimate ~2 h for
  the test, ~5 to 8 h in all (inferred, no T4 timing published). The test clip is S01_01, one of the two 5 s shots,
  so it is the worst case for memory and the slowest.
- **Running it.** `notebooks/shoot_round_one_kaggle.ipynb` is one cell: fetch the zip, run
  `scripts/shoot/kaggle_shoot.py`, which runs the tests on the real cards before any model loads. The token is a
  fine-grained one that reaches only the private results repo, kept as a Kaggle secret.

## 2026-12-20: breakdown deep learning results pulled from the 2026-12-10 A100 run (Shreya: "yes pull the breakdown results")

- Pulled from the private repo (`runs/a100/breakdown/artifacts/`): the training, sweep, mini-fit and
  selection JSONs into `data/outputs/`, and the four deep learning prediction parquets (val and test,
  ~0.6 MB) into `data/processed/breakdown/preds/` (git-ignored). The 596 MB checkpoint stays in the repo
  until the app needs it.
- Colab's `breakdown_comparison_{split}.json` hold only the deep learning row (Colab had no naive or
  classical predictions), so they were not copied. Instead `scripts/breakdown/evaluate.py` rescored every
  tier on the Mac from the prediction files. The deep learning metrics match Colab's files exactly on both
  splits (test boundary F1 exact 0.8857, within one unit 0.8893). The naive and classical metrics are
  unchanged; their JSONs now carry the git commit they were scored at.
- `make_figures.py` regenerated the tables: the breakdown table gains its deep learning row, and the
  shotcheck tables gain the ResNet and ShotVL rows that were missing.

## 2026-12-20: research page on GitHub Pages (Shreya: "i want the interface for this to be a github page which reads like the research page of paewall ... also precedent vectors research pages", "pipeline as a diagram and u can click and it opens the explainations", "yes commit and build the page")

- **What.** A static page in `site/` (`index.html`, `style.css`, `page.js`), no build step. **Design is
  PAEwall's and PrecedentVector's own, not a new one (Shreya, on my first version: "uve fully changes the
  design templates ... the exact things i asked u to use form the inspiration sites", "the ui is the worst").**
  Rebuilt the same day from their live pages: PAEwall's Tailwind theme verbatim (primary `#324cce`,
  surfaces, Newsreader headlines, Manrope body, Inter labels, JetBrains Mono numbers), its research
  header with the artifacts box, numbered section chips, stat cards, Module cards, results tables with the
  selected row shaded, Insight cards, commercial, dataset and ethics cards, and the dark cite block;
  PrecedentVector's hero gradient and stat row, its layer and takeaway cards, and its side drawer. Light
  only, like both references. The pipeline is clickable twice over: a dark flow block (PAEwall's pipeline
  `pre`) with a chip per stage, and a Module-style card per stage; either opens that stage in the drawer
  with what it does, its data, its tiers, its metric rationale and its numbers. `#stage-<name>` links open
  the drawer directly. Checkpoint of this version: `b5e2790`.
- **Reskin in portfoliobyshruti.com's look, same layout (Shreya: "change a few colours and make it more
  [portfoliobyshruti.com] theme because its an art project"; picked option A, a reskin, over colors only or
  her drag-around canvas, which would break top-to-bottom reading and wide tables).** Taken from her live
  stylesheet: Clash Display headlines and Satoshi body (Fontshare, verified "100% free for personal and
  commercial use", served from Fontshare's CDN, one family per request because a combined request drops
  the second), Caveat for handwritten labels, the `#fafafa` canvas with a 24 px dot grid, her warm grays and
  pastels (coral `#f37b75`, yellow `#f8c614`, sage `#a0d4a6`, sky `#6cc2ea`), white pill buttons, tag
  pills, hairline cards with no shadows, sticker tilts and a yellow highlighter. Her illustrations and her
  highlighter path are not used; the marker shape is drawn new. Readability changes to her values: small
  gray text uses `#756e65` (~4.7:1 on the canvas) instead of `#8a8278` (~3.8:1), coral is a fill only
  (coral text on white is ~2.6:1), and pill text uses a darker step of each pastel. Best value per table
  column gets the highlighter and the selected row a sage tint, so the two never sit on the same yellow.
  Numbers use Satoshi with tabular figures (checked: "1111" and "0000" render the same width).
- **Numbers only from result files.** `scripts/research_page.py` (also `make_figures.py --site`) writes
  `site/results.json` from `data/outputs`; every metric on the page is a `data-num` span or a table filled
  from it. `tests/test_research_page.py` (7 tests) rebuilds the JSON and fails if the committed copy is
  stale, fails on any `data-num` path the JSON lacks, on an em dash, and on any image not in the manifest.
  The rebuild test skips on a fresh clone, because the anime error notes live in git-ignored
  `data/processed/anime/misprediction_notes.csv`.
- **Sample frames on a public page: rule changed (Shreya: "why not ? can add a few as a sample").**
  Before, trailer and anime frames never went anywhere public (2026-12-17, 2026-12-19). Now a few are
  shown, downscaled to at most 480 px, each credited (IMDb id for trailers, franchise and Sakugabooru post
  for anime) and listed in `site/media/samples/manifest.json` with source and sha256, so deleting one
  folder takes them all down: 5 trailer test frames (one per shot size, picked by eye from a seeded draw
  of 6 per class), the top-1 reference frame for round-one S01_03 with its pose and depth maps, and the 5
  anime test frames from the written-up mispredictions. Risk told to her: the owners can file a takedown,
  which on GitHub can pull the whole page. The app's rule is unchanged: it never serves a trailer frame.
- **Chart colors** (dataviz skill validator, light on white): her sky and coral one step deeper, series 1
  `#2b8cc4`, series 2 `#e0635d` (her own hover coral); all checks pass (CVD ΔE 15.2, normal 27.0,
  contrast >= 3:1). The confusion grid is one sequential hue (the sky series) with ink text, which holds
  ~4.7:1 even on the fullest cell. Before the reskin: PAEwall `#324cce` and `#b45309`, also all pass.
- **Facts corrected while writing** (checked against the code and this log, not memory): breakdown units
  are action and dialogue lines with headings, transitions and camera words removed, so the error notes
  say the model infers place and time from scene text; the writer SFT was shelved for time and downloads
  (~13 h A100, ~161 GB), not for quality; the "1.4% of boundaries" leak share is not in a result file, so
  the page says "barely moved" instead.
- **Not on the page yet:** five worked breakdown and live-action shotcheck mispredictions (patterns from
  the confusion matrices are shown instead and labeled as such), stills and animate numbers, the film, a
  link to code.
- **Hosting (Shreya, 2026-12-20: gave the remote `Shreya-Mendi/StevenStories` and "enable github pages").**
  `main` was created at `feature/site` rather than renaming it as GitHub's snippet does (`git branch -M
  main`), so the feature branches stay for the rubric's branch history; `feature/site` already holds every
  merged stage. Pages can only serve a branch root or `/docs`, and the page lives in `site/`, so
  `.github/workflows/pages.yml` publishes `site/` on pushes to `main` that touch it. One-time setting on
  GitHub: Pages source "GitHub Actions". Pre-push audit of everything reachable from `main`: no `.env`,
  no `context/`, no weights or bulk frames, no key-shaped strings, the 13 manifest samples are the only
  images, largest file 0.6 MB, ~3.8 MB in all. The first push is hers (no GitHub credentials on the Mac
  for command-line git).

## 2026-12-24: five mispredictions each for breakdown and live-action shotcheck (Shreya: "yes start the mispredictions and continue with the other things too")

- **How the ten were picked.** By reading, not by sampling: every one of the 74 wrong shotcheck frames on a contact
  sheet, and for breakdown the most confident mistakes per head plus the raw MovieSum XML. One per cause, all four
  breakdown heads covered. Written up in `data/outputs/shotcheck_errors.json` and `breakdown_errors.json`; every
  number in the text is filled from slices in the same file.
- **Breakdown confidence comes from the classical model.** The deep model's A100 predictions were saved as labels
  only, so its own probabilities are gone. Next training run should save them.
- **Two rules of mine behind the breakdown slices:** a camera word counts as mid-line from 40 characters in
  (`MID_LINE_CHARS`), and "has a time word" uses a fixed list (night, dawn, breakfast, lamp, ...). Both are in the
  results file's config. Neither was tuned.
- **Shotcheck probabilities** are the A100 checkpoint re-run on the Mac; the re-run reproduces every saved label.
  People and their height come from the reference stage's detector (YOLOX-L), already on disk.
- **The one mitigation that was tested:** say "not sure" below a confidence of 0.532, a cut-off picked on validation
  to hold back 10% of frames. On test it holds back 33 of 514 frames, 14 of them wrong, and the error on the rest is
  12.5% against 14.4% overall. The other nine mitigations are proposals and the page says so.
- **What the ten say together.** Most breakdown errors come from what the input leaves out (headings, off-screen marks,
  neighbouring scenes) and from labels made by rules, not from the encoder. In shotcheck, 65 of 74 errors are one size
  off, and on 28 Qwen gives the same "wrong" answer, so part of the gap is label noise.
- **On the page:** both sets are now in the Errors section, so the 2026-12-20 note "not on the page yet" no longer covers them.
  Five more trailer frames are shown, same rule as before (480 px or less, credited, in the manifest). They become
  public only when `main` is pushed, which waits for her yes.

## 2026-12-24: README, paper draft and slides (Shreya: "continue with the other things while it runs")

- **No typed numbers.** The text lives in `docs/writeup/` with named slots, and `scripts/write_up.py` fills them from
  `site/results.json` or a file in `data/outputs/`. `make_figures.py` runs it. `tests/test_write_up.py` fails on a stale
  file, on a slot that points nowhere, and on a number in the text that looks like a result.
- **Paper structure** follows her CineStyle paper's sections. Plain `article` class, because `neurips_2024.sty` is not on
  this Mac. Titles, authors and years in `paper/references.bib` were checked against arXiv, Crossref and the ACL Anthology.
- **ShotVL comparison checked** (`scripts/shotcheck/reference_check.py`, `shotcheck_reference_check.json`). The page said the
  ResNet matches ShotVL-7B at three sizes on ShotBench. 10 of ShotVL's 477 answers were unreadable and count as wrong, and
  the longer-answer rerun planned on 2026-12-10 never ran. Paired bootstrap, 10,000 draws: +0.003 on all frames (95% range -0.045
  to +0.052), -0.007 on the 467 readable ones. The claim stands and the page now shows the range. At five sizes ShotVL is ahead by 0.152 on
  ShotBench and behind by 0.309 on the trailer test.
- **FLOPs** (`scripts/model_costs.py`, `model_costs.json`): ResNet-50 14.0 GFLOPs for a 224 x 384 frame, ModernBERT 112.9
  for a 512-token window, counting a multiply-add as 2. Parameter counts match the trained checkpoints.
- **Claims corrected while writing.** The page said "I read every error of the selected model"; breakdown makes thousands, so
  the line now says only what was done. Its anime causes called Shreya by name in a first-person page.
- **Format claim corrected everywhere.** The page said "the format carries a lot of the signal", and my drafts said it carries
  most of it. The numbers say otherwise: words alone give 0.721, line type and length add 0.098, ModernBERT is 0.067 above that.
- **Anime claim corrected too.** The page said "most of the anime gap is batch statistics". AdaBN goes from 0.292 to 0.503 and
  fine-tuning to 0.712, so it is half of the gain at five sizes and about a third at three. `test_write_up.py` now ties both worded claims to
  the numbers. The live page still has the old wording until `main` is pushed.
- **Slides** are beamer in the page's colors (`docs/writeup/slides.tex` to `slides/slides.pdf`, 11 slides), with the same slots.
- **Not reported, because it never ran:** the ResNet recipe experiment planned on 2026-12-10 (`scripts/shotcheck/optimize.py`).
- **Old agent worktrees removed** (four, all merged and clean). Two git-ignored folders found only there were copied into the
  main folder first: the control images for the 50-shot stills bake-off and the round-one edit's working files.

## 2026-12-24: the first stills (Kaggle, all 12 shots, 48 pictures; `stills_round-one_film.json`)

- **The run works in fp16 on a T4:** no black frames, 8.3 GB peak, 44 s a picture at the median, 38 minutes for everything.
- **By eye (Claude, not yet Shreya):** shots 3 and 11 tell their beat, 1, 6 and 8 partly, and the other seven do not. The father looks like the
  same person where his face is in frame. Ami never reads as one small doll, in any of her seven shots. Rain falls indoors in most shots.
- **Cause (depth maps next to the renders):** depth control runs at strength 1.0, so the model traces the objects of the trailer frame, and the
  frames were matched on size and people count far more than on content (median CLIP match 0.21). Shot 12, his smile on the phone, was
  drawn from a hand over a basket. Shot 9, the scissors, from a pair of glasses. Shot 10's depth map is nearly blank, and there the
  model did draw yarn dolls, only too many. The indoor rain probably comes from the bare tag `rain`; not tested.
- **The framing score is no measure of this.** It says 10 of 12 shots match. It passes 4, 9 and 12, which are wrong, and
  fails 6 and 11, which are among the best. Size alone cannot say whether the right thing is in the frame, so the paper has to
  report a content check next to it.

## 2026-12-24: film first, and a second round of stills

- **Scope (Shreya):** finish the round-one film first, no paper work for now. The stills and animate tier comparisons are not planned, so no GPU
  hours go to them.
- **One run instead of two.** The approved plan was a 24-picture strength test and then a redraw. The test isolated one variable for the
  paper. Without the paper it is folded into the redraw (`story_stills.RETAKES`): every shot twice without control and twice with control at
  0.5, on the first round's seeds 0 and 1, so the two strengths are still compared on the same shots and seeds. 48 pictures, ~40 GPU minutes
  (the first round took 37.6). It has its own folder and store stage, `retakes`, next to the first round.
- **Rain:** indoor prompts no longer carry the scene's bare weather tag. Against the first round this is a second change, so the 1.0 pictures are not a
  clean third arm.
- **Face rule for references:** a CS shot of a person only takes frames where the pose model is at least 0.5 sure of the nose and both eyes
  (297 of the 324 one-person close-ups pass). It changed shot 12 only: from a hand over a basket to an older man in glasses, mid-smile. The first
  round's control images are kept in `structure/round-one-first`.

## 2026-12-24: the test clip (Kaggle, two T4s; `shoot_speed_test_round-one.json`)

- **It works on free GPUs:** shot 1, 5.0 s at 816x480 and 24 fps, in 28 minutes (12 steps at ~126 s each, then decoding in 128 px tiles after 256 and
  192 ran out of memory). Peak 13.2 GB on one card and 14.6 GB on the other.
- **By eye (Claude):** a smooth push in and the father stays the same man. The scarf was missing from the still, so the video model added one in the
  first second, in blue and white where the story says red and navy. A still has to show the props its beat needs.
- **Cost of the rest:** all 12 clips are ~4.3 GPU hours at this speed (projected from one clip). Shot 1 is made again from its new still.

## 2026-12-24: getting the final shoot ready (Shreya: go on with new pictures, then all 12 clips and the sound)

- **Every clip is saved as it is made.** The clips step used to save once at the end, so a crash in hour four would have lost all of them.
- **The final shoot is a new take** (`shoot(take="final")`, store stage `shoot/round-one-final`), drawn from `stories/round-one/chosen/`, the pictures
  Shreya picks. The first round's stills and test clip stay where they are.
- **Music runs before the clips.** It needs none of them, and a setup problem shows in the first minutes. A sound step that fails no longer stops the
  clips; it is raised at the end, and a rerun makes only what is missing.
- **The sound setups pin torch 2.7.1 (cu126) and packages as of 2025-10-01**, not the host's torch. From torchaudio 2.9 on, saving audio needs
  TorchCodec, which neither model installs, so on Kaggle's 2.11 both would have failed at the last line. Checked: both package sets resolve with
  these pins (pip dry run, without a few source-only helpers). Not yet run on a GPU.
- **Silent audio is reported** (RMS under -80 dB, or values that are not numbers), because half precision can overflow without an error.

## 2026-12-25 (UTC): the redraw, and why the doll shots still miss

- **Result, judged by Claude's eye, not yet by Shreya:** of 12 shots, 2 have a picture that works (3, 11), 3 partly (1, 8, 12), 7 have none
  (2, 4, 5, 6, 7, 9, 10). 48 pictures, 41.3 s each at the median, 2,220 s of session (0.62 GPU hours, 1.85 so far). `stills_round-one_retakes.json`.
- **The automatic pick cannot see this.** It calls 11 of 12 shots framed right, because the framing grader and CLIPScore do not notice a man with
  button eyes. The pictures for the clips are chosen by eye.
- **No control against half strength:** framing matched 17 of 24 against 19 of 24, CLIPScore 20.56 against 20.81. No real difference on these shots.
- **Likely causes, read in the prompts:** the man's look and the doll's look sit in one tag list, and the model blends them; every prop of the scene is
  in every prompt, so the kotatsu fills shots 7 and 10; the composition line ("doll in his weathered palm") never reaches a tag prompt.
- **Next, waiting for Shreya's go:** one prompt line per missed shot (`stories/round-one/shot_tags.json`, written by Claude, so these stills are no
  longer made by the rules alone), and one picture of Ami as a reference so she is the same doll in every shot.

## 2026-12-25 (UTC): one prompt line per shot fixes the shots with Tetsuo alone

- **Shots 1, 9 and 12, four pictures each from their own line, no control:** by Claude's eye all three now show the beat (knitting with rain outside
  the window, hands and scissors on the thread, a smile on the phone). On the same six seeds, CLIPScore went from 21.01 to 25.43; six pictures is
  a small sample. Still off: the scarf is mostly red, and shot 12 has a corded phone where shot 11 has a smartphone.
- **Ami alone, eight pictures:** none is the red-and-navy doll as written, and five of the eight have more than one doll. Claude's pick is the
  right-hand doll of `AMI_plain_s2`, cropped, with its stripes shifted to red and navy. Shreya picks.
- 1,046.4 s of session (0.29 GPU hours, 2.14 so far). `stills_round-one_fixes.json`.
- **The second run is built, not run:** her seven shots from the picked picture (IP-Adapter Plus at 0.6), masked to the box where she sits so her look
  does not reach Tetsuo. Never run on a GPU here, and the adapter was trained on SDXL base, not on an anime model.

## 2026-12-25 (UTC): Ami drawn from one picked picture

- **Her picture:** Shreya picked the striped doll, the right-hand one of `AMI_plain_s2`. Cut out, hidden edge mirrored, orange and pale stripes shifted
  to red and navy (`stories/round-one/characters/cut_ami.py`, sha256 in `AMI.json`).
- **Her seven shots from it** (IP-Adapter Plus at 0.6, acting only inside each shot's `doll_box`), four pictures each, by Claude's eye: she is the same doll
  in shots 2, 4, 7 and 10 in all four pictures, where only a hand or nobody else is in frame. With Tetsuo's face in frame, shot 6 gives one good picture
  of four, and shots 5 and 8 none. The adapter trained on plain SDXL does work on the anime model.
- **Why 5 and 8 miss (inferred):** shot 5's box lies where the table's blanket is drawn, so she became a head under the table. In shot 8 her box is small
  and behind him, and the prompt's doll turned into several little dolls elsewhere, since the box limits the picture and not the words.
- **Shot 12 without a reference,** its line now naming a smartphone, a red scarf and wrinkled skin: matches shot 11. The scarf is red, not red and navy as
  written, because shots 1 and 11 drew it red.
- 32 pictures, median 43.637 s each, peak 9.19 GB; 1,703.8 s of session (0.47 GPU hours, 2.61 so far). `stills_round-one_ami.json`.
- **Not measured:** there is no number here for how alike she is across shots; "the same doll" is a judgement by eye.

## 2026-12-25 (UTC): shots 5 and 8 redrawn, and the film's twelve pictures

- **Shot 5:** the table's blanket left out of the prompt and Ami's box moved onto the tabletop. By Claude's eye two of six pictures work. The one used
  had an extra little man on the table, painted out on the Mac (`stories/round-one/chosen/paint_out.py`). She sits upright in it; the clip tips her over.
- **Shot 8 shows Tetsuo alone** (Shreya's go): Ami's "Papa." is heard off screen, right after shot 7 shows her at the window.
- **The clips get their prompt from the chosen picture, not the story's beat** (`motion` and `light` in `chosen.json`, written by Claude). The beats still
  name things the pictures lack, such as a teacup she hides behind, and an image-to-video model may draw those in (inferred, not tested). The story,
  the captions and the music brief are unchanged.
- 12 pictures, median 47.507 s each; 867.2 s of session (0.24 GPU hours, 2.86 so far of 10). `stills_round-one_again.json`.

## 2026-12-25 (UTC): the film's music (Shreya: "i like 2 , buts silent for the last 8 seconds", "yes use this version for the film")

- **ACE-Step ran on a T4 with the pinned setup:** three 56 s scores from one brief, seeds 1 to 3, 126 to 136 s each, 7.5 minutes with setup and download
  (`stories/round-one/music/music_cues.json`).
- **Shreya picked seed 2.** It fades from about 48 s and is near silent by 54 s, where the film's last shot and end card are. The model was asked for 56 s and
  wrote its own ending inside that.
- **Made longer, not made again:** `longer.py` jumps back 8.17 s once, at 36.37 s, where 3 s of notes on each side match best (cosine 0.67 on semitone
  features, 0.21 for a typical pair), with a 0.12 s crossfade. 64.08 s in all; no stretch under -40 dB in the 54 s the film uses. Shreya listened and
  approved it.

## 2026-12-25 (UTC): the twelve clips, and what our own graders say about them

- **All 12 clips made in one Kaggle run,** 11 to 28 minutes each (HunyuanVideo-1.5 480p step-distilled across two T4s). The whole run, with the music
  and the sound effects, took 15,707 s (4.36 GPU hours, ~7.4 so far of 10). Per-clip records in `stories/round-one/clips/*.json`.
- **By eye:** Shreya keeps shots 4 and 6. Flaws left in: shot 11 has two phones on the table and Tetsuo looks a little young in it (Claude's reading).
- **Scored with our graders** (`film_round-one_clips.json`, the 11 clips the film uses; shot 9 is being made again): the camera grader reads the move that was
  asked for in 10 of 11, all 7 moving shots and 3 of 4 static ones. Shotcheck reads the planned size in 7 of 11. Both right in 6.
- **The camera miss is the grader's:** in shot 4 the window behind the hand never moves, but the fingers close inward and mean flow reads that as a pull back.
  This is the known limit written in `camera_grader.py` (subject motion counts as camera motion).
- **The size misses:** 3 reads medium for a planned close; 7, 8 and 10 read close for a planned wide, medium and wide. They start in the stills, not in the
  clips: the same shots missed on the chosen pictures. Two of them have Ami alone, who fills the frame, and a doll is nothing the grader saw in training
  (inferred).
- **What this is not:** there is no naive or middle tier on these shots, so the scores describe the film and do not compare methods.

## 2026-12-25 (UTC): the first practice cut, and what Shreya asked to change

- **Her words:** "the audio is the worst i dont like the title cars. i love the animations but i stiull dont understand the story yet". She approved all the
  changes below ("yes make all the changes and run kaggle again i like it").
- **Voices:** a mistake of ours. The edit made each line again with a new seed, so she heard other performances than the ones she had picked. The film now plays
  fixed recordings (`stories/round-one/voices/voices.json`, checked by sha256), with a short room echo at -13 dB, and "Dad?" cut to a phone line's band.
- **Title:** no cards. The title is written over the rainy window in shot 1, underlined by a red thread; the film starts and ends on black.
- **Story:** nothing on screen said who Kenji is. Added: an opening shot of his photo on the empty desk ("You left this behind, Kenji."), "Kenji did that
  too." in shot 6, "You want to go, too." in shot 7, his name on the ringing phone, and shot 9 made again with one thread clearly cut. The three new
  lines are Chatterbox seed 2 of three, picked by Claude on pitch and not yet confirmed by Shreya.
- **The film is one cut list** (`stories/round-one/final_cut.json`, `python -m scripts.film.final_cut`), so every choice is in a file and it can be made again.

## 2026-12-25 (UTC): the sound model's effects are mostly unusable, so the film's rain is written in code

- **HunyuanVideo-Foley xxl ran on a T4** with the pinned setup, 12 of 12 effects in 34 minutes with setup and download. None is silent by our check.
- **Judged from spectrograms, not by ear** (Claude cannot listen): 6 and 12 hold speech-like babble although the negative prompt says no voices, 7 is held musical
  chords, 4 is a rumble near full scale, 10 a loud steady hum; 3 and 11 are close to nothing. A silence check passes all of these, so it was the wrong check
  on its own. Only shot 1's faint ticks are kept, since they could be needles.
- **Instead, one rain track runs under the scene** (`room_sound.rain`), at each shot's own level and unbroken across the cuts, louder at the window in shot 7, and it
  ends when the window opens to sunlight in shot 10. After that, only quiet air. The snip and the ringing phone were already code.
- **The pickup shots get no effects run,** which saves its GPU time.

## 2026-12-25 (UTC): the three pickup pictures, and what in them is drawn by code (Shreya: "yes i like the pictures")

- **Drawn on Kaggle:** 18 shot pictures (three shots, six seeds) and 8 design pictures, median 48.724 s per shot picture, 1,477.7 s of session (0.41 GPU hours, ~7.8 so
  far of 10). `stills_round-one-pickups_film.json`. No shot worked as drawn, so all three were finished on the Mac. Scripts and sources are in
  `stories/round-one-pickups/chosen/`.
- **The photo (new opening shot):** the boy in the frame comes from a separate design picture, placed in and dimmed to the room's light, and a second small photo is
  taken off the desk (`one_photo.py`). The model's own boy had his eyes closed, which reads as a memorial portrait, and Kenji is alive.
- **The thread (shot 9):** none of the six pictures has a thread between the blades, and in most the scissors are broken (Claude's eye). The best pair is cropped to the
  hand and blades, and one red thread is drawn through them (`thread.py`).
- **The phone (shot 11B):** the hand and blank phone are the model's; the screen, the call and the slow push in are code (`phone_call.py`), so this clip needs no GPU.
- **Shot 9 is filmed twice** from the same picture and words with two seeds (`again` in `chosen.json`), since a clean cut is the hardest motion here. The fallback is
  to animate the snip in code.

## 2026-12-25 (UTC): the last three clips, and the finished film

- **One Kaggle run,** the photo once and the thread twice: 3,628.7 s of session (1.01 GPU hours, ~8.8 in all of 10). 1,091.7 s, 880.6 s and 883.8 s a clip
  (`stories/round-one-pickups/clips/*.json`). No more GPU runs are planned for this film.
- **The photo:** a slow, clean move in; Kenji's picture stays still inside the frame, as the motion line asked.
- **The thread, seed 1:** the blades close, but the thread comes loose from above the scissors instead of between them. Not used.
- **The thread, seed 2 (used):** cut between the blades, one end up and one down, but a loose third bit of thread grows sideways out of the cut. It is taken out
  of 35 frames by `one_cut.py`, which fills along the blade's direction. Two simpler fills failed by eye: inpainting smeared steel into the dark, and copying
  a matching patch left visible blocks.
- **Timing:** the first frame is held 0.5 s, so the blades close just after "Go on, then."; the snip sounds 1.24 s into the shot, as they meet.
- **Scores for all 14 clips** (`film_round-one_clips.json`): the camera move reads as planned in 11 of 14, all 8 moving shots and 3 of 6 static ones; shot size in 9 of 14; both
  in 6. The three static misses: shot 4's fingers and shot 9's scissors move while the camera does not (the grader's known limit), and shot 11B really does push
  in, because `phone_call.py` adds that move although the plan says static.
- **Drawn or changed by code in this film:** shot 0's photo, shot 5's painted-out figure, shot 9's thread and its clean cut, all of shot 11B's screen and movement, the title, the
  rain, the snip and the ringing phone.

## 2026-12-25: no voices, and the film on the research page

- **The voices are out (Shreya: "remove the voices theyre bad").** The cut list has `"voices": false`; the nine lines and their recordings stay, so one word
  brings them back. Picture and timing are unchanged. Without lines the music never dips; the film measures -21.4 LUFS with a peak of -8.3 dBFS.
- **On the page:** `python -m scripts.film.release` makes the film again, a 6.5 MB web copy in `site/film/`, a poster, and `film_round-one_release.json`.
- **Claims corrected.** The page and the README said our models find each shot's reference frame and pick the best still, and that a LoRA per character is
  the film's top tier. In this film the reference frames were tested and not used, the final pictures were picked by eye (suggested by Claude, approved by
  Shreya), and the LoRA was never trained. The page now says so, and shows how often the film kept its plan.
- **GPU time is 8.64 hours,** not the ~8.8 written above. That running total had passed a rounded-up figure from one session to the next. The eight sessions
  are listed in `shoot_gpu_hours_round-one.json`.
- **This computer's folder path** was in 18 result files that are also on the public `main`. `save_results` now writes paths relative to the project, and the
  files are cleaned. Older commits on `main` still have it.
- **HunyuanVideo-1.5's license** (Tencent Hunyuan Community License) claims no rights in outputs, asks that public posts say they are machine generated
  (the page does), and says outputs may not be displayed in the EU, the UK or South Korea. A public page can be opened from there. Shreya
  was told and decided to keep the film on the page.
- **Published without two things.** The paper and slides drafts stay on this computer (no paper plans for now), so the public `main` gets this work as one
  commit without them. The five trailer frames on the live-action error cards were never approved for the public page, so the cards show their text only
  (`SHOW_LIVE_ERROR_FRAMES` in `scripts/research_page.py`).

## Open

- ~~Whether the Blender layout path (LTX-2.5 Layout-To-Render) is in scope for the animate stage.~~
  Not for the bake-off (2026-12-19 above); a later option once a layout source exists.
