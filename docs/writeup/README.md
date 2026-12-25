# Almighty Steven

You type one line. The pipeline interviews you until the story is pinned down, writes the script, plans every shot
with a size and a camera move, makes a picture per shot, checks that the picture kept its planned framing, animates it,
adds music and sound, and cuts the film.

**[Research page](https://shreya-mendi.github.io/StevenStories/)** · [Watch the film](https://shreya-mendi.github.io/StevenStories/#film) ·
[Decision log](docs/decisions.md) · [Plan](docs/plan.md)

**Where it stands:** the first film is finished. *The Last Row of Stitches* is <<film.seconds|int>> seconds and <<film.shots>> shots, with music and no
spoken words. Breakdown and shotcheck are scored in full. The picture and video stages made the film with one model each, so they
have no comparison of tiers.

| | Result | On |
|---|---|---|
| Finding scene breaks in a screenplay | F1 **<<breakdown.test.deep_learning.boundary_exact|f3>>** | <<breakdown.n.films>> unseen films |
| Reading a live-action frame's shot size, 5 sizes | macro-F1 **<<shotcheck.test.resnet50_full.macro_f1_5|f3>>** | <<shotcheck.n.test.frames>> frames from <<shotcheck.n.test.films>> unseen films |
| Reading an anime frame's shot size, 5 sizes | macro-F1 **<<anime.test.anime_resnet50_full_la_lr9e-05.macro_f1_5|f3>>** | <<anime.n.frames>> frames from <<anime.n.franchises>> unseen shows |
| Idea to a finished shot plan | <<story.calls>> Claude calls, **<<story.dollars|usd2>>** | one scene, <<story.shots>> shots |
| Film clips that make their planned camera move, by my grader | **<<film.camera_ok>> of <<film.clips>>** | the first film |
| Film clips that keep their planned shot size, by my grader | **<<film.size_ok>> of <<film.clips>>** | the first film |

Every number here is filled in from a result file in `data/outputs/` by `scripts/make_figures.py`. None is typed.

## Problem & Motivation

Open image and video models can make a beautiful frame from a sentence. A film needs more than that. Every shot has a
planned size, from an extreme close-up to a long shot, and a planned camera move, and the cut only works if the
pictures follow the plan. When you ask a model for a close-up, nothing in the loop checks that you got one.

This project carries the shot plan from the script down to the frame and trains its own grader on real film frames to
check the result. The question it asks is: **can a one-line idea become a short film where every shot keeps the size and
camera move it was planned with?**

## System Architecture

```mermaid
flowchart LR
  idea([One line]) --> interview[Interview<br/>Claude] --> write[Write<br/>Claude, Fountain format]
  write --> breakdown[Breakdown<br/>ModernBERT]
  write --> plan[Shot plan<br/>Claude + code checks]
  plan --> stills[Stills<br/>Animagine XL]
  plan -.-> reference[Reference frame<br/>CLIP, DWPose, Depth Anything]
  reference -.-> stills
  stills <--> shotcheck[Shotcheck<br/>ResNet-50]
  stills --> animate[Animate<br/>HunyuanVideo-1.5]
  animate --> edit[Music, sound, edit]
  edit --> film([Film])
```

| Stage | What it does | State |
|---|---|---|
| Interview, write, shot plan | Claude Opus 5.5 asks, writes and plans. Code checks the format, the copying and that every line of dialogue lands in exactly one shot | Run on one story |
| Breakdown | Finds scene breaks, INT/EXT, day or night and shot size in screenplay text | Scored, three tiers |
| Reference | Finds a real frame with the planned size and number of people, and passes on only its pose and depth | Tested, not used in the film: no real gain |
| Stills | Draws each shot several times from its prompt | One film: <<film.pictures_drawn>> pictures for <<film.shots>> shots, picked by eye |
| Shotcheck | Reads a frame's shot size, and tells the writer in words whether it matches the plan | Scored, three tiers, two graders |
| Animate | Turns a still into a clip with the planned camera move | One film: <<film.clips_by_model>> of its <<film.clips>> clips, the last one is code |
| Music, sound, edit | Generated music, rain and small sounds made in code, then the cut from a cut list | One film. Voices were tried and taken out |

Breakdown is a findings stage. The film path does not need it when Claude writes the script, because Claude's script
already has scene headings.

## Data Sources

<<table:data>>

The anime set is mine. I could not find a usable labeled one, so I picked clips from <<anime.data.total_franchises|int>>
shows, took one frame from each, and wrote a [labeling guide](docs/anime_label_guide.md). Claude labeled the frames
from that guide and I checked it against my own blind labels. Raw data stays out of this repo.

## Data Processing Pipeline

- **Split by source.** Screenplays and trailer frames are split by film and anime frames by show, so a model cannot do
  well by recognizing a style it saw in training.
- **Screenplays.** Scene headings, transitions and camera words are removed from the input, because they are the answer.
  Three training films that were also in the test split are dropped.
- **Trailer frames.** Black bars are cropped, so "has bars" cannot stand in for "is a wide shot". Near-black frames are
  dropped. Training keeps all the frames of a shot, while val and test keep one, so the test count is independent shots.
- **Anime frames.** One frame from the clip's longest shot. A duplicate has to match on an image hash and on pixel
  correlation, because the hash alone flagged different shows as copies.
- **Augmentation on train only, and never a crop.** Cropping a medium shot turns it into a close-up with the wrong label.

## Three Modeling Approaches per Stage

| Stage | Naive | Classical | Deep learning |
|---|---|---|---|
| Breakdown | Cue words such as "Later" and "Outside", and the majority class | TF-IDF, a vocabulary-shift feature and logistic regression | ModernBERT-base with one head per task, fully fine-tuned |
| Shotcheck, live-action | Random by class share | HOG and color histograms with a linear SVM | ResNet-50 from ImageNet: frozen, partly and fully fine-tuned |
| Shotcheck, anime | Random by class share | The same features, trained on anime | The live-action ResNet as it is, with its batch statistics updated, and fine-tuned |
| Stills | Text prompt only | Prompt plus the reference frame's structure and a character picture | Plus a LoRA per character |
| Animate | Pan and zoom on the still | Optical flow between two frames | An open video model given the camera move |

Each tier closes a gap the one before it leaves. Cue words miss almost every scene break. TF-IDF finds most of them but
counts words without reading the sentence. HOG sees edges but not that an edge is a face. For stills and animate, which are generative, the
middle tier is a model that is conditioned but not trained. The three tiers of breakdown and shotcheck are scored on the
same test split with the same count. Stills and animate are not compared yet: the film used the plain prompt for its pictures and the video
model for its clips.

## Evaluation Strategy & Metrics

| Metric | Where | Why this one |
|---|---|---|
| F1 on scene breaks | Breakdown | Only <<breakdown.n.boundary_share|pct0>> of lines start a scene, so accuracy would reward a model that never finds one. F1 within one line is next to it, because a break placed one line off is still useful |
| Macro-F1 | Shot size, INT/EXT, day or night | Every class counts the same, however rare it is |
| Macro-F1 at 3 sizes | Shotcheck | Close, medium and wide are what an edit really needs, and the two labelers of the anime set agree on them more often |
| A second test set | Shotcheck | ShotBench was labeled by other people, so it shows what the model learned about shot size and not about one dataset's habits |
| Milliseconds per image | Shotcheck | The grader runs on every try of every shot |

Every choice is made on val. The test split is only used to score.

## Hyperparameter Tuning

<<table:tuning>>

- Letting the whole network train won every sweep that compared it with freezing part of it.
- For anime, a learning rate of <<@shotcheck_anime_selection:config.lr|sci>> won on val, but its lead over the
  next rate is smaller than what a second random seed moves the score (<<anime.seed_spread|f3>>), so I do not claim it is
  better.
- The classical grader does best at the strongest regularization I tried. That is the edge of the grid, so a stronger one
  might do a little better, but not enough to catch the ResNet.

## Results

### Breakdown

<<breakdown.n.films>> test films, <<breakdown.n.units|int>> lines, <<breakdown.n.scenes|int>> scenes. The columns after the scene breaks are macro-F1.

<<table:breakdown>>

The first classical score looked too good, so I looked for a leak and found lowercase transitions such as "Cut to:" that
had slipped through. Removing them barely moved it. The words do most of the work: the classical model scores
<<breakdown.test.classical_text_only.boundary_exact|f3>> from them alone, and line type and line length, which are screenplay format, add
<<breakdown.gain.format_worth|f3>>. ModernBERT is <<breakdown.gain.dl_over_classical_exact|f3>> better than the full classical model. It does not beat it on shot size, where the labels are few and weak.

### Shotcheck, live-action

<<shotcheck.n.test.frames>> test frames from unseen films and <<shotcheck.n.shotbench.frames>> ShotBench frames. The last two rows are large vision-language
models, shown for scale. They are not one of the three tiers. F1 is macro-F1 over 5 or 3 sizes, and SB is ShotBench.

<<table:shotcheck>>

- Full fine-tuning wins, and <<shotcheck.full_test.one_off_errors>> of its <<shotcheck.full_test.errors>> errors are only one size off.
- It drops <<shotcheck.drop_to_shotbench|f3>> on ShotBench. Close sizes hold up and wide ones do not, so the two datasets seem to
  draw the line between a full and a long shot in different places.
- At three sizes it is even with ShotVL-7B, the model from ShotBench's own authors. The difference is
  <<shotcheck.against_shotvl.all_frames.difference|signed3>>, and redrawing the frames moves it between <<shotcheck.against_shotvl.all_frames.low|signed3>> and
  <<shotcheck.against_shotvl.all_frames.high|signed3>>. At five sizes ShotVL is clearly better there.
- One frame costs <<shotcheck.gflops|f1>> GFLOPs and <<shotcheck.test.resnet50_full.ms_per_image|f1>> ms on an A100, against <<shotcheck.test.vlm_shotvl.ms_per_image|int>> ms for ShotVL.

### Shotcheck, anime

<<anime.n.frames>> test frames from <<anime.n.franchises>> shows the model never saw. The set is small, so gaps under about a tenth are noise.

<<table:anime>>

- The live-action model reads anime badly. Updating only its batch statistics on anime frames, with no labels and no
  training, takes it from <<anime.test.zeroshot_resnet50_full.macro_f1_5|f3>> to <<anime.test.zeroshot_adabn_resnet50_full.macro_f1_5|f3>>. That is about half of
  what fine-tuning on the labels gains, so part of the gap is only the look of the pixels.
- Fine-tuning on anime costs <<anime.forgetting.cost|f3>> on live-action, which is catastrophic forgetting. The app keeps two graders and picks
  one by the story's mode.
- The test labels are Claude's, checked by me. My blind labels and Claude's agree at kappa <<anime.labels.kappa_5|f2>> on five sizes, below the
  <<anime.labels.trust_kappa|f1>> I had set as the bar. Scored against my blind labels, the model gets <<anime.selected_vs_blind|f3>>, and I get
  <<anime.human_blind_vs_final.macro_f1_5|f3>> against the final labels.

## Error Analysis

Five errors per selected model, each with a different cause. Where a cause can be counted, it is counted across the whole
test set, so it does not rest on one example. The frames, the causes and the fixes are on the [research page](https://shreya-mendi.github.io/StevenStories/#errors).

<<table:errors>>

Only one fix has been measured. If the grader says "not sure" when its confidence is under a cut-off picked on val, it
holds back <<shotcheck.errors.abstain.test_share_held|pct0>> of the live-action test frames, and those hold <<shotcheck.errors.abstain.errors_held>> of the <<shotcheck.errors.wrong>> errors.

## Focused Experiment

**Does starting from the live-action grader help when anime labels are scarce?** I fine-tuned ResNet-50 on growing slices
of the anime training set, once from the live-action grader and once from ImageNet, and scored both on the same
<<anime.experiment.val_frames>> val frames.

<<table:experiment>>

It helps most at the smallest slice, where the gap is <<anime.experiment.gap_251|f3>>. After that the live-action start stays
ahead, but by no more than about twice what a second seed moves the score, so I read it as a small edge. The two starts also used different learning rates. At the same rate on all the frames the
gap is <<anime.experiment.same_lr_gap|f3>>.

The experiment for the picture side asks whether a real frame's pose and depth make an image model hit the planned
size more often than the prompt alone. On the film's planned shots, with the same two seeds, my grader read the right size in
<<film.structure_test.with_half.framing_matched>> of <<film.structure_test.with_half.stills>> pictures with the structure at half strength and <<film.structure_test.without.framing_matched>> of <<film.structure_test.without.stills>> without it. That is too close to call.

## Setup

Python 3.13. Tested on macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
python setup.py --install --dirs
```

Each modeled stage has the same steps. The naive and classical models train on a laptop:

```bash
python setup.py --stage breakdown --data --features --train-naive --train-classical --evaluate
```

The deep models train on a GPU from the notebooks in `notebooks/`. `python scripts/make_figures.py --site` rebuilds the
tables, this README and the research page from the result files.

## Running the App

```bash
.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8611
```

Then open http://127.0.0.1:8611. With `ANTHROPIC_API_KEY` set, Claude runs the interview, the script and the shot plan.
Without it, saved stories still open, and you can paste your own script and get a shot plan by rules.
`STEVEN_REHEARSAL=1` swaps Claude for a canned stand-in that costs nothing, for trying the screens. Stills and clips are
made on a GPU and played from `stories/<slug>/` and `data/outputs/media/`.

## Deployment

The app runs on your own computer. The research page is static and is served by GitHub Pages from `site/`. The trained
weights are not public, because they were trained on data whose terms do not allow it. The heavy steps run on Colab or on
Kaggle's free GPUs, save each finished step, and pick up where they stopped after a disconnect.

## Repository Structure

```text
main.py, studio/       the app: a small FastAPI server and a hand-written front end
scripts/story/         interview, script and shot plan
scripts/breakdown/     scene breaks and labels: data, three tiers, metrics, error analysis
scripts/shotcheck/     shot-size graders for live-action and anime, and the anime labeling tools
scripts/reference/     finds a real frame's structure for each shot
scripts/stills/        pictures, character LoRAs and their graders
scripts/animate/       clips, and the camera-move grader
scripts/film/          music, sound and the edit; release.py remakes the film for the research page
scripts/shoot/         one GPU session from stills to clips to sound
scripts/producer/      what the app does with each request
data/outputs/          every result file, with its seed, count and code hash
docs/                  the plan, the decision log and the text of this README
site/                  the research page
tests/                 run with: python -m pytest tests
```

## Commercial Viability

The people who would pay plan shots before they shoot: indie directors, storyboard artists and small ad teams. What is
worth paying for is a shot list that stays attached to the pictures and a grader that says when a picture drifted, because
the open models underneath keep getting better on their own. Claude's share of one scene cost <<story.dollars|usd2>>. The first film
took <<film.gpu_hours|f1>> GPU hours on Kaggle's free cards. This version cannot be sold as it is: MovieSum is for
non-commercial use and the trailer frames state no license, so both trained stages would need licensed data.

## Ethics Statement

- **Whose frames.** The trailer frames state no license and the anime frames belong to their studios. Both are used for
  research only. A trailer frame gives a shot its pose and depth and never its pixels. The few frames on the research page
  are small, credited, and listed in one file so they can be taken down in one step.
- **Whose words.** The writer sees scenes from real screenplays as examples, so every new scene is checked for copying. The
  first one shares no run of eight words with its examples or with the screenplay collection they came from.
- **Whose voice.** The finished film has no voices. The ones I tried were made from synthetic reference voices, never from a real
  person.
- **Whose job.** Storyboard artists do this work today. The tool is built around their plan and leaves the choices to
  the writer, and that does not settle the question.

## Future Work

- Score the three tiers of stills and animate against each other.
- Test breakdown on story prose, which has no screenplay format to lean on.
- Teach the graders to say "there is no shot size here" for title cards and effects.
- Relabel the test frames where the grader and a second model agree against the label.

## Citation

```bibtex
@misc{mendi2026almightysteven,
  title  = {Almighty Steven: from a one-line idea to a short film that keeps its shot plan},
  author = {Mendi, Shreya},
  year   = {2026},
  note   = {Duke MEng AIPI project}
}
```

**Credits.** The code was written with Claude Code as a pair programmer, and the story stages call Claude Opus 5.5 through
the Anthropic API. Claude also wrote the film's picture and motion prompts and suggested which pictures to use, and I approved them. The models and datasets are MovieSum, trailerShotScale, MovieShots' class definitions, ShotBench,
Sakugabooru2025, ModernBERT, ResNet-50, Qwen3-VL-8B, ShotVL-7B, CLIP, DWPose, Depth Anything V2, Animagine XL 4.0, xinsir's ControlNet
Union, HunyuanVideo-1.5, HunyuanVideo-Foley, ACE-Step and Chatterbox. Their licenses are in the
[decision log](docs/decisions.md).
