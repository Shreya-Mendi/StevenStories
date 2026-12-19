# Almighty Steven, project setup kit

Written 2026-10-06. One block per question a project-setup flow asks. Paste the block that matches the
field. If a field is missing from the flow, fold its block into the description or the instructions.

---

## 1. Name

Almighty Steven

## 2. One-line description

A pipeline that turns a writer's idea into a movie, scene by scene: it interviews the writer until the
story is pinned down, writes it, breaks it into scenes and shots, then builds each scene.

## 3. Full background

**Where this comes from.** Two half-built projects on this Mac, both mine.

*Reader* (`~/Reader`, built 2026-08-20) is a working local story generator and dramatic narrator. FastAPI
backend, vanilla JS front end, runs on port 8377. Prose comes from Qwen3-4B-Instruct via mlx-lm, about
90 seconds per chapter on an M4 with 16GB. Narration is edge-tts (en-GB-RyanNeural, needs internet) with
an offline fallback to the macOS `say` voice. Stories are JSON trees under `stories/<id>/` with cached
per-chapter audio. It has four involvement modes I designed: autopilot, check-in, goosebumps (branching
choices with rewind) and co-writer. Tested live, it works. Never had a git repo. Ideas discussed but not
built: per-character voices (the character bible already carries a `voice` field), export a branch as
one MP3 audiobook.

*MoviePOV* (`~/MoviePOV`, started 2026-08-31) is a README and a Colab notebook, no run yet. Goal: take raw
footage, reconstruct the dynamic scene in 4D, render camera angles that were never shot. Landscape
verdict from 2026-08-31: generic angle change is already shipped (Luma, Higgsfield, Runway), sports
free-viewpoint is Canon and Intel with stadium rigs. The open slice is continuity-faithful reangling
across cuts. Backbone chosen: Instant4D (NeurIPS 2025), monocular uncalibrated video to 4D Gaussian
Splatting in minutes, MegaSaM for SLAM and depth. Needs CUDA, so it runs on Colab A100, not this Mac.
Data: DAVIS 2017 trainval 480p, 794MB, local zip verified. Nothing verified end to end.

**Why merge them.** The original idea, in my words on 2026-10-05: a writer gives a story, the bot asks
questions and gets the story right, then converts it into movie-editing style, suggests where the breaks
come, then builds out each scene. Reader is the first half of that. MoviePOV is the camera half. The
missing middle is the breakdown step, story to scene list to shot list, which is what screenplay
breakdown sheets do by hand today. Each stage can later be trained and improved on its own.

**Why now.** Fall 2026 is my co-op semester with no course deadlines. I opened 19 project threads between
Aug 14 and Oct 5 and shipped 4. I am running one extra project per week on top of the co-op and lab work,
and this one gets two weeks. It needs to end in something a stranger can see.

**What is explicitly out of scope for these two weeks.** The 4D footage rendering. A story has no footage,
so MoviePOV contributes only the shot vocabulary and camera notes. The footage merge is a later week.

## 4. What we are building

Four stages. Each is a separate module. Each reads and writes plain files in `stories/<slug>/` and
nothing else, so any stage can be rerun, swapped or trained alone.

1. **Interview.** One question at a time until the bot can state premise, protagonist, want, obstacle,
   setting, tone, ending and length without guessing. Output `bible.md`. Stops and waits for my sign-off
   before a word of prose is written.
2. **Write.** Prose from the bible, chapter by chapter, Reader's involvement modes kept. Output `story.md`.
3. **Breakdown.** `story.md` to `scenes.json` and a readable `scenes.md`: scene list with location,
   INT/EXT, day/night, characters, props, the beat each scene must land, act breaks with the reason for
   each, and a shot list per scene using a fixed vocabulary (wide, medium, close, POV, angle, movement).
   The format follows real screenplay breakdown sheets, cited in `docs/`.
4. **Build.** One still per shot, narration audio for the scene, and a contact-sheet HTML page that plays
   the audio and steps through the shots. Output `scenes/<n>/`. Local image model if one fits on the Mac,
   otherwise an API I approve first.

**User journey.** Clone, run one command, type a one-line idea, answer the interview, sign off the bible,
wait, open the story folder: bible, prose, scene breakdown, playable contact sheets.

**Definition of done, week 2.** A stranger can do the journey above. One example story folder is checked
in. A GitHub Pages demo shows the contact sheets. A LinkedIn post draft exists in my voice. Nothing is
pushed or posted without my confirmation.

## 5. Goals, in order

1. Week 1: stages 1 to 3 working on one story, one scene built end to end.
2. Week 2: full pipeline on a fresh idea, top three failures fixed, demo shipped.
3. Later, not now: per-character voices, MP3 export, footage stage via Instant4D, training each stage.

Every number reported (timings, costs, counts) must trace to a run or a file. Approximations marked `~`.

## 6. Stack and constraints

- Python. pip and a virtualenv, never Homebrew.
- Apple Silicon Mac, M4, 16GB. Local models first: Qwen3-4B via mlx-lm for text, edge-tts for audio.
- Image generation: check what fits in 16GB first. If an API is needed, state the cost and wait for my go.
- Reuse Reader's `llm.py`, `tts.py`, `story.py` and `prompts.py` rather than rewriting them.
- No CUDA work in these two weeks.

## 7. Repo layout

```
almighty-steven/
  cli.py                      one subcommand per stage, plus `run` for the whole pipeline
  src/almighty/
    interview.py  write.py  breakdown.py  build.py
    llm.py  tts.py            lifted from Reader
  stories/<slug>/
    bible.md  story.md  scenes.json  scenes.md  scenes/<n>/
  docs/
    camera-notes.md           MoviePOV README
    breakdown-references.md   cited screenplay breakdown formats
  context/                    the files listed in section 9
  tests/                      one smoke test per stage
  SETUP-KIT.md                this file
```

## 8. Instructions for Claude in this project

Plan first, then execute. Before running code, installs or file moves: lay out each step, why, what it
changes and how I verify it, then wait for my explicit go. Explain while doing, never report only results.
Never push, commit, send or post without my confirmation. pip and virtualenvs, never Homebrew. Local
models before APIs; any API cost is stated and approved first. Every number traces to a run or a file.
Keep the four stages decoupled: each reads and writes `stories/<slug>/` only. Cite the real-world format
behind any schema you invent. Anything written in my voice: no em dashes, no "helps me" framing, short
grounded sentences, see `context/rules/voice.md`.

## 9. Knowledge files to upload

Copy these into `context/` and upload the folder, or attach them one by one.

| Copy to | From | Why |
|---|---|---|
| context/reader/README.md | ~/Reader/README.md | how the generator runs today |
| context/reader/prompts.py | ~/Reader/app/prompts.py | prose and premise prompts, stages 1 and 2 grow from these |
| context/reader/story.py | ~/Reader/app/story.py | story JSON tree, character bible with `voice` field |
| context/reader/tts.py, llm.py | ~/Reader/app/ | fallback chain and model loader, reuse not rewrite |
| context/reader/example-story.json | ~/Reader/stories/2e526ff980/story.json | one real story for stage 3 on day one |
| context/moviepov/camera-notes.md | ~/MoviePOV/README.md | shot vocabulary, Instant4D decision |
| context/memory/story-reader.md | ~/.claude/projects/-Users-shreyamendi-Reader/memory/project-story-reader.md | decisions already made |
| context/memory/moviepov-status.md | ~/.claude/projects/-Users-shreyamendi-MoviePOV/memory/project-moviepov-status.md | landscape verdict, why footage waits |
| context/rules/CLAUDE.md | ~/.claude/CLAUDE.md | my working rules |
| context/rules/voice.md | ~/.claude/projects/-Users-shreyamendi/memory/shreya-voice.md | for the README and the post |

Skip: Reader's `.venv`, `static/`, the regency Colab notebook; MoviePOV's DAVIS zip and Colab notebook.

## 10. First task to give it

"Read SETUP-KIT.md and everything in context/. Restate in one page what we are building, what already
exists, and what the four stages read and write. Then plan Stage 1, the interview, as in section 4, and
wait for my go." After that, the stage prompts: Stage 1 interview, Stage 2 and 3 breakdown, Stage 4 build
one scene, week 2 full run and fixes, week 2 ship.

## 11. Decisions still mine

- Image model for stage 4: local or API.
- Whether the interview runs in the existing Reader web UI or on the command line first.
- Which of Reader's four involvement modes survive into stage 2.
- The order of stage 3 and stage 4 within week 1.
