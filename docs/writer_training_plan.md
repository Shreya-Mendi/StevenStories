# Writer training plan (Stage 2, steps 3 and 4 of `docs/writer_plan.md`)

Drafted 2026-12-10. Nothing here runs until Shreya says go. Verified facts are marked (verified) with
their source; estimates are marked (inferred) and get replaced by measured numbers from the gate step.

## What gets trained, in one paragraph

A base instruct model learns to write a scene in Fountain from a scene card, given the story and the
scene before it. Three tiers on the same base model, scored on the same test cards with the same n:
**naive** (the base model zero-shot), **retrieval** (the same model shown the 3 most similar acclaimed
scenes from train), **fine-tuned** (LoRA on the packed acclaimed scenes). The focused experiment asks
whether 6,000 packs from acclaimed films beat 6,000 packs from all films.

## Step 0: data reaches Colab

The writer data is ~313 MB (verified: `train_scenes.parquet` 208 MB, `films.jsonl` 56 MB, val and test
scenes 49 MB, packs 0.6 MB), too big for the code zip.
- **Pick:** push `data/processed/writer/` to the private repo `ShreyaMendi/almighty-steven-runs` under
  `data/writer/` once, from the Mac, with Shreya's own Hugging Face login; the Colab stage downloads it
  and checks every file's sha256 against a manifest written on the Mac.
- Alternative: a second zip uploaded through Colab's Files panel (no Mac login needed, slower upload).
- MovieSum is CC BY-NC 4.0, so the data and every adapter trained on it stay in the private repo.

## Step 1: base-model bake-off on val (zero-shot, no training)

| Candidate | Params (verified, HF API) | License (verified) | How it would be fine-tuned on a 40 GB A100 (inferred) |
|---|---|---|---|
| Qwen/Qwen3.5-9B | 9.7B | Apache 2.0 | bf16 LoRA, gradient checkpointing |
| google/gemma-4-12B-it | 12.0B | Apache 2.0 | bf16 LoRA, gradient checkpointing (tight) |
| Qwen/Qwen3.6-27B | 27.8B | Apache 2.0 | 4-bit QLoRA, about 3x slower per token |

- **Metric 1, negative log-likelihood per word** of the real val scene given the real context (system,
  story header, previous scene, card). Per word, not per token, so models with different tokenizers
  compare fairly. Lower means the model already expects writing like the acclaimed scripts. Run on
  300 seeded val packs. This is deterministic and cheap: forward passes only.
- **Metric 2, format validity** on 60 generated val scenes: `parse_fountain` returns no errors and the
  heading matches the card.
- **Rule:** best NLL per word among models whose format validity is at least 80%; if the gate step
  measures that the winner cannot finish the full run inside ~3 h, take the next model.
- **Known risk (verified):** both families are published as multimodal checkpoints (`image-text-to-text`,
  `any-to-any`). Step 1 is also where text-only loading is proven; a model that cannot be loaded as a
  text model with LoRA on its language layers is out.

## Step 2: the three tiers

| Tier | What it is | Course concept |
|---|---|---|
| Naive | Bake-off winner, zero-shot, the same chat as training | "The model before fine tuning" |
| Retrieval | Same model; the user turn adds the 3 most similar acclaimed train scenes as examples, found by TF-IDF cosine over card text (heading, location, opening line, genre). Capped at ~1,500 tokens of examples | Classical retrieval, in-context learning, conditioning without training |
| Fine-tuned | LoRA on the packed acclaimed train scenes (4 scenes per example, loss on scenes only) | Transfer learning with parameter-efficient fine-tuning |

**LoRA settings:** rank 16, alpha 32, dropout 0.05, on every linear layer of the language model
(attention q, k, v, o and MLP gate, up, down). The base weights stay frozen; LoRA learns a low-rank
update W + BA with r = 16, under 1% of the parameters (exact count reported). Effective batch 16
packs, max length 4,608 tokens (pack p99 is 4,097, verified), longer packs are truncated and counted.
Loss masking is our own code: assistant spans only, built from the tokenizer's chat template and unit
tested on CPU with a tiny randomly initialised model, so no library default can silently train on the
prompt.

**Training steps, each a resumable step in a new `run_writer(STORE)` driver:**
1. **Gate:** 200 packs, 1 pass; training loss must fall and val NLL must beat the naive tier, or the
   stage stops. The gate also measures tokens per second, which sets how many packs fit in ~3 h.
2. **Learning-rate sweep:** 5e-5, 1e-4, 2e-4, 150 steps each on a fixed 2,400-pack subset, chosen by
   val NLL on 300 val packs (learning rate is the hyperparameter that matters most).
3. **Full run:** the chosen learning rate, cosine decay with warmup, one pass over 6,000 seeded acclaimed
   packs (~12.7M tokens, inferred from the 2,122-token median), val NLL every 50 steps, early stopping,
   best adapter pushed to the private repo with its sha256.
4. **Focused experiment arm:** the same config and step count on 6,000 packs drawn from all train films.

Time (inferred, replaced by the gate's measurement): ~2 to 3 h per full run for the 9.7B model, so the
stage spans two Colab sessions. Session 1: data, bake-off, gate, sweep, acclaimed run. Session 2:
all-films run, test generation, judging, evaluation.

## Step 3: evaluation on test

**Test set:** 300 seeded scene cards from the 73 acclaimed test films (at most 5 per film, previous
scene present, stratified by the short / medium / long bucket). Every tier and both fine-tuned arms
write a scene for the same 300 cards from the same real context. Same split, same n.

| Metric | Why it is the right one | Role |
|---|---|---|
| **Judge fool rate:** a judge sees the generated scene and the real scene for the same card, order swapped across two trials, and picks the real one. Fool rate = 1 minus judge accuracy; 50% means indistinguishable | Measures the thing we want, writing like an acclaimed film, without a gold reference text | Headline |
| **NLL per word** of the real test scenes | Deterministic, no judge in the loop; how well the model predicts real acclaimed writing | Selection (val) and second test metric |
| **Format validity** | The video stack can only use a scene that parses | Hard requirement |
| **Card fidelity:** every card speaker has a cue, heading matches, length within its bucket | The writer has to follow the outline it is given | Secondary |
| **Copying check:** share of generated 8-word sequences found verbatim in the training scenes | A writer trained on real screenplays must not regurgitate them; this is the ethics number | Reported for every tier |

**The judge:** a model from the other family than the winner, the largest that fits 40 GB at 8-bit
(Gemma 4 31B if the writer is Qwen, Qwen3.6-27B if the writer is Gemma). It is never one of the
writers. **Instrument check before it is trusted,** like the ShotVL replication: on val, the judge must
pick the real scene over the naive tier at least 70% of the time in both orders. If it cannot tell
naive output from real screenplays, its fool rates mean nothing and the table is not reported.

**Error analysis:** 5 specific failures per tier with a cause and a mitigation, chosen from the
lowest-scoring cards; Shreya reads 5 scenes per tier blind (tier names hidden).

## Step 4: what gets saved

- LoRA adapters (~100 to 300 MB each, inferred) plus sha256, in the private repo; a smoke test loads the
  adapter the app uses.
- `data/outputs/writer_*.json` for the bake-off, gate, sweep, both runs and the test comparison, each
  with seed, code hash, n, split and timing; paper tables generated from them by `make_figures.py`.
- Every generated test scene with its card, so any number can be traced to the text behind it.

## Build order on the Mac before any A100 time (each piece tested on CPU)

1. `scripts/writer/manifest.py` + upload of the data to the private repo (step 0, needs Shreya's login).
2. `scripts/writer/chat_data.py`: render packs, tokenize with the chat template, assistant-only labels.
3. `scripts/writer/score.py`: NLL per word, format validity, card fidelity, copying check.
4. `scripts/writer/retrieval.py`: the TF-IDF card index for the retrieval tier.
5. `scripts/writer/train_lora.py`: gate, sweep, full run (HF Trainer + PEFT).
6. `scripts/writer/generate.py` and `scripts/writer/judge.py`.
7. `run_writer(STORE)` in `scripts/colab_run.py` and a writer section in the Colab notebook, proven end
   to end on CPU with a tiny model, including a resume on a fresh machine.

## Open questions for Shreya

1. Data to Colab: push to the private HF repo from the Mac (pick), or a second zip uploaded in Colab?
2. Candidates: the three above, or drop Qwen3.6-27B to keep session 1 shorter?
3. The 6,000-pack budget per run (about a third of the acclaimed packs): keep, or let the gate's
   measured speed set it?
