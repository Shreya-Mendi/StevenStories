"""
Write stage: each scene card from the story card -> one Fountain scene, written by Claude with the 3
nearest acclaimed MovieSum scenes in its context.

Course concept: retrieval-augmented in-context learning, the "conditioned without training" tier of the
writer plan. scripts/writer/retrieval.CardIndex ranks the 65,045 acclaimed train scenes by TF-IDF cosine
similarity between scene cards (word 1-2 grams, sublinear tf), and the top 3 (up to 900 words) go in the
prompt as craft and format examples.

Every scene is measured with the writer's own metrics (scripts/writer/score.py):
  - format validity: parses as Fountain, heading matches the card; one repair call if not
  - card fidelity: card speakers got a cue, heading match, length bucket match
  - copy rate: share of the scene's 8-word sequences found verbatim in (a) the 3 example scenes it was
    shown and (b) all acclaimed train scenes. This is the ethics number: writing conditioned on real
    screenplays must not reproduce them.

Claude Opus 5.5 at effort high: the scene is the creative step of the pipeline.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.story.claude import Ledger, StoryError, ask
from scripts.writer.fountain import parse_fountain
from scripts.writer.pack import SYSTEM as WRITER_SYSTEM
from scripts.writer.pack import render_card
from scripts.writer.retrieval import CardIndex
from scripts.writer.score import NGramIndex, card_fidelity, clean, format_validity

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "data" / "processed" / "writer" / "train_scenes.parquet"
NGRAM_CACHE = ROOT / "data" / "processed" / "writer" / "ngram8_acclaimed_train.npy"
EFFORT = "high"
TAIL_LINES = 4

SYSTEM = WRITER_SYSTEM + """

This film is made from generated images, with each character's lines voiced over the shots. So:
- The first line is the scene heading exactly as it is on the card.
- Character cues are the character keys given in the cast list, exactly (JUNO).
- Action lines say what we see, in the present tense, plainly. No camera directions (CLOSE ON, ANGLE ON, \
WE SEE) and no transitions (CUT TO:); the shot plan decides the camera later.
- Dialogue lines are short and speakable, one or two sentences each, because each one is voiced over a \
shot. Parentheticals only when the delivery would otherwise be misread.
- Follow the scene card: who speaks, who is there, how it opens, how long it is.
- The example scenes are for craft and format only. Do not copy their lines, names or events.

Return the scene as Fountain text in the "fountain" field, nothing else in it."""

SCHEMA = {"type": "object", "properties": {"fountain": {"type": "string"}}, "required": ["fountain"],
          "additionalProperties": False}


@lru_cache(maxsize=1)
def acclaimed_train(path: str = str(SCENES)) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["film", "imdb_id", "scene_idx", "card", "target", "keep", "acclaimed"])
    return df[df["keep"] & df["acclaimed"]].reset_index(drop=True)


@lru_cache(maxsize=1)
def scene_index() -> CardIndex:
    from scripts.writer.genres import film_genres
    return CardIndex(acclaimed_train(), film_genres())


def corpus_ngrams(cache: Path = NGRAM_CACHE) -> NGramIndex:
    """8-gram hashes of every acclaimed train scene, built once and cached next to the corpus."""
    index = NGramIndex([])
    if cache.exists():
        index.hashes = np.load(cache)
        return index
    index = NGramIndex(acclaimed_train()["target"].tolist())
    np.save(cache, index.hashes)
    return index


def cast_lines(story: dict) -> str:
    return "\n".join(f"- {c['key']}: {c['name']}{', ' + c['title'] if c['title'] else ''}, {c['role']}"
                     for c in story["characters"])


def story_header(story: dict) -> str:
    beats = "\n".join(f"{i + 1}. {b}" for i, b in enumerate(story["beats"]))
    return (f"TITLE: {story['title']}\nGENRE: {', '.join(story['genres']) or 'unknown'}\n"
            f"TONE: {story['tone']}\nCAST (use these keys as cues):\n{cast_lines(story)}\n"
            f"STORY: {story['logline']}\nBEATS:\n{beats}")


def tail(fountain: str, n: int = TAIL_LINES) -> str:
    lines = [ln for ln in fountain.strip().split("\n") if ln.strip()]
    return "\n".join(lines[-n:])


def scene_prompt(story: dict, scene: dict, prev_tail: str, examples: str) -> str:
    before = f"THE SCENE BEFORE ENDS:\n{prev_tail}" if prev_tail else "This is the first scene."
    return (f"{story_header(story)}\n\n{before}\n\n{examples}\n\n{render_card(scene['card'])}\n"
            f"What happens: {scene['summary']}\n\nWrite this scene.")


def neighbor_rows(index: CardIndex, card: dict, genres: list[str]) -> list[dict]:
    return [{"film": index.scenes.at[i, "film"], "scene_idx": int(index.scenes.at[i, "scene_idx"])}
            for i in index.neighbors(card, genres)]


def write_scene(client, story: dict, scene: dict, prev_tail: str, index: CardIndex,
                ledger: Ledger | None = None) -> dict:
    card, genres = scene["card"], story["genres"]
    examples = index.examples_block(card, genres)
    user = scene_prompt(story, scene, prev_tail, examples)
    step = f"write_{scene['scene_id']}"
    out = ask(client, step=step, system=SYSTEM, messages=[{"role": "user", "content": user}], schema=SCHEMA,
              effort=EFFORT, max_tokens=16000, ledger=ledger)
    text = clean(out["fountain"])
    fmt = format_validity(text, card)
    repaired = False
    if not fmt["valid"]:
        problems = list(fmt["errors"])
        if not fmt["heading_match"]:
            problems.append(f"the first line must be the heading exactly: {card['heading']}")
        fix = (user + "\n\nYOUR DRAFT:\n" + text + "\n\nIT HAS THESE FORMAT PROBLEMS:\n"
               + "\n".join(f"- {p}" for p in problems) + "\n\nWrite the corrected scene.")
        out = ask(client, step=step + "_repair", system=SYSTEM, messages=[{"role": "user", "content": fix}],
                  schema=SCHEMA, effort=EFFORT, max_tokens=16000, ledger=ledger)
        text, repaired = clean(out["fountain"]), True
        fmt = format_validity(text, card)
        if not fmt["valid"]:
            raise StoryError(f"{step}: scene still fails the Fountain check after one repair: {fmt}")
    neighbors = neighbor_rows(index, card, genres)
    shown = index.scenes.loc[index.neighbors(card, genres), "target"].tolist()
    return {"scene_id": scene["scene_id"], "heading": card["heading"], "fountain": text, "format": fmt,
            "repaired": repaired, "fidelity": card_fidelity(text, card), "examples": neighbors,
            "copy_rate_examples": NGramIndex(shown).copy_rate(text),
            "elements": len(parse_fountain(text)["elements"])}


def write_all(client, story: dict, ledger: Ledger | None = None, index: CardIndex | None = None,
              ngrams: NGramIndex | None = None, only: list[str] | None = None) -> list[dict]:
    """Every scene in story order, each continuing from the end of the one before."""
    index = index or scene_index()
    written, prev = [], ""
    for scene in story["scenes"]:
        if only and scene["scene_id"] not in only:
            continue
        w = write_scene(client, story, scene, prev, index, ledger)
        if ngrams is not None:
            w["copy_rate_corpus"] = ngrams.copy_rate(w["fountain"])
        written.append(w)
        prev = tail(w["fountain"])
    return written
