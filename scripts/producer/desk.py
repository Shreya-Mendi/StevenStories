"""
The story desk: everything the app does to a story, as plain Python the routes in main.py call.

It drives the same functions as the command line (scripts/story/make_story.py): interview.pitch, pick,
next_questions, answer, story_card; screenplay.write_all; shot_plan.plan_scene and assemble_story; and it
saves with make_story.save, so a story started in the app and one started on the command line are the
same files (stories/<slug>/state.json, story.json, and data/outputs/story_<slug>_run.json).

Claude, three ways (Settings.claude):
  connected  ANTHROPIC_API_KEY is in the environment: real calls, priced by the ledger, run JSON written
  rehearsal  STEVEN_REHEARSAL=1: the scripted stand-in (rehearsal.py), $0, nothing written to data/outputs
  offline    neither: every Claude step fails with a plain message and offers its fallback

Fallbacks (docs/plan.md, App): a script you paste when Claude cannot write, a shot plan by rules when
Claude cannot plan. Steps that call Claude run in a background thread (one at a time per story) and the
browser polls; tests run them inline.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from scripts.producer import fallbacks, plain_words
from scripts.producer.framing import FramingCheck
from scripts.producer.references import ReferenceBoard
from scripts.producer.screening import Screening
from scripts.story import interview, make_story, screenplay, shot_plan
from scripts.story.claude import Call, Ledger
from scripts.writer.fountain import parse_fountain

ROOT = Path(__file__).resolve().parents[2]
SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")   # the rule make_story.story_dir enforces
log = logging.getLogger("steven.desk")

BUSY_WORDS = {
    "pitch": "Claude is pitching premises.",
    "questions": "Claude is reading your answers.",
    "card": "Claude is writing the story card.",
    "write": "Claude is writing the script.",
    "plan": "Claude is planning the shots.",
    "plan_by_rules": "Making a simple shot plan by rules.",
}


class ClaudeOffline(RuntimeError):
    """No API key and no rehearsal: Claude steps cannot run."""


class Busy(RuntimeError):
    pass


class NotFound(KeyError):
    pass


@dataclass
class Settings:
    home: Path       # data/ and models/ are read from here
    stories: Path    # stories are read and written here
    claude: str      # connected | rehearsal | offline
    inline: bool = False   # run Claude steps inside the request (tests) instead of a thread

    @classmethod
    def from_env(cls) -> "Settings":
        home = Path(os.environ.get("STEVEN_HOME") or ROOT)
        stories = Path(os.environ.get("STEVEN_STORIES") or home / "stories")
        if os.environ.get("STEVEN_REHEARSAL") == "1":
            claude = "rehearsal"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            claude = "connected"
        else:
            claude = "offline"
        return cls(home=home, stories=stories, claude=claude)

    @property
    def record_runs(self) -> bool:
        """Only real calls write data/outputs/story_<slug>_run.json; rehearsal numbers never do."""
        return self.claude == "connected"


CLAUDE_WORDS = {
    "connected": "Claude is connected. Each step shows what it cost.",
    "rehearsal": "Rehearsal mode: a scripted stand-in plays Claude, so the words are placeholders and "
                 "nothing is spent.",
    "offline": "Claude is not connected on this machine. You can open saved stories, paste your own script, "
               "and make a shot plan by rules.",
}


class StoryDesk:
    def __init__(self, settings: Settings, client_factory=None, examples_factory=None, corpus_factory=None):
        self.s = settings
        self.s.stories.mkdir(parents=True, exist_ok=True)
        self.screening = Screening(settings.home, settings.stories)
        self.board = ReferenceBoard(settings.home, settings.stories)
        self.framing = FramingCheck(settings.home, settings.stories)
        self._client_factory = client_factory
        self._examples_factory = examples_factory
        self._corpus_factory = corpus_factory
        self._corpus_cache: tuple | None = None
        self._jobs: dict[str, dict] = {}
        self._errors: dict[str, dict] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        if self.s.record_runs:
            make_story.STORIES = self.s.stories   # make_story.save writes state.json under this folder

    # --- Claude and the screenplay library ----------------------------------------------------

    def client(self):
        if self._client_factory is not None:
            return self._client_factory()
        if self.s.claude == "rehearsal":
            from scripts.producer.rehearsal import rehearsal_client
            return rehearsal_client()
        if self.s.claude == "connected":
            import anthropic
            return anthropic.Anthropic()
        raise ClaudeOffline("Claude is not connected")

    def examples(self):
        """The index of acclaimed scenes the writer is shown 3 of. Rehearsal uses 3 made-up scenes."""
        if self._examples_factory is not None:
            return self._examples_factory()
        if self.s.claude == "rehearsal":
            from scripts.producer.rehearsal import rehearsal_examples
            return rehearsal_examples()
        from scripts.writer.genres import GENRES_RAW
        # GENRES_RAW is relative to the working folder, as fetch_genres reads it; without it that function
        # would query Wikidata, so the app never calls it then.
        if not (screenplay.SCENES.is_file() and GENRES_RAW.is_file()):
            raise ValueError("the screenplay library is not on this machine, so Claude cannot be shown "
                             "example scenes; paste your own scene instead")
        return screenplay.scene_index()

    def corpus(self):
        """8-word runs of every acclaimed train scene, for the copy rate; None when not on this machine."""
        if self._corpus_factory is not None:
            return self._corpus_factory()
        cache = self.s.home / "data" / "processed" / "writer" / "ngram8_acclaimed_train.npy"
        if not cache.is_file():
            return None
        stamp = cache.stat().st_mtime_ns
        if self._corpus_cache is None or self._corpus_cache[0] != stamp:
            self._corpus_cache = (stamp, screenplay.corpus_ngrams(cache=cache))
        return self._corpus_cache[1]

    # --- files ----------------------------------------------------------------------------------

    def _dir(self, slug: str) -> Path:
        if not SLUG.match(slug or ""):
            raise NotFound(slug)
        return self.s.stories / slug

    def exists(self, slug: str) -> bool:
        return SLUG.match(slug or "") is not None and (self.s.stories / slug / "state.json").is_file()

    def load(self, slug: str) -> tuple[dict, Ledger]:
        path = self._dir(slug) / "state.json"
        if not path.is_file():
            raise NotFound(slug)
        for attempt in range(5):   # a save may be mid-write while the browser polls
            try:
                state = json.loads(path.read_text())
                break
            except json.JSONDecodeError:
                if attempt == 4:
                    raise
                time.sleep(0.05)
        return state, Ledger([Call(**c) for c in state.get("calls", [])])

    def save(self, slug: str, state: dict, ledger: Ledger):
        if self.s.record_runs and ledger.calls:
            make_story.save(slug, state, ledger)   # state.json + data/outputs/story_<slug>_run.json
            return
        d = self._dir(slug)
        d.mkdir(parents=True, exist_ok=True)
        state["calls"] = ledger.rows()
        tmp = d / "state.json.tmp"
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(d / "state.json")

    def new_slug(self, text: str) -> str:
        words = re.findall(r"[a-z0-9]+", text.lower())[:4] or ["story"]
        base = "-".join(words)[:40].strip("-") or "story"
        slug, k = base, 2
        while (self.s.stories / slug).exists():
            slug, k = f"{base}-{k}", k + 1
        return slug

    # --- running steps --------------------------------------------------------------------------

    def _lock(self, slug: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(slug, threading.Lock())

    def _run(self, slug: str, step: str, work, prepare=None, fallback: str | None = None):
        """prepare(state) runs now (bad input raises ValueError for a 400); work(state, ledger) calls Claude,
        in a thread unless inline. The state is saved after each, failure or not, so no call goes unbilled."""
        lock = self._lock(slug)
        if not lock.acquire(blocking=False):
            raise Busy(slug)
        try:
            state, ledger = self.load(slug)
            if prepare is not None:
                prepare(state)
                self.save(slug, state, ledger)
        except BaseException:
            lock.release()
            raise
        self._errors.pop(slug, None)
        self._jobs[slug] = {"step": step, "started": time.time()}

        def go():
            try:
                try:
                    work(state, ledger)
                finally:
                    self.save(slug, state, ledger)
            except Exception as e:   # the product keeps working: say what failed and what to do instead
                log.exception("step %s failed for %s", step, slug)
                self._errors[slug] = {"step": step, "words": plain_words.failure_words(e), "fallback": fallback}
            finally:
                self._jobs.pop(slug, None)
                lock.release()

        if self.s.inline:
            go()
        else:
            threading.Thread(target=go, name=f"steven-{slug}-{step}", daemon=True).start()

    def _after_questions(self, state: dict, ledger: Ledger):
        """The next question round, or the story card once Claude says the story is pinned down."""
        c = self.client()
        if not interview.next_questions(c, state, ledger):
            interview.story_card(c, state, ledger)

    # --- the steps --------------------------------------------------------------------------------

    def create(self, idea: str, *, mode="live_action", length="one_scene", tone="", genres=(), audience="all ages",
               premises=4, slug: str | None = None) -> str:
        if not idea.strip():
            raise ValueError("write your idea first")
        state = interview.new_state(idea, mode=mode, length=length, tone=tone, genres=list(genres),
                                    audience=audience, n_premises=premises)
        slug = slug or self.new_slug(idea)
        if not SLUG.match(slug):
            raise ValueError("story names use lowercase letters, digits, - and _ only")
        if self.exists(slug):
            raise ValueError(f"there is already a story called {slug}")
        self.save(slug, state, Ledger())
        self.more(slug)
        return slug

    def more(self, slug: str):
        self._run(slug, "pitch", lambda st, lg: interview.pitch(self.client(), st, lg), fallback="paste_script")

    def pick(self, slug: str, choices: list[int], note: str = ""):
        def prepare(st):
            if st.get("written"):
                raise ValueError("this story already has a script; start a new story to pick again")
            interview.pick(st, [int(c) for c in choices], note)
        self._run(slug, "questions", self._after_questions, prepare=prepare)

    def answer(self, slug: str, text: str):
        self._run(slug, "questions", self._after_questions, prepare=lambda st: interview.answer(st, text))

    def card(self, slug: str):
        """Write the story card now; an open question round takes the suggested answers."""
        def prepare(st):
            if not st.get("picked"):
                raise ValueError("pick a premise first")
            if st["rounds"] and not st["rounds"][-1].get("answer"):
                interview.answer(st, "")
        self._run(slug, "card", lambda st, lg: interview.story_card(self.client(), st, lg), prepare=prepare)

    def write(self, slug: str):
        def prepare(st):
            if not st.get("story"):
                raise ValueError("there is no story card yet")

        def work(st, lg):
            st["written"] = screenplay.write_all(self.client(), st["story"], lg, index=self.examples(),
                                                 ngrams=self.corpus())
            st["shots"] = None   # a new script makes the old shot list stale
        self._run(slug, "write", work, prepare=prepare, fallback="paste_scene")

    def paste_scene(self, slug: str, scene_id: str, fountain: str):
        """The writer's own scene for one scene of the card, measured like a written one. No Claude."""
        if not fountain.strip():
            raise ValueError("paste a scene first")

        def prepare(st):
            scenes = {s["scene_id"]: s for s in (st.get("story") or {}).get("scenes", [])}
            if scene_id not in scenes:
                raise ValueError(f"there is no scene {scene_id} on the story card")
            w = fallbacks.measure_scene(fountain, scenes[scene_id], self.corpus())
            written = [x for x in (st.get("written") or []) if x["scene_id"] != scene_id] + [w]
            order = list(scenes)
            st["written"] = sorted(written, key=lambda x: order.index(x["scene_id"]))
            st["shots"] = None
        self._run(slug, "paste", lambda st, lg: None, prepare=prepare)

    def from_script(self, fountain: str, title: str = "", mode: str = "live_action", length: str = "one_scene") -> str:
        """A story straight from a pasted script, with no interview and no Claude."""
        if mode not in interview.MODES:
            raise ValueError(f"mode must be one of {interview.MODES}")
        card, texts = fallbacks.card_from_script(fountain, title, mode)
        state = interview.new_state(f"(pasted script) {card['title']}", mode=mode, length=length)
        state["story"] = card
        corpus = self.corpus()
        state["written"] = [fallbacks.measure_scene(t, s, corpus) for t, s in zip(texts, card["scenes"])]
        slug = self.new_slug(card["title"])
        self.save(slug, state, Ledger())
        return slug

    def plan(self, slug: str, by_rules: bool = False):
        def prepare(st):
            if not st.get("written"):
                raise ValueError("there is no script yet")

        def work(st, lg):
            scenes = {s["scene_id"]: s for s in st["story"]["scenes"]}
            shots = []
            for w in st["written"]:
                scene = scenes[w["scene_id"]]
                if by_rules:
                    shots += fallbacks.plan_by_rules(st["story"], scene, w["fountain"])
                else:
                    shots += shot_plan.plan_scene(self.client(), st["story"], scene, w["fountain"],
                                                  st["preferences"]["length"], lg)
            st["shots"] = shots
            st["shot_plan_by"] = "rules" if by_rules else "claude"
            story = shot_plan.assemble_story(st, st["written"], shots)
            (self._dir(slug) / "story.json").write_text(json.dumps(story, indent=2))
        self._run(slug, "plan_by_rules" if by_rules else "plan", work, prepare=prepare,
                  fallback=None if by_rules else "plan_by_rules")

    def grade_framing(self, slug: str) -> dict:
        """Run the framing check on every still that has no current grade."""
        state, _ = self.load(slug)
        mode = state["preferences"]["mode"]
        stills = {s["id"]: p for s in state.get("shots") or [] if (p := self.screening.still(slug, s["id"]))}
        if not stills:
            return {"graded": 0, "words": "There are no stills to check yet."}
        if self.framing.checkpoint(mode) is None:
            return {"graded": 0, "words": "The framing check is not available on this machine."}
        try:
            cache = self.framing.grade_story(slug, mode, stills)
        except Exception:
            log.exception("framing check failed for %s", slug)
            return {"graded": 0, "words": "The framing check could not run this time. The shot list still works."}
        return {"graded": sum(sid in cache for sid in stills), "words": None}

    # --- what the browser sees ------------------------------------------------------------------

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.s.stories.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True) \
                if self.s.stories.is_dir() else []:
            if not (SLUG.match(d.name) and (d / "state.json").is_file()):
                continue
            try:
                state, ledger = self.load(d.name)
            except Exception:
                continue
            out.append({"slug": d.name, "title": _title(state), "stage": _stage(state),
                        "mode": state["preferences"]["mode"], "cost": plain_words.money(ledger.dollars),
                        "idea": state["idea"], "busy": d.name in self._jobs})
        return out

    def view(self, slug: str) -> dict:
        state, ledger = self.load(slug)
        prefs = state["preferences"]
        calls = state.get("calls", [])
        story = state.get("story")
        cards = {s["scene_id"]: s.get("card") for s in (story or {}).get("scenes", [])}
        job = self._jobs.get(slug)
        premises, n = [], 0
        for b, batch in enumerate(state["batches"]):
            for p in batch:
                n += 1
                premises.append({"n": n, "batch": b + 1, **p})
        rounds = state.get("rounds") or []
        scenes = []
        for w in state.get("written") or []:
            page = parse_fountain(w["fountain"])
            scenes.append({"scene_id": w["scene_id"], "heading": w["heading"], "fountain": w["fountain"],
                           "page_heading": page["heading"], "elements": page["elements"],
                           "source": w.get("source", "claude"),
                           "checks": plain_words.script_checks(w, cards.get(w["scene_id"])),
                           "examples": [_film_name(e["film"]) for e in w.get("examples") or []]})
        shots = self._shots_view(slug, state)
        films = self.screening.films(slug)
        return {
            "slug": slug, "idea": state["idea"], "preferences": prefs, "title": _title(state),
            "stage": _stage(state), "claude": self.s.claude,
            "busy": {"step": job["step"], "words": BUSY_WORDS.get(job["step"], "Working."),
                     "seconds": round(time.time() - job["started"])} if job else None,
            "error": self._errors.get(slug),
            "premises": premises,
            "picked": state.get("picked") and {"choices": state["picked"]["choices"], "note": state["picked"]["note"],
                                               "titles": [p["title"] for p in state["picked"]["premises"]]},
            "rounds": rounds, "open_round": bool(rounds and not rounds[-1].get("answer")),
            "rounds_left": interview.MAX_ROUNDS - len(rounds),
            "card": story, "voices": interview.VOICES,
            "scenes": scenes,
            "shots": shots,
            "shots_summary": plain_words.shots_summary(state["shots"]) if state.get("shots") else None,
            "shot_plan_by": state.get("shot_plan_by", "claude") if state.get("shots") else None,
            "framing_track_record": self.framing.track_record(prefs["mode"]),
            "framing_available": self.framing.checkpoint(prefs["mode"]) is not None,
            "references_found": any(s["reference"] for s in shots),
            "films": [{"name": f["name"], "label": f["label"], "url": f"/media/{slug}/film/{f['name']}"} for f in films],
            "cost": plain_words.cost_summary(calls),
            "step_costs": {label: plain_words.step_cost(calls, label)
                           for label in ("Premises", "Questions", "Story card", "Script", "Shot plan")},
        }

    def _shots_view(self, slug: str, state: dict) -> list[dict]:
        refs = self.board.for_story(slug)
        mode = state["preferences"]["mode"]
        checker = self.framing.checkpoint(mode) is not None
        graded = self.framing.cached(slug)
        out = []
        for s in state.get("shots") or []:
            still = self.screening.still(slug, s["id"])
            clip = self.screening.clip(slug, s["id"])
            r = refs.get(s["id"])
            reference = None
            if r:
                reference = {"ref_id": r["ref_id"],
                             "depth_url": f"/api/reference/{r['ref_id']}/depth" if self.board.depth_path(r["ref_id"]) else None,
                             "pose_url": f"/api/reference/{r['ref_id']}/pose" if self.board.has_pose(r["ref_id"]) else None,
                             "words": plain_words.reference_words(r["fallback"], r["candidates"], s["scale"])}
            framing = self.framing.words(graded, s, still)
            if still is None:
                framing_state = "no_still"
            elif framing is not None:
                framing_state = "done"
            else:
                framing_state = "pending" if checker else "unavailable"
            out.append({**s, "size_words": plain_words.SIZE_WORDS[s["scale"]],
                        "move_words": plain_words.MOVE_WORDS.get(s["camera_move"], s["camera_move"]),
                        "still_url": f"/media/{slug}/still/{s['id']}" if still else None,
                        "clip_url": f"/media/{slug}/clip/{s['id']}" if clip else None,
                        "reference": reference, "framing": framing, "framing_state": framing_state})
        return out


def _title(state: dict) -> str:
    if state.get("story"):
        return state["story"]["title"]
    if state.get("picked"):
        return " + ".join(p["title"] for p in state["picked"]["premises"])
    idea = state["idea"]
    return idea if len(idea) <= 60 else idea[:57].rsplit(" ", 1)[0] + "..."


def _stage(state: dict) -> str:
    if state.get("shots"):
        return "shots"
    if state.get("written"):
        return "script"
    if state.get("story"):
        return "card"
    if state.get("picked"):
        return "questions"
    return "premises"


def _film_name(film: str) -> str:
    """'Home Alone_1990' -> 'Home Alone (1990)'."""
    m = re.match(r"^(.*)_(\d{4})$", film)
    return f"{m.group(1)} ({m.group(2)})" if m else film
