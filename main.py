"""
Almighty Steven, the app: idea in, interview, story card, script, shot list, film.

A local FastAPI server and a hand-written front end (studio/). The routes are thin; the work is in
scripts/producer/ (the story desk drives the same story functions as the command line).

    .venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8611

Settings, all from the environment (the app never reads .env itself):
    ANTHROPIC_API_KEY   set it to use Claude for real (`set -a && source .env && set +a` first)
    STEVEN_REHEARSAL=1  a scripted stand-in plays Claude: $0, placeholder words, nothing written to data/outputs
    STEVEN_HOME         where data/ and models/ are read from (default: this folder)
    STEVEN_STORIES      where stories are read and written (default: STEVEN_HOME/stories)

Heavy generation (stills, clips, the film) runs on Colab; the app plays what is cached for a story.
Trailer frames are unlicensed, so no route ever serves one: a shot's reference shows as its depth map
or pose image only.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from scripts.producer import plain_words
from scripts.producer.desk import CLAUDE_WORDS, Busy, NotFound, Settings, StoryDesk
from scripts.story import interview

ROOT = Path(__file__).resolve().parent
STUDIO = ROOT / "studio"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")


class NewStory(BaseModel):
    idea: str = Field(max_length=2000)
    mode: str = "live_action"
    length: str = "one_scene"
    tone: str = Field(default="", max_length=200)
    genres: list[str] = []
    audience: str = "all ages"
    premises: int = 4


class PastedScript(BaseModel):
    fountain: str = Field(max_length=200_000)
    title: str = Field(default="", max_length=120)
    mode: str = "live_action"
    length: str = "one_scene"


class Pick(BaseModel):
    choices: list[int]
    note: str = Field(default="", max_length=2000)


class Answer(BaseModel):
    text: str = Field(default="", max_length=4000)


class Scene(BaseModel):
    fountain: str = Field(max_length=100_000)


class Plan(BaseModel):
    by_rules: bool = False


def create_app(desk: StoryDesk | None = None) -> FastAPI:
    desk = desk or StoryDesk(Settings.from_env())
    app = FastAPI(title="Almighty Steven", docs_url=None, redoc_url=None)
    app.state.desk = desk

    @app.exception_handler(NotFound)
    async def not_found(_: Request, exc: NotFound):
        return JSONResponse({"detail": "There is no story by that name."}, status_code=404)

    @app.exception_handler(Busy)
    async def busy(_: Request, exc: Busy):
        return JSONResponse({"detail": "Still working on the last step. Give it a moment."}, status_code=409)

    @app.exception_handler(ValueError)
    async def bad_input(_: Request, exc: ValueError):
        return JSONResponse({"detail": plain_words.failure_words(exc)}, status_code=400)

    # --- pages ----------------------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STUDIO / "index.html")

    app.mount("/studio", StaticFiles(directory=STUDIO), name="studio")

    # --- stories --------------------------------------------------------------------------------

    @app.get("/api/status")
    def status():
        return {"claude": desk.s.claude, "words": CLAUDE_WORDS[desk.s.claude],
                "options": {"modes": list(interview.MODES), "lengths": list(interview.LENGTHS),
                            "genres": list(interview.GENRES), "audiences": list(interview.AUDIENCES)}}

    @app.get("/api/stories")
    def stories():
        return desk.list()

    @app.post("/api/stories")
    def new_story(body: NewStory):
        slug = desk.create(body.idea, mode=body.mode, length=body.length, tone=body.tone, genres=body.genres,
                           audience=body.audience, premises=body.premises)
        return desk.view(slug)

    @app.post("/api/scripts")
    def new_from_script(body: PastedScript):
        slug = desk.from_script(body.fountain, body.title, body.mode, body.length)
        return desk.view(slug)

    @app.get("/api/stories/{slug}")
    def story(slug: str):
        return desk.view(slug)

    @app.post("/api/stories/{slug}/more")
    def more(slug: str):
        desk.more(slug)
        return desk.view(slug)

    @app.post("/api/stories/{slug}/pick")
    def pick(slug: str, body: Pick):
        desk.pick(slug, body.choices, body.note)
        return desk.view(slug)

    @app.post("/api/stories/{slug}/answer")
    def answer(slug: str, body: Answer):
        desk.answer(slug, body.text)
        return desk.view(slug)

    @app.post("/api/stories/{slug}/card")
    def card(slug: str):
        desk.card(slug)
        return desk.view(slug)

    @app.post("/api/stories/{slug}/write")
    def write(slug: str):
        desk.write(slug)
        return desk.view(slug)

    @app.post("/api/stories/{slug}/scenes/{scene_id}")
    def paste_scene(slug: str, scene_id: str, body: Scene):
        desk.paste_scene(slug, scene_id, body.fountain)
        return desk.view(slug)

    @app.post("/api/stories/{slug}/plan")
    def plan(slug: str, body: Plan | None = None):
        desk.plan(slug, by_rules=bool(body and body.by_rules))
        return desk.view(slug)

    @app.post("/api/stories/{slug}/framing")
    def framing(slug: str):
        result = desk.grade_framing(slug)
        return {**result, "story": desk.view(slug)}

    # --- pictures and video (cached results only) -----------------------------------------------

    @app.get("/api/reference/{ref_id}/depth")
    def reference_depth(ref_id: str):
        path = desk.board.depth_path(ref_id)
        if path is None:
            raise HTTPException(404, "No depth map for this reference.")
        return FileResponse(path, media_type="image/png")

    @app.get("/api/reference/{ref_id}/pose")
    def reference_pose(ref_id: str):
        png = desk.board.pose_png(ref_id)
        if png is None:
            raise HTTPException(404, "No pose for this reference.")
        return Response(png, media_type="image/png")

    @app.get("/media/{slug}/still/{shot_id}")
    def still(slug: str, shot_id: str):
        path = desk.screening.still(_slug(slug), shot_id)
        if path is None:
            raise HTTPException(404, "No still for this shot yet.")
        return FileResponse(path)

    @app.get("/media/{slug}/clip/{shot_id}")
    def clip(slug: str, shot_id: str):
        path = desk.screening.clip(_slug(slug), shot_id)
        if path is None:
            raise HTTPException(404, "No clip for this shot yet.")
        return FileResponse(path)

    @app.get("/media/{slug}/film/{name}")
    def film(slug: str, name: str):
        path = desk.screening.film(_slug(slug), name)
        if path is None:
            raise HTTPException(404, "No film by that name.")
        return FileResponse(path, media_type="video/mp4")

    def _slug(slug: str) -> str:
        if not desk.exists(slug):
            raise NotFound(slug)
        return slug

    return app


app = create_app()
