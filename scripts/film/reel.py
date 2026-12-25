"""
Film-reel opening and closing cards.

The look is adapted from Shreya's SCAI 2027 film (~/LAW/scai-2027/art/film5.html, its opening reel):
reel.html draws the card in a 1920x1080 page, Playwright drives headless Chromium frame by frame
(render(t) then a screenshot, the way the SCAI film's render.py did), and ffmpeg encodes the PNG stream
to H.264 at the film's size. Cards are cached by their parameters and the template's hash, so a re-cut
only renders a card when its text or size changes.
"""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

REEL_HTML = Path(__file__).with_name("reel.html")
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
DESIGN = (1920, 1080)


def card_params(kind: str, *, title: str, kicker: str = "", sub: str = "", seconds: float,
                fade_in_s: float = 0.0, fade_out_s: float = 0.0, grain: float = 0.5) -> dict:
    if kind not in ("open", "close"):
        raise ValueError("kind is open or close")
    return {"kind": kind, "title": title, "kicker": kicker, "sub": sub, "seconds": float(seconds),
            "fade_in_s": float(fade_in_s), "fade_out_s": float(fade_out_s), "grain": float(grain)}


def _cache_name(params: dict, fps: float, size: tuple[int, int]) -> str:
    h = hashlib.sha256()
    h.update(REEL_HTML.read_bytes())
    h.update(json.dumps({"p": params, "fps": fps, "size": list(size)}, sort_keys=True).encode())
    return f"{params['kind']}_{h.hexdigest()[:16]}.mp4"


def open_browser(p):
    """Playwright's own Chromium, or the Google Chrome already on the machine when that is missing (its cache folder is easily
    cleared). Either way it runs hidden with an empty profile."""
    from playwright.sync_api import Error
    try:
        return p.chromium.launch()
    except Error as missing:
        try:
            return p.chromium.launch(channel="chrome")
        except Error:
            raise missing


def render_card(params: dict, out_dir: Path, *, fps: float = 24, size: tuple[int, int] = (1280, 720)) -> Path:
    """Render one card to <out_dir>/<kind>_<hash>.mp4 (cached) and return its path.

    Frames: round(seconds * fps), frame i shows render(i / fps). Encoded lossless-looking (crf 12)
    because the edit decodes it again before the final encode.
    """
    from playwright.sync_api import sync_playwright

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / _cache_name(params, fps, size)
    if out.exists():
        return out
    n = max(1, int(round(params["seconds"] * fps)))
    tmp = out.with_name(out.stem + ".partial.mp4")
    w, h = size
    enc = subprocess.Popen(
        [FFMPEG, "-y", "-v", "error", "-f", "image2pipe", "-framerate", str(fps), "-c:v", "png", "-i", "-",
         "-vf", f"scale={w}:{h}:flags=lanczos,setsar=1", "-c:v", "libx264", "-crf", "12", "-preset", "fast",
         "-pix_fmt", "yuv420p", "-r", str(fps), str(tmp)],
        stdin=subprocess.PIPE)
    try:
        with sync_playwright() as p:
            browser = open_browser(p)
            page = browser.new_page(viewport={"width": DESIGN[0], "height": DESIGN[1]})
            page.goto(REEL_HTML.as_uri() + "#static")
            page.evaluate("p => setup(p)", params)
            stage = page.locator("#stage")
            for i in range(n):
                page.evaluate("t => render(t)", i / fps)
                enc.stdin.write(stage.screenshot(type="png"))
            browser.close()
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode the reel card")
    except BaseException:
        enc.kill()
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out)
    return out
