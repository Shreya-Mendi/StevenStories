"""
The film's title, written over a shot instead of on a card: the words fade in over the picture while one red thread is drawn
under them from left to right, the same thread the story is about. Everything fades out together before the first line.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = (("/System/Library/Fonts/Supplemental/Cochin.ttc", 0), ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 0))
INK = (250, 245, 233)
THREAD = (206, 40, 46)
FADE_S, DRAW_S = 0.7, 1.5
UP = 2                              # drawn at twice the size, then scaled down, for smooth edges


def _font(px: int):
    for path, index in FONTS:
        try:
            return ImageFont.truetype(path, px, index=index)
        except OSError:
            continue
    return ImageFont.load_default(size=px)


def _spaced(draw, xy, text, font, fill, gap: float) -> float:
    """Text with a little air between the letters; returns its width. xy=None only measures."""
    x = 0.0
    for ch in text:
        if xy is not None:
            draw.text((xy[0] + x, xy[1]), ch, font=font, fill=fill, anchor="ls")
        x += draw.textlength(ch, font=font) + gap
    return x - gap


def thread_points(x0: float, x1: float, y: float, sag: float, n: int = 240) -> np.ndarray:
    """A loose thread: two slow waves that settle toward the right, never a ruled line."""
    u = np.linspace(0, 1, n)
    wave = np.sin(2 * np.pi * (1.15 * u + 0.08)) * (1 - 0.55 * u) + 0.35 * np.sin(2 * np.pi * (2.9 * u + 0.3))
    return np.stack([x0 + (x1 - x0) * u, y + sag * wave], 1)


class Title:
    """The words and the thread, ready to lay over any frame of `size`."""

    def __init__(self, text: str, size: tuple[int, int], center_y: float = 0.2, height: float = 0.092):
        self.size, (w, h) = size, (size[0] * UP, size[1] * UP)
        self.w, self.h = w, h
        font, gap = _font(int(height * h)), 0.004 * w
        words = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(words)
        width = _spaced(d, None, text, font, 255, gap)
        self.base = center_y * h + 0.35 * height * h
        self.x0, self.x1 = (w - width) / 2, (w + width) / 2
        _spaced(d, (self.x0, self.base), text, font, 255, gap)
        glow = words.filter(ImageFilter.GaussianBlur(0.016 * w)).resize(size, Image.LANCZOS)
        self.shade = np.clip(np.asarray(glow, np.float32) / 255 * 2.2, 0, 0.68)[..., None]
        self.words = (np.asarray(words.resize(size, Image.LANCZOS), np.float32) / 255)[..., None]
        reach = 0.035 * w
        self.points = thread_points(self.x0 - reach, self.x1 + reach, self.base + 0.036 * h, 0.0065 * h)

    def thread(self, drawn: float) -> np.ndarray:
        im = Image.new("L", (self.w, self.h), 0)
        pts = self.points[: max(2, int(round(drawn * len(self.points))))]
        if drawn > 0:
            ImageDraw.Draw(im).line([tuple(p) for p in pts], fill=255, width=max(2, int(0.0052 * self.h)), joint="curve")
        return (np.asarray(im.resize(self.size, Image.LANCZOS), np.float32) / 255)[..., None]

    def over(self, frame: np.ndarray, alpha: float, drawn: float) -> np.ndarray:
        if alpha <= 0:
            return frame
        out = frame.astype(np.float32) * (1 - self.shade * alpha)
        for mask, color in ((self.thread(drawn), THREAD), (self.words, INK)):
            m = mask * alpha
            out = out * (1 - m) + np.asarray(color, np.float32) * m
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def _ease(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def titled(frames, title: Title, fps: float, at_s: float, hold_s: float):
    """The shot's frames with the title over them from at_s, for hold_s seconds, fades included."""
    for i, f in enumerate(frames):
        t = i / fps - at_s
        alpha = _ease(t / FADE_S) * _ease((hold_s - t) / FADE_S) if 0 <= t <= hold_s else 0.0
        yield title.over(f, alpha, _ease((t - 0.25) / DRAW_S))
