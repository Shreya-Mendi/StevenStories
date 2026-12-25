"""
Prompt compiler v0: one shot from the eval set becomes a text prompt. Deterministic, rules only.

Two tiers, the stills stage's naive and middle rungs:
  - naive: the beat text and the names of the characters in frame, nothing else. The only style cue
    is "A photo of" or "An anime image of", so the two styles do not render identical images.
  - cinematic: written like a director of photography would brief it. Shot scale first (it is what we
    grade), then angle and lens, setting, each character's fixed look, the action, lighting,
    composition and mood. The camera move is left out: a still cannot show it; animate uses it.

Two prompt formats:
  - natural: full sentences, for FLUX.2 [klein], Qwen-Image-2.1 and Z-Image Turbo. Anime gets
    "anime style, cel shading, ..." up front.
  - tags: Animagine XL 4.0 was trained on tag captions in a fixed order. Its card
    (https://huggingface.co/cagliostrolab/animagine-xl-4.0, read 2026-10-15) gives the template
    "1girl/1boy/1other, character name, from which series, rating, everything else in any order and
    end with quality enhancement", with quality tags "masterpiece, high score, great score, absurdres".
    Our cast is original, so there is no Danbooru name tag: the name slot is skipped and the series
    slot is "original" (Danbooru's convention for original characters; the card does not cover it).
    Framing and angle tags come from Danbooru's image-composition tag group (portrait, upper body,
    full body, wide shot, from above, from below, dutch angle, straight-on, depth of field, bokeh).

Negative prompts go only to models whose card uses them (see models.py, uses_negative_prompt).

Two additions for the plan-v2 stills stage (2026-12-19):
  - triggers: the deep tier's per-character LoRAs were trained on captions that start with a rare
    trigger word (character_sheets.trigger_word). Passing {character key: trigger} puts that word next
    to each character in frame, the DreamBooth way of naming a learned identity.
  - look: a generated story carries the whole film's look (palette, light). It goes at the END of the
    cinematic prompt, so SDXL's 77-token text encoders still read the shot size, which comes first.

Two more for the first film (2026-12-19), where character consistency comes from the prompt alone:
  - each character's tags go in verbatim, the same words in every shot they are in. Only the count
    tags (1boy, 2girls, no humans) are lifted out of a character's list, because they describe the
    frame, not the character, and repeating tags shared by two characters is allowed.
  - characters whose own tags say "no humans" (round-one's knitted doll) are not counted as a girl or
    a boy: "1girl" would make Animagine draw a human child.
"""

import re

from scripts.stills.shot_list import load_story, scene_of

STYLES = ("live_action", "anime")
TIERS = ("naive", "cinematic")
FORMATS = ("natural", "tags")

# --- naive tier ------------------------------------------------------------------------------

NAIVE_LEAD = {"live_action": "A photo of:", "anime": "An anime image of:"}

# --- cinematic tier, natural language ---------------------------------------------------------

STYLE_LEAD = {
    "live_action": "Cinematic live-action film still, photorealistic, natural film grain.",
    "anime": "Anime film still, anime style, cel shading, clean line art, detailed painted background.",
}

SCALE_PHRASE = {
    "ECS": "Extreme close-up shot, one small detail fills the whole frame",
    "CS": "Close-up shot, the subject fills most of the frame",
    "MS": "Medium shot, people framed from the waist up",
    "FS": "Full shot, whole bodies visible from head to toe",
    "LS": "Long shot, a wide view with the people small in the setting",
}
SCALE_PHRASE_EMPTY_LS = "Long shot, a wide establishing view of the location"

ANGLE_PHRASE = {
    "eye_level": "eye-level camera",
    "low": "low-angle shot looking up",
    "high": "high-angle shot looking down",
    "overhead": "overhead top-down bird's-eye view",
    "dutch": "dutch angle with a tilted horizon",
}

LENS_PHRASE = {"live_action": "shot on {article} {lens} lens", "anime": "{lens} lens perspective"}

# --- cinematic tier, Animagine tags -----------------------------------------------------------

ANIMAGINE_QUALITY = "masterpiece, high score, great score, absurdres"
ANIMAGINE_RATING = "safe"
ANIMAGINE_SERIES = "original"

SCALE_TAGS = {
    "ECS": ["extreme close-up", "close-up"],
    "CS": ["close-up", "portrait"],
    "MS": ["upper body"],
    "FS": ["full body"],
    "LS": ["wide shot"],
}
ANGLE_TAGS = {
    "eye_level": ["straight-on"],
    "low": ["from below"],
    "high": ["from above"],
    "overhead": ["from above", "overhead view"],
    "dutch": ["dutch angle"],
}
LENS_TAGS = {"24mm": ["perspective"], "35mm": [], "50mm": [], "85mm": ["depth of field"],
             "135mm": ["depth of field", "bokeh"]}

# --- negative prompts -------------------------------------------------------------------------

# Verbatim from the Animagine XL 4.0 card's diffusers example, 2026-10-15.
ANIMAGINE_NEGATIVE = ("lowres, bad anatomy, bad hands, text, error, missing finger, extra digits, "
                      "fewer digits, cropped, worst quality, low quality, low score, bad score, "
                      "average score, signature, watermark, username, blurry")
_SHARED_NEGATIVE = ("text, caption, watermark, logo, signature, deformed hands, extra fingers, "
                    "distorted face, blurry, low resolution")
NEGATIVE = {
    ("live_action", "natural"): "cartoon, anime, illustration, painting, drawing, 3d render, cgi, "
                                + _SHARED_NEGATIVE,
    ("anime", "natural"): "photorealistic, photograph, live action, 3d render, cgi, " + _SHARED_NEGATIVE,
    ("anime", "tags"): ANIMAGINE_NEGATIVE,
}


def _story(story):
    return story if story is not None else load_story()


def _names(shot: dict, story: dict) -> list[str]:
    return [story["characters"][c]["name"] for c in shot["characters"]]


def naive_prompt(shot: dict, style: str, story: dict | None = None) -> str:
    """Beat text plus the names of the characters in frame. The naive tier."""
    story = _story(story)
    names = _names(shot, story)
    tail = f" Characters: {', '.join(names)}." if names else ""
    return f"{NAIVE_LEAD[style]} {shot['beat']}{tail}"


def cinematic_prompt(shot: dict, style: str, story: dict | None = None, triggers: dict | None = None) -> str:
    """Director-of-photography prompt in full sentences (Qwen-Image, Z-Image, SDXL base)."""
    story = _story(story)
    triggers = triggers or {}
    scene = scene_of(shot, story)
    scale = SCALE_PHRASE_EMPTY_LS if shot["scale"] == "LS" and not shot["characters"] \
        else SCALE_PHRASE[shot["scale"]]
    lens = LENS_PHRASE[style].format(lens=shot["lens"], article="an" if shot["lens"][0] == "8" else "a")
    place = "interior" if shot["int_ext"] == "INT" else "exterior"
    parts = [
        STYLE_LEAD[style],
        f"{scale}, {ANGLE_PHRASE[shot['angle']]}, {lens}.",
        f"Setting: {scene['setting']}, {place}, {shot['time_of_day'].lower()}.",
    ]
    for cid in shot["characters"]:
        c = story["characters"][cid]
        name = f"{c['name']}, {triggers[cid]}," if cid in triggers else c["name"]
        parts.append(f"{name} is {c['description'].rstrip('.')}.")
    parts += [
        f"Action: {shot['beat']}",
        f"Lighting: {shot['lighting'].rstrip('.')}.",
        f"Composition: {shot['composition'].rstrip('.')}.",
        f"Mood: {shot['mood'].rstrip('.')}.",
    ]
    if story.get("look"):
        parts.append(f"Look: {story['look'].rstrip('.')}.")
    return " ".join(parts)


COUNT_TAG = re.compile(r"^(\d+(girl|boy|other)s?|no humans)$")


def is_human(character: dict) -> bool:
    """A character whose own tags say "no humans" (a doll, an animal) is not a person in the frame."""
    return "no humans" not in character.get("anime_tags", [])


def character_tags(character: dict) -> list[str]:
    """A character's look, word for word the same in every shot; count tags are the frame's, not theirs."""
    return [t for t in character["anime_tags"] if not COUNT_TAG.match(t)]


def _count_tags(shot: dict, story: dict) -> list[str]:
    genders = [story["characters"][c]["gender"] for c in shot["characters"] if is_human(story["characters"][c])]
    girls, boys = genders.count("female"), genders.count("male")
    tags = []
    if girls:
        tags.append("1girl" if girls == 1 else f"{girls}girls")
    if boys:
        tags.append("1boy" if boys == 1 else f"{boys}boys")
    return tags or ["no humans"]


def _tagify(text: str) -> list[str]:
    """Comma phrases to lowercase tags without leading articles."""
    out = []
    for part in text.split(","):
        t = re.sub(r"^(a|an|the)\s+", "", part.strip().lower()).rstrip(".")
        if t:
            out.append(t)
    return out


def _action_phrase(shot: dict, story: dict) -> str:
    """Beat with names swapped for visual nouns: the model knows no original character's name."""
    text = shot["beat"].rstrip(".")
    aliases = []
    for c in story["characters"].values():
        first = c["name"].split()[0]
        full = f"{c['title']} {c['name']}".strip()
        aliases += [(full, c["tag_noun"]), (c["name"], c["tag_noun"]), (first, c["tag_noun"])]
    for alias, noun in sorted(aliases, key=lambda a: -len(a[0])):
        text = re.sub(rf"(?<![\w.]){re.escape(alias)}\b", noun, text)
    return text[0].lower() + text[1:]


WEATHER_TAGS = {"rain", "snow", "fog", "mist", "storm", "wind", "lightning"}


def animagine_tags(shot: dict, story: dict | None = None, triggers: dict | None = None,
                   bare_weather: bool = True) -> str:
    """Cinematic tier in Animagine XL 4.0 tag order: count, series, rating, everything else, quality.

    bare_weather=False leaves the scene's weather tags out of indoor shots. The scene's tags go into every one of its
    shots, and a bare "rain" made it rain inside the room, even after the story's rain had stopped (2026-12-24). The
    shot's own beat and lighting still say what the window shows."""
    story = _story(story)
    triggers = triggers or {}
    scene = scene_of(shot, story)
    head = _count_tags(shot, story) + [ANIMAGINE_SERIES, ANIMAGINE_RATING]
    looks = []
    for cid in shot["characters"]:
        looks += ([triggers[cid]] if cid in triggers else []) + character_tags(story["characters"][cid])
    tags = SCALE_TAGS[shot["scale"]] + ANGLE_TAGS[shot["angle"]] + LENS_TAGS[shot["lens"]]
    if shot["scale"] == "LS" and not shot["characters"]:
        tags.append("scenery")
    tags += ["indoors" if shot["int_ext"] == "INT" else "outdoors", shot["time_of_day"].lower()]
    tags += [t for t in scene["setting_tags"] if bare_weather or shot["int_ext"] != "INT" or t not in WEATHER_TAGS]
    tags.append(_action_phrase(shot, story))
    tags += _tagify(shot["lighting"]) + _tagify(shot["mood"])
    seen, ordered = set(head) | set(looks), []
    for t in tags:                      # the frame's tags never repeat a character's or each other
        if t not in seen:
            seen.add(t)
            ordered.append(t)
    return ", ".join(head + looks + ordered) + ", " + ANIMAGINE_QUALITY


def sheet_prompt(entry: dict) -> dict:
    """{"prompt", "negative_prompt"} from a shot's own line in stories/<slug>/shot_tags.json.

    The rules above put every character's look and every prop of the scene into each prompt. For a man and a doll in one
    frame the model blended the two (a man with button eyes, 2026-12-24), and the composition never reached it. A line
    says only what this frame shows, action first; the count, series, rating and quality tags stay as the card has them."""
    count, tags = entry["count"], entry["tags"]
    return {"prompt": ", ".join([count, ANIMAGINE_SERIES, ANIMAGINE_RATING, tags, ANIMAGINE_QUALITY]),
            "negative_prompt": ", ".join([ANIMAGINE_NEGATIVE] + ([entry["avoid"]] if entry.get("avoid") else []))}


def negative_prompt(style: str, prompt_format: str = "natural") -> str:
    return NEGATIVE[(style, prompt_format)]


def build_prompt(shot: dict, style: str, tier: str, prompt_format: str = "natural",
                 uses_negative: bool = False, story: dict | None = None, triggers: dict | None = None,
                 bare_weather: bool = True) -> dict:
    """{"prompt", "negative_prompt"} for one shot, style, tier and model prompt format.

    The negative prompt is the same for both tiers, so the tier comparison only changes the prompt.
    triggers (cinematic tier only): {character key: LoRA trigger word} for the deep tier.
    bare_weather (tag prompts only): see animagine_tags.
    """
    if style not in STYLES or tier not in TIERS or prompt_format not in FORMATS:
        raise ValueError(f"unknown style/tier/format: {style}/{tier}/{prompt_format}")
    if prompt_format == "tags" and style != "anime":
        raise ValueError("tag prompts are for the anime style only")
    if tier == "naive":
        prompt = naive_prompt(shot, style, story)
    elif prompt_format == "tags":
        prompt = animagine_tags(shot, story, triggers, bare_weather)
    else:
        prompt = cinematic_prompt(shot, style, story, triggers)
    return {"prompt": prompt,
            "negative_prompt": negative_prompt(style, prompt_format) if uses_negative else None}
