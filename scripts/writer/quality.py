"""
Writer stage: text-quality check for a whole screenplay.

The data look of 2026-12-09 printed 5 random training scenes and 2 had words cut at the right page
margin ("fireworks ex Eiffel tower", "Ethan heads toward a servic"): MovieSum's PDF extraction lost
the right edge of some scripts. A writer trained on them learns to write broken words.

Signal: the share of lowercase words in action and dialogue that are not English words but ARE the
start of one ("servic", "nightm", "envel"). Cut text produces exactly that. Measured per film over
2,085 films: clean scripts 0.3% to 0.9% (what remains is modern or irregular words the 1934 Webster's
list lacks, like "gonna", "held"), cut scripts 2.5% to 2.8% (Mission: Impossible - Fallout, Parasite),
non-English scripts 14% to 24% (Anatomy of a Fall, Dangal). Films at or above FRAG_MAX are dropped.
This is also the English-only rule (Shreya, 2026-12-09): the only films under FRAG_MAX with an
unknown-word rate above 6% were English (slang, OCR noise).

Lexicon: /usr/share/dict/words (Webster's Second International, ships with macOS). The writer data is
built on the Mac; a machine without the file stops with a clear error instead of skipping the check.
"""

import re
from functools import lru_cache
from pathlib import Path

LEXICON = Path("/usr/share/dict/words")
FRAG_MAX = 0.02
_WORD = re.compile(r"(?<![A-Za-z'])[a-z][a-z']+")
_SUFFIXES = (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e"),
             ("ly", ""), ("er", ""), ("est", ""), ("'s", ""), ("n't", ""))


@lru_cache(maxsize=1)
def lexicon() -> tuple[frozenset, frozenset]:
    if not LEXICON.exists():
        raise FileNotFoundError(f"{LEXICON} not found: build the writer data on the Mac, or point LEXICON "
                                "at an English word list")
    words = frozenset(w.strip().lower() for w in open(LEXICON))
    prefixes = frozenset(w[:i] for w in words if len(w) >= 4 for i in range(2, len(w)))
    return words, prefixes


def is_word(w: str, words: frozenset) -> bool:
    if w in words:
        return True
    return any(w.endswith(s) and w[: -len(s)] + r in words for s, r in _SUFFIXES)


def fragment_rate(scene_texts, words: frozenset | None = None, prefixes: frozenset | None = None) -> float:
    """Share of lowercase words that are not words but are word starts. Headings and all-caps lines
    (cues, shot lines) are skipped: they are names and directions, not prose."""
    if words is None or prefixes is None:
        words, prefixes = lexicon()
    toks = [t for text in scene_texts for line in text.split("\n")
            if line and not line.isupper() for t in _WORD.findall(line)]
    if not toks:
        return 0.0
    return sum(1 for t in toks if not is_word(t, words) and t in prefixes) / len(toks)
