"""
Writer stage: genre labels for MovieSum films, from Wikidata (P136 genre, joined by IMDb id P345).

Used to (1) give the writer the film's genre in its context and (2) pick multi-genre eval stories.
Wikidata genres are fine-grained ("neo-noir", "psychological thriller", "LGBT-related film"), so each
label is mapped to coarse genres by keyword. A film can have several. Raw labels are kept.

Download approved 2026-12-09: Wikidata queries in batches of 300 IMDb ids (well under 1 MB in all).
Writes data/raw/wikidata/genres.csv and data/outputs/writer_genre_counts.json.
"""

import csv
import io
import json
import time
from collections import Counter
from pathlib import Path

import requests

from scripts.writer.acclaimed import USER_AGENT, WIKIDATA_URL, moviesum_films

GENRES_RAW = Path("data/raw/wikidata/genres.csv")
COUNTS = Path("data/outputs/writer_genre_counts.json")
BATCH = 300

# Coarse genre -> keywords matched inside the Wikidata label (lowercase). Order does not matter.
COARSE = {
    "action": ["action", "martial arts", "heist", "spy", "disaster", "superhero", "buddy cop", "vigilante"],
    "adventure": ["adventure", "swashbuckler"],
    "animation": ["animat", "anime"],
    "biography": ["biographical", "biopic"],
    "comedy": ["comedy", "satire", "parody", "farce", "buddy cop"],
    "crime": ["crime", "gangster", "heist", "neo-noir", "film noir", "mafia", "prison", "vigilante"],
    "drama": ["drama", "melodrama", "tragedy"],
    "family": ["family", "children's", "coming-of-age"],
    "fantasy": ["fantasy", "fairy tale", "sword and sorcery"],
    "horror": ["horror", "slasher", "zombie", "vampire", "monster", "ghost", "splatter"],
    "musical": ["musical", "music film", "dance film"],
    "mystery": ["mystery", "detective", "whodunit"],
    "romance": ["romance", "romantic"],
    "science fiction": ["science fiction", "sci-fi", "cyberpunk", "dystopian", "space opera", "post-apocalyptic",
                        "time-travel", "speculative fiction"],
    "thriller": ["thriller", "suspense", "erotic thriller"],
    "war": ["war film", "war drama", "anti-war", "military"],
    "western": ["western"],
    "sports": ["sports", "boxing", "baseball", "football"],
    "history": ["historical", "period", "epic film"],
}


def coarse(label: str) -> list[str]:
    l = label.lower()
    return sorted(g for g, keys in COARSE.items() if any(k in l for k in keys))


def fetch_genres() -> Path:
    if GENRES_RAW.exists():
        return GENRES_RAW
    ids = sorted(set(moviesum_films()["imdb"]))
    rows = []
    for i in range(0, len(ids), BATCH):
        values = " ".join(f'"{x}"' for x in ids[i:i + BATCH])
        query = ("SELECT ?imdb ?genreLabel WHERE { VALUES ?imdb { " + values + " } "
                 "?film wdt:P345 ?imdb ; wdt:P136 ?genre . "
                 "SERVICE wikibase:label { bd:serviceParam wikibase:language \"en\". } }")
        r = requests.post(WIKIDATA_URL, data={"query": query}, timeout=120,
                          headers={"Accept": "text/csv", "User-Agent": USER_AGENT})
        r.raise_for_status()
        rows += list(csv.DictReader(io.StringIO(r.text)))
        time.sleep(1)
    GENRES_RAW.parent.mkdir(parents=True, exist_ok=True)
    with open(GENRES_RAW, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["imdb", "genreLabel"])
        w.writeheader()
        w.writerows(rows)
    return GENRES_RAW


def film_genres() -> dict[str, dict]:
    """imdb id -> {"coarse": [...], "raw": [...]}, for every film Wikidata has genres for."""
    out: dict[str, dict] = {}
    for r in csv.DictReader(open(fetch_genres())):
        d = out.setdefault(r["imdb"], {"coarse": set(), "raw": set()})
        d["raw"].add(r["genreLabel"])
        d["coarse"].update(coarse(r["genreLabel"]))
    return {k: {"coarse": sorted(v["coarse"]), "raw": sorted(v["raw"])} for k, v in out.items()}


def main():
    g = film_genres()
    films = moviesum_films()
    have = films["imdb"].isin(g)
    unmapped = Counter(l for v in g.values() for l in v["raw"] if not coarse(l))
    counts = {"films": int(len(films)), "with_wikidata_genre": int(have.sum()),
              "with_coarse_genre": int(sum(bool(g.get(i, {}).get("coarse")) for i in films["imdb"])),
              "coarse_counts": dict(Counter(c for i in films["imdb"] for c in g.get(i, {}).get("coarse", [])).most_common()),
              "top_unmapped_labels": dict(unmapped.most_common(15))}
    COUNTS.write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
