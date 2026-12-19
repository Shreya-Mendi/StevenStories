"""
Writer stage: which MovieSum films count as critically acclaimed.

A film is acclaimed if either holds:
  - an Oscar nomination or win for original screenplay, adapted screenplay or cinematography
    (Wikidata P1411 nominated-for / P166 award-received, joined by IMDb id P345)
  - IMDb rating >= RATING_MIN with >= VOTES_MIN votes (IMDb's title.ratings.tsv.gz, non-commercial use)
Best Picture is recorded but does not count on its own: it rewards the whole film, not the writing or
the camera work.

Downloads (approved 2026-12-09): title.ratings.tsv.gz (8.8 MB) and four small Wikidata queries.
Writes data/processed/writer_acclaimed_films.csv and data/outputs/writer_acclaimed_counts.json.
"""

import csv
import io
import json
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

RAW_MOVIESUM = Path("data/raw/moviesum")
RATINGS = Path("data/raw/imdb/title.ratings.tsv.gz")
OSCARS = Path("data/raw/wikidata/oscar_nominees.csv")
OUT_CSV = Path("data/processed/writer_acclaimed_films.csv")
OUT_COUNTS = Path("data/outputs/writer_acclaimed_counts.json")

IMDB_URL = "https://datasets.imdbws.com/title.ratings.tsv.gz"
WIKIDATA_URL = "https://query.wikidata.org/sparql"
USER_AGENT = "almighty-steven-student-project/0.1"
AWARDS = {"original_screenplay": "Q41417", "adapted_screenplay": "Q107258",
          "cinematography": "Q131520", "best_picture": "Q102427"}
CRAFT_AWARDS = ["original_screenplay", "adapted_screenplay", "cinematography"]
RATING_MIN, VOTES_MIN = 7.5, 100_000
SPLITS = ["train", "val", "test"]


def download_ratings() -> Path:
    if not RATINGS.exists():
        RATINGS.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(IMDB_URL, headers={"User-Agent": USER_AGENT}, timeout=120)
        r.raise_for_status()
        RATINGS.write_bytes(r.content)
    return RATINGS


def fetch_oscar_nominees() -> Path:
    """One small query per award and property. A single combined query timed out on 2026-12-09."""
    if OSCARS.exists():
        return OSCARS
    rows = []
    for kind, qid in AWARDS.items():
        for prop, how in (("P1411", "nominated"), ("P166", "won")):
            query = f"SELECT DISTINCT ?film ?imdb WHERE {{ ?film wdt:{prop} wd:{qid} ; wdt:P345 ?imdb . }}"
            r = requests.get(WIKIDATA_URL, params={"query": query}, timeout=60,
                             headers={"Accept": "text/csv", "User-Agent": USER_AGENT})
            r.raise_for_status()
            rows += [{"imdb": g["imdb"], "kind": kind, "how": how, "wikidata": g["film"]}
                     for g in csv.DictReader(io.StringIO(r.text))]
            time.sleep(1)
    OSCARS.parent.mkdir(parents=True, exist_ok=True)
    with open(OSCARS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["imdb", "kind", "how", "wikidata"])
        w.writeheader()
        w.writerows(rows)
    return OSCARS


def moviesum_films() -> pd.DataFrame:
    films = []
    for split in SPLITS:
        for line in open(RAW_MOVIESUM / f"{split}.jsonl", encoding="utf-8"):
            d = json.loads(line)
            films.append({"split": split, "film": d["movie_name"], "imdb": d["imdb_id"]})
    return pd.DataFrame(films)


def build_acclaimed() -> pd.DataFrame:
    ratings = pd.read_csv(download_ratings(), sep="\t").rename(columns={"tconst": "imdb"})
    oscars = pd.read_csv(fetch_oscar_nominees())
    f = moviesum_films().merge(ratings, on="imdb", how="left")
    for kind in AWARDS:
        f[kind] = f["imdb"].isin(oscars.loc[oscars["kind"] == kind, "imdb"])
    f["oscar_craft"] = f[CRAFT_AWARDS].any(axis=1)
    f["imdb_high"] = (f["averageRating"] >= RATING_MIN) & (f["numVotes"] >= VOTES_MIN)
    f["acclaimed"] = f["oscar_craft"] | f["imdb_high"]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(OUT_CSV, index=False)

    cols = [*AWARDS, "oscar_craft", "imdb_high", "acclaimed"]
    counts = {"built": str(date.today()), "rule": f"oscar_craft OR (IMDb >= {RATING_MIN} AND votes >= {VOTES_MIN})",
              "films": int(len(f)), "missing_imdb_rating": int(f["averageRating"].isna().sum()),
              "oscar_rows": int(len(oscars)),
              "by_split": {s: {"films": int(len(g)), **{c: int(g[c].sum()) for c in cols}}
                           for s, g in f.groupby("split")}}
    OUT_COUNTS.write_text(json.dumps(counts, indent=2))
    return f


def main():
    f = build_acclaimed()
    print(f.groupby("split")[["oscar_craft", "imdb_high", "acclaimed"]].sum())


if __name__ == "__main__":
    main()
