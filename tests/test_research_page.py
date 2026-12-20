"""
The research page (site/) can only show numbers that come from data/outputs, and only the dataset frames
its manifest lists. PAEwall's README drifted from its result files; these tests are the guard against that.
"""

import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
FORMATS = {"int", "f1", "f2", "f3", "pct0", "pct1", "usd2", "signed3", "sci", "si", "raw"}


class _Collect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.nums, self.refs, self.stages, self.articles = [], [], [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "data-num" in a:
            self.nums.append((a["data-num"], a.get("data-fmt", "raw")))
        for key in ("src", "href"):
            if key in a and not re.match(r"^(https?:|#|mailto:)", a[key]):
                self.refs.append(a[key])
        if tag == "button" and "data-stage" in a:
            self.stages.append(a["data-stage"])
        if "data-stage-article" in a:
            self.articles.append(a["id"])


def _page() -> _Collect:
    c = _Collect()
    c.feed((SITE / "index.html").read_text())
    return c


def _get(obj, path):
    for k in path.split("."):
        if not isinstance(obj, dict) or k not in obj:
            return None
        obj = obj[k]
    return obj


def test_results_json_matches_the_result_files():
    if not (ROOT / "data" / "processed" / "anime" / "misprediction_notes.csv").exists():
        pytest.skip("misprediction notes live in git-ignored data/processed")
    from scripts import research_page
    committed = json.loads((SITE / "results.json").read_text())
    assert committed == json.loads(json.dumps(research_page.results())), \
        "site/results.json is stale: run python scripts/make_figures.py --site"


def test_every_number_the_page_asks_for_exists():
    results = json.loads((SITE / "results.json").read_text())
    nums = _page().nums
    assert len(nums) > 50
    missing = [p for p, _ in nums if _get(results, p) is None]
    assert not missing, f"results.json has no {missing}"
    assert {f for _, f in nums} <= FORMATS


def test_every_stage_button_opens_a_panel():
    # each stage has two triggers (a chip in the flow block and a card); both open its drawer article
    page = _page()
    assert len(set(page.stages)) == 10 and len(page.stages) == 20
    assert {f"stage-{s}" for s in page.stages} == set(page.articles)
    assert len(page.articles) == len(set(page.articles))


def test_local_links_and_images_exist():
    for ref in _page().refs:
        assert (SITE / ref.split("?")[0]).exists(), ref


def test_no_em_dashes_in_anything_written_for_the_page():
    for p in [*SITE.glob("*.html"), *SITE.glob("*.js"), *SITE.glob("*.css"), SITE / "results.json"]:
        assert "\u2014" not in p.read_text(), f"em dash in {p.name}"


def test_every_dataset_frame_on_the_page_is_in_the_manifest():
    manifest = json.loads((SITE / "media" / "samples" / "manifest.json").read_text())
    listed = {f["file"]: f for f in manifest["files"]}
    on_disk = {str(p.relative_to(SITE)) for p in (SITE / "media").rglob("*") if p.is_file()} - {"media/samples/manifest.json"}
    assert on_disk == set(listed), "every image under site/media must be listed in the manifest, and only those"
    for name, f in listed.items():
        assert hashlib.sha256((SITE / name).read_bytes()).hexdigest() == f["sha256"], name
        assert f["width"] <= 480 and f["credit"] and f["rights"] and f["source"], name
    assert len(listed) <= 16, "a few samples, not a dataset"


def test_each_results_block_names_files_that_exist():
    results = json.loads((SITE / "results.json").read_text())
    for block in ("breakdown", "shotcheck", "anime", "story", "reference", "animate"):
        sources = results[block]["source"]
        assert sources
        for s in sources:
            if "{" in s or s.startswith("data/processed/"):
                continue
            assert (ROOT / s).exists(), s
