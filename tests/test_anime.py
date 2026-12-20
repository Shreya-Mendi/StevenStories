"""Anime shot-size data: catalog rules, frame choice, dedup and split, the labeling page, the Claude labeler
(fake client, no network, no cost) and the agreement step.

Expected values are written before running. Synthetic clips are written with cv2.VideoWriter in a tmp
dir; nothing here touches the real Sakugabooru data or data/outputs.
"""

import http.client
import io
import json
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts.shotcheck import anime_catalog as cat
from scripts.shotcheck import anime_claude_labels as cl
from scripts.shotcheck import anime_dataset as ds
from scripts.shotcheck import anime_frames as fr
from scripts.shotcheck import anime_label_app as app
from scripts.shotcheck import anime_labels as al


# --- catalog ---------------------------------------------------------------------------------

def post(pid, ext="mp4", rating="Safe", series=("show a",), general=("animated", "character acting")):
    return {"post_id": pid, "ext": ext, "rating": rating, "series": list(series), "artists": [],
            "general": list(general), "year": "2020", "width": 1920, "height": 1080, "tar": pid // 1000}


def test_eligible_applies_every_rule():
    df = pd.DataFrame([
        post(1),                                                    # kept
        post(2, ext="jpg"),                                         # image
        post(3, rating="Explicit"),                                 # rating
        post(4, series=()),                                         # no franchise
        post(5, general=("animated", "character acting", "genga")),  # sketch
        post(6, general=("animated", "effects", "explosions")),     # no character tag
        post(7, general=("animated", "hair", "western")),           # not Japanese
    ])
    kept, steps = cat.eligible(df)
    assert kept["post_id"].tolist() == [1]
    assert steps == {"posts": 7, "video": 6, "safe": 5, "has_series": 4, "finished_japanese_2d": 2,
                     "has_character_tag": 1}


def test_franchises_join_tags_seen_together():
    fmap = cat.franchises([["naruto"], ["naruto", "naruto shippuuden"], ["naruto shippuuden"],
                           ["naruto shippuuden"], ["k-on"]])
    assert fmap["naruto"] == fmap["naruto shippuuden"] == "naruto shippuuden"   # most used tag names it
    assert fmap["k-on"] == "k-on"


def test_cap_clips_is_capped_and_seeded():
    df = pd.DataFrame({"post_id": range(30), "franchise": ["a"] * 20 + ["b"] * 10})
    one, two = cat.cap_clips(df, cap=4, seed=0), cat.cap_clips(df, cap=4, seed=0)
    assert one["franchise"].value_counts().to_dict() == {"a": 4, "b": 4}
    assert one["post_id"].tolist() == two["post_id"].tolist()


def test_choose_tars_stops_at_target():
    rows = [{"post_id": t * 1000 + i, "tar": t, "franchise": f"f{t}_{i}"} for t in range(10) for i in range(60)]
    df = pd.DataFrame(rows)
    index = {"shardlist": [{"url": f"{t}.tar", "filesize": 1e9, "nsamples": 60} for t in range(10)]}
    tars = cat.choose_tars(df, index, max_gb=5, target=150, cap=50)
    assert len(tars) == 3 and tars[0] == 0 and tars[-1] == 9      # spread over the range, 3 x 60 >= 150


# --- frame choice ----------------------------------------------------------------------------

def solid(color, n, size=(96, 64)):
    return [np.full((size[1], size[0], 3), color, dtype=np.uint8) for _ in range(n)]


def write_clip(path, frames, fps=24):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


def textured(color, n, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 60, (64, 96, 3)).astype(np.int16)
    return [np.clip(base + np.array(color, dtype=np.int16), 0, 255).astype(np.uint8) for _ in range(n)]


def test_longest_shot_middle_frame(tmp_path):
    red, blue, green = (0, 0, 190), (190, 0, 0), (0, 190, 0)          # BGR
    clip = tmp_path / "c.mp4"
    write_clip(clip, textured(red, 10) + textured(blue, 30, 1) + textured(green, 8, 2))
    frame, info = fr.frame_from_clip(clip)
    assert info["n_shots"] == 3 and info["shot_len"] == 30 and info["frame_idx"] == 25
    b, g, r = frame.reshape(-1, 3).mean(axis=0)
    assert b > 150 and r < 80 and g < 80                               # the blue shot


def test_flash_shorter_than_min_is_not_a_shot():
    assert fr.pick_frame([(0, 3), (3, 5), (5, 9)]) is None             # every run under 6 frames
    assert fr.pick_frame([(0, 10), (10, 20)]) == (5, 10)               # tie -> earlier shot


def test_black_and_flat_frames_dropped(tmp_path):
    write_clip(tmp_path / "black.mp4", solid((3, 3, 3), 20))
    write_clip(tmp_path / "white.mp4", solid((250, 250, 250), 20))
    assert fr.frame_from_clip(tmp_path / "black.mp4")[1]["reason"] == "black"
    assert fr.frame_from_clip(tmp_path / "white.mp4")[1]["reason"] == "flat"
    assert fr.frame_from_clip(tmp_path / "missing.mp4")[1]["reason"] == "unreadable"


def test_failed_write_is_not_logged_as_kept(tmp_path, monkeypatch):
    clip = tmp_path / "c.mp4"
    write_clip(clip, textured((190, 0, 0), 20))
    monkeypatch.setattr(fr, "FRAMES_DIR", tmp_path / "frames")
    monkeypatch.setattr(fr, "TMP_DIR", tmp_path / "tmp")
    ok = fr.clip_row(7, 0, "mp4", clip.read_bytes())
    assert ok["status"] == "kept" and (tmp_path / "frames" / "7.jpg").is_file()
    monkeypatch.setattr(fr.cv2, "imwrite", lambda *a, **k: False)    # what a full disk looks like
    bad = fr.clip_row(8, 0, "mp4", clip.read_bytes())
    assert bad["status"] == "dropped" and bad["reason"] == "error:OSError"


def test_member_names():
    assert fr.MEMBER.match("sakuga_5560.mp4").groups() == ("5560", "mp4")
    assert fr.MEMBER.match("./x/sakuga_12.webm").groups() == ("12", "webm")
    assert fr.MEMBER.match("sakuga_5560.json") is None and fr.MEMBER.match("../evil.mp4") is None


# --- dedup and split -------------------------------------------------------------------------

def test_near_duplicates_keep_first():
    h = np.array([0b0, 0b111, 0xFFFF, 0xFFFF ^ 0b1], dtype=np.uint64)
    drop, rejected = ds.near_duplicates(h, max_bits=6)
    assert drop.tolist() == [False, True, False, True] and rejected == 0


def test_hash_match_needs_correlation():
    """Same hash, different picture (the failure seen on the full run): kept. Same picture: dropped."""
    rng = np.random.default_rng(1)
    unit = lambda v: (v - v.mean()) / np.linalg.norm(v - v.mean())
    a, b = unit(rng.normal(size=1024)), unit(rng.normal(size=1024))
    h = np.zeros(3, dtype=np.uint64)
    drop, rejected = ds.near_duplicates(h, np.stack([a, b, a]), max_bits=6, min_corr=0.9)
    assert drop.tolist() == [False, False, True] and rejected == 1


def test_thumb_vector_is_a_correlation(tmp_path):
    coarse = np.random.default_rng(2).integers(0, 255, (9, 16, 3), dtype=np.uint8)
    img = cv2.resize(coarse, (160, 90), interpolation=cv2.INTER_CUBIC)   # picture-like: smooth regions
    cv2.imwrite(str(tmp_path / "a.png"), img)
    cv2.imwrite(str(tmp_path / "b.jpg"), cv2.resize(img, (64, 36)), [cv2.IMWRITE_JPEG_QUALITY, 80])
    va, vb = ds.thumb_vector(tmp_path / "a.png"), ds.thumb_vector(tmp_path / "b.jpg")
    assert abs(float(va @ va) - 1) < 1e-4 and float(va @ vb) > 0.9   # a smaller re-encode still matches


def test_build_splits_by_franchise(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "sakuga" / "frames").mkdir(parents=True)
    rows, cats = [], []
    for i in range(60):
        img = rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)
        rel = f"sakuga/frames/{i}.jpg"
        cv2.imwrite(str(tmp_path / rel), img)
        rows.append({"post_id": i, "status": "kept", "frame_idx": 7, "path": rel, "width": 64, "height": 36})
        cats.append({"post_id": i, "franchise": f"show{i // 3}"})
    cv2.imwrite(str(tmp_path / "sakuga/frames/59.jpg"), cv2.imread(str(tmp_path / "sakuga/frames/0.jpg")))
    rows.append({"post_id": 99, "status": "dropped", "frame_idx": -1, "path": "", "width": 0, "height": 0})
    rows.append({"post_id": 98, "status": "kept", "frame_idx": 3, "path": "sakuga/frames/98.jpg", "width": 64, "height": 36})
    cats.append({"post_id": 98, "franchise": "show_gone"})
    out, stats = ds.build(pd.DataFrame(rows), pd.DataFrame(cats), root=tmp_path)
    assert stats["frames_missing_on_disk"] == 1 and stats["frames_kept_by_extractor"] == 61
    assert stats["near_duplicates_dropped"] == 1 and stats["hash_matches_rejected_by_corr"] == 0
    assert sum(len(d) for d in out.values()) == 59
    seen = [set(d["film"]) for d in out.values()]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])
    assert stats["franchises"] == {"train": 14, "val": 3, "test": 3}


# --- labeling page ---------------------------------------------------------------------------

def test_latest_label_wins(tmp_path):
    p = tmp_path / "labels_x.csv"
    app.append_label(p, {"post_id": 5, "label": "CS", "unsure": 0})
    app.append_label(p, {"post_id": 5, "label": "MS", "unsure": 1})
    assert app.latest_labels(p) == {5: {"label": "MS", "unsure": True}}
    with pytest.raises(ValueError):
        app.append_label(p, {"post_id": 6, "label": "medium"})
    with pytest.raises(ValueError):
        app.labels_path("../me")


def test_guide_renders():
    out = app.guide_html("# Title\n\n| a | b |\n|---|---|\n| **x** | `y` |\n\n- one\n  two\n")
    assert "<h2>Title</h2>" in out and "<b>x</b>" in out and "<code>y</code>" in out and "<li>one two" in out
    wrapped = app.guide_html("# H\nfirst line\nsecond line\n\nnext para\n")
    assert "<p>first line second line</p>" in wrapped and "<p>next para</p>" in wrapped


def test_label_server_round_trip(tmp_path, monkeypatch):
    from http.server import ThreadingHTTPServer
    monkeypatch.setattr(app, "ANIME_DIR", tmp_path)
    monkeypatch.setattr(app, "FRAMES_DIR", tmp_path)
    pd.DataFrame({"shot": [11, 12]}).to_csv(tmp_path / "frames_test.csv", index=False)
    (tmp_path / "11.jpg").write_bytes(b"jpegbytes")
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.make_handler("test", "tester"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1])

        def call(method, path, body=None):
            conn.request(method, path, body=json.dumps(body) if body else None,
                         headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            return r.status, r.read()

        assert call("GET", "/frame/11.jpg") == (200, b"jpegbytes")
        assert call("GET", "/frame/99.jpg")[0] == 404                 # not in the split
        assert call("GET", "/frame/..%2F11.jpg")[0] == 404
        assert call("POST", "/api/label", {"post_id": 11, "label": "FS", "unsure": True})[0] == 200
        assert call("POST", "/api/label", {"post_id": 77, "label": "FS"})[0] == 400
        status, body = call("GET", "/api/state")
        assert json.loads(body) == {"frames": [11, 12], "labels": {"11": {"label": "FS", "unsure": True}}}
    finally:
        server.shutdown()


# --- Claude labeler, fake client -------------------------------------------------------------

def fake_message(label="CS", stop="end_turn", text=None):
    body = text if text is not None else json.dumps({"label": label, "confident": True, "reason": "chest up"})
    return SimpleNamespace(model=cl.MODEL, stop_reason=stop,
                           content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=body)],
                           usage=SimpleNamespace(input_tokens=400, output_tokens=100, cache_read_input_tokens=3000,
                                                 cache_creation_input_tokens=0))


def test_request_shape(tmp_path):
    img = tmp_path / "f.jpg"
    img.write_bytes(b"\xff\xd8abc")
    p = cl.request_params(img, [{"file_id": "file_1", "label": "CS"}, {"file_id": "file_2", "label": "LS"}], "GUIDE")
    blocks = p["messages"][0]["content"]
    assert p["model"] == "claude-opus-5-5" and "thinking" not in p and "temperature" not in p
    assert p["output_config"]["effort"] == "low" and p["output_config"]["format"]["schema"]["properties"]["label"]["enum"] == cl.CHOICES
    assert p["system"][0]["text"].endswith("GUIDE")
    assert [b.get("cache_control") for b in blocks].count({"type": "ephemeral"}) == 1
    assert blocks[4]["cache_control"] == {"type": "ephemeral"}          # end of the shared prefix
    assert blocks[-1]["source"]["type"] == "base64" and blocks[-1]["source"]["media_type"] == "image/jpeg"
    p0 = cl.request_params(img, [], "GUIDE")
    assert p0["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_parse_message_cases():
    assert cl.parse_message(fake_message("MS"), 7, "pilot")["label"] == "MS"
    refused = cl.parse_message(fake_message(stop="refusal"), 7, "pilot")
    assert refused["label"] == "" and refused["stop_reason"] == "refusal"
    assert cl.parse_message(fake_message(text="not json"), 7, "pilot")["stop_reason"] == "unparsed"


def test_dollars():
    rows = pd.DataFrame({"input_tokens": [1_000_000], "output_tokens": [1_000_000],
                         "cache_read_tokens": [1_000_000], "cache_write_tokens": [0]})
    assert cl.dollars(rows, "claude-opus-5-5", batch=False) == pytest.approx(4 + 20 + 0.2)
    assert cl.dollars(rows, "claude-opus-5-5", batch=True) == pytest.approx((4 + 20 + 0.2) / 2)


@pytest.fixture
def fake_anime_dir(tmp_path, monkeypatch):
    for name in ("ANIME_DIR", "DATA_ROOT"):
        monkeypatch.setattr(cl, name, tmp_path)
    monkeypatch.setattr(cl, "EXAMPLE_FILES", tmp_path / "ex.json")
    monkeypatch.setattr(cl, "BATCHES", tmp_path / "batches.json")
    monkeypatch.setattr(cl, "FULL_OUT", tmp_path / "full.csv")
    monkeypatch.setattr(cl, "save_results", lambda *a, **k: None)
    monkeypatch.setattr(cl, "resolve_frame", lambda p: tmp_path / "ex.jpg")
    cv2.imwrite(str(tmp_path / "ex.jpg"), np.full((720, 1280, 3), 128, np.uint8))   # a full-size reference
    for split, ids in {"test": [1, 2, 3], "val": [4], "train": [5, 6]}.items():
        for i in ids:
            (tmp_path / f"{i}.jpg").write_bytes(b"\xff\xd8x")
        pd.DataFrame({"shot": ids, "path": [f"{i}.jpg" for i in ids]}).to_csv(tmp_path / f"frames_{split}.csv", index=False)
    return tmp_path


def test_pilot_with_fake_client(fake_anime_dir):
    calls, uploads = [], []
    client = SimpleNamespace(
        files=SimpleNamespace(upload=lambda file, expires_in_seconds: uploads.append(file) or SimpleNamespace(id="f")),
        beta=SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: calls.append(kw) or fake_message("FS"))))
    report = cl.pilot(client, n=2, per_class=1, model=cl.MODEL)
    name, data, mime = uploads[0]
    assert mime == "image/jpeg" and max(Image.open(io.BytesIO(data)).size) == cl.REF_MAX_SIDE
    assert len(calls) == 2 and calls[0]["fallbacks"] == "default"
    assert report["frames"] == 2 and report["labels"] == {"FS": 2} and report["frames_in_all_splits"] == 6
    # 400 in + 100 out + 3000 cache reads per frame at Opus 5.5 prices
    assert report["dollars_per_frame_sync"] == pytest.approx((400 * 4 + 100 * 20 + 3000 * 0.2) / 1e6, abs=1e-5)
    out = fake_anime_dir / f"labels_claude_pilot_{cl.run_name(cl.MODEL, 1)}.csv"
    assert report["run"] == f"claude-opus-5-5_low_ex1_ref640_g{cl.guide_version()}" and len(pd.read_csv(out)) == 2
    cl.pilot(client, n=2, per_class=1, model=cl.MODEL)                  # rerun replaces, never appends
    assert len(pd.read_csv(out)) == 2 and len(uploads) == 5             # 5 refs uploaded once, then reused


def test_guide_edit_changes_run_name(tmp_path, monkeypatch):
    monkeypatch.setattr(cl, "GUIDE", tmp_path / "g.md")
    cl.GUIDE.write_text("rule one")
    first = cl.run_name(cl.MODEL, 2)
    cl.GUIDE.write_text("rule one\nrule two")
    assert cl.run_name(cl.MODEL, 2) != first and first.startswith("claude-opus-5-5_low_ex2_ref640_g")


def test_effort_reaches_request_and_run_name(fake_anime_dir):
    calls = []
    client = SimpleNamespace(
        files=SimpleNamespace(upload=lambda file, expires_in_seconds: SimpleNamespace(id="f")),
        beta=SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: calls.append(kw) or fake_message("FS"))))
    low = cl.pilot(client, n=2, per_class=0, model=cl.MODEL)
    med = cl.pilot(client, n=2, per_class=0, model=cl.MODEL, effort="medium")
    assert [c["output_config"]["effort"] for c in calls] == ["low", "low", "medium", "medium"]
    assert med["effort"] == "medium" and med["run"] != low["run"] and "_medium_" in med["run"]
    for r in (low, med):                                                # a medium run never overwrites low
        assert len(pd.read_csv(fake_anime_dir / f"labels_claude_pilot_{r['run']}.csv")) == 2


def test_full_size_reference_ids_are_not_reused(fake_anime_dir):
    cl.EXAMPLE_FILES.write_text(json.dumps({"per_class": 1, "expires": time.time() + 9 * 86400,
                                            "examples": [{"file_id": "old_full_size"}]}))
    client = SimpleNamespace(files=SimpleNamespace(upload=lambda file, expires_in_seconds: SimpleNamespace(id="new")))
    ids = {e["file_id"] for e in cl.upload_examples(client, per_class=1)}
    assert ids == {"new"} and json.loads(cl.EXAMPLE_FILES.read_text())["ref_max_side"] == cl.REF_MAX_SIDE


def test_submit_and_collect_with_fake_client(fake_anime_dir, monkeypatch):
    monkeypatch.setattr(cl, "BATCH_CHUNK", 4)
    created = []
    results = {}

    def create(requests):
        bid = f"batch_{len(created)}"
        created.append(requests)
        results[bid] = [SimpleNamespace(custom_id=r["custom_id"],
                                        result=SimpleNamespace(type="succeeded", message=fake_message("LS")))
                        for r in requests]
        return SimpleNamespace(id=bid)

    batches = SimpleNamespace(create=create, retrieve=lambda bid: SimpleNamespace(processing_status="ended"),
                              results=lambda bid: results[bid])
    client = SimpleNamespace(files=SimpleNamespace(upload=lambda file, expires_in_seconds: SimpleNamespace(id="f")),
                             messages=SimpleNamespace(batches=batches))
    ids = cl.submit(client, per_class=0, model=cl.MODEL)
    assert ids == ["batch_0", "batch_1"] and [len(r) for r in created] == [4, 2]
    assert "fallbacks" not in created[0][0]["params"]
    out = cl.collect(client)
    assert out["rows"] == 6
    labels = pd.read_csv(fake_anime_dir / "full.csv")
    assert sorted(labels["post_id"]) == [1, 2, 3, 4, 5, 6] and set(labels["label"]) == {"LS"}


# --- agreement -------------------------------------------------------------------------------

def test_agreement_perfect_and_drops():
    h = pd.Series({1: "CS", 2: "MS", 3: "LS", 4: "DROP", 5: "FS"})
    m = pd.Series({1: "CS", 2: "MS", 3: "LS", 4: "CS", 5: "FS", 6: "ECS"})
    a = al.agreement(h, m)
    assert a["frames_compared"] == 5 and a["frames_both_kept"] == 4
    assert a["kappa_5"] == 1.0 and a["accuracy_3"] == 1.0
    assert a["dropped_by_human_only"] == 1 and a["dropped_by_model_only"] == 0


def test_agreement_counts_coarse_matches():
    h = pd.Series({1: "ECS", 2: "FS", 3: "MS", 4: "CS"})
    m = pd.Series({1: "CS", 2: "LS", 3: "MS", 4: "CS"})
    a = al.agreement(h, m)
    assert a["accuracy_5"] == 0.5 and a["accuracy_3"] == 1.0          # ECS~CS and FS~LS share a coarse class


def test_labeled_split_marks_unsure_and_removes_drops():
    frames = pd.DataFrame({"source": "sakuga", "film": ["a", "a", "b"], "shot": [1, 2, 3], "frame": 5,
                           "path": ["p1", "p2", "p3"], "label_raw": "", "label5": "", "label3": ""})
    labels = pd.DataFrame({"label": ["CS", "DROP", "LS"], "unsure": [1, 0, 0]}, index=[1, 2, 3])
    out = al.labeled_split(frames, labels, unsure_col="unsure")
    assert out["shot"].tolist() == [1, 3]
    assert out["label_raw"].tolist() == ["CS?", "LS"] and out["label3"].tolist() == ["close", "wide"]


def test_weighted_kappa_gives_partial_credit_for_near_misses():
    h = pd.Series({i: c for i, c in enumerate(["ECS", "CS", "MS", "FS", "LS"] * 4)})
    near = h.map({"ECS": "CS", "CS": "CS", "MS": "MS", "FS": "LS", "LS": "LS"})      # misses by one class
    far = h.map({"ECS": "LS", "CS": "CS", "MS": "MS", "FS": "FS", "LS": "ECS"})      # misses by four classes
    a_near, a_far = al.agreement(h, near), al.agreement(h, far)
    assert a_near["accuracy_5"] == a_far["accuracy_5"] == 0.6                      # same raw agreement
    assert a_near["weighted_kappa_5"] > a_near["kappa_5"] > a_far["weighted_kappa_5"]
    assert a_near["classes_apart"] == {"0": 12, "1": 8, "2+": 0} and a_far["classes_apart"]["2+"] == 8


def test_kappa_range_is_seeded_and_holds_the_point():
    rng = np.random.default_rng(1)
    h = pd.Series(rng.choice(al.SCALE5, 80))
    m = h.where(rng.random(80) < 0.7, pd.Series(rng.choice(al.SCALE5, 80)))
    a = al.agreement(h, m)
    lo, hi = a["kappa_5_ci95"]
    assert lo < a["kappa_5"] < hi and a["kappa_5_ci95"] == al.agreement(h, m)["kappa_5_ci95"]


def test_score_writes_one_report_and_no_splits(tmp_path, monkeypatch):
    saved = {}
    monkeypatch.setattr(al, "save_results", lambda name, **k: saved.update(name=name, **k))
    monkeypatch.setattr(al, "ANIME_DIR", tmp_path)
    monkeypatch.setattr(al, "SHOTCHECK_DIR", tmp_path / "splits")
    pd.DataFrame({"shot": [1, 2, 3, 4], "path": "p"}).to_csv(tmp_path / "frames_test.csv", index=False)
    pd.DataFrame({"post_id": [1, 2, 3, 4, 99], "label": ["CS", "MS", "FS", "LS", "CS"],
                  "unsure": [0, 1, 0, 0, 0]}).to_csv(tmp_path / "labels_shreya.csv", index=False)
    run = "claude-opus-5-5_medium_ex2_ref640_gabc"
    pilot_csv = tmp_path / f"labels_claude_pilot_{run}.csv"
    pd.DataFrame({"post_id": [1, 2, 3, 4], "label": ["CS", "FS", "FS", "LS"]}).to_csv(pilot_csv, index=False)
    al.main(["--human", str(tmp_path / "labels_shreya.csv"), "--score", str(pilot_csv)])
    rep = saved["extra"]
    assert saved["name"] == f"anime_label_agreement_pilot_{run}" and rep["run"] == run
    assert rep["agreement_on_test"]["frames_compared"] == 4                          # post 99 is not a test frame
    assert rep["agreement_without_unsure"]["frames_compared"] == 3
    assert rep["agreement_without_unsure"]["accuracy_5"] == 1.0                      # the one miss was unsure
    assert not (tmp_path / "splits").exists()


def test_revisions_change_the_test_split_not_agreement(tmp_path, monkeypatch):
    saved = {}
    monkeypatch.setattr(al, "save_results", lambda name, **k: saved.update(name=name, **k))
    monkeypatch.setattr(al, "ANIME_DIR", tmp_path)
    monkeypatch.setattr(al, "SHOTCHECK_DIR", tmp_path / "splits")
    for split, ids in {"test": [1, 2, 3], "train": [4], "val": [5]}.items():
        pd.DataFrame({"source": "sakuga", "film": "f", "shot": ids, "frame": 0, "path": "p", "label_raw": "",
                      "label5": "", "label3": ""}).to_csv(tmp_path / f"frames_{split}.csv", index=False)
    pd.DataFrame({"post_id": [1, 2, 3], "label": ["MS", "DROP", "FS"], "unsure": [0, 1, 0]}).to_csv(
        tmp_path / "labels_shreya.csv", index=False)
    pd.DataFrame({"post_id": [1, 2, 3, 4, 5], "label": ["CS", "LS", "FS", "MS", "LS"]}).to_csv(
        tmp_path / "claude.csv", index=False)
    pd.DataFrame({"post_id": [1, 2], "label": ["CS", "LS"], "blind_label": ["MS", "DROP"]}).to_csv(
        tmp_path / "labels_shreya_revisions.csv", index=False)
    al.main(["--human", str(tmp_path / "labels_shreya.csv"), "--model", str(tmp_path / "claude.csv"), "--force"])
    test = pd.read_csv(tmp_path / "splits" / "anime_test.csv")
    assert test["label5"].tolist() == ["CS", "LS", "FS"] and test["label_raw"].tolist() == ["CS", "LS", "FS"]
    assert saved["extra"]["revised_frames"] == 2
    assert saved["extra"]["agreement_on_test"]["accuracy_5"] == 0.5            # blind: MS vs CS miss, FS hit
    assert saved["extra"]["agreement_on_test"]["dropped_by_human_only"] == 1
