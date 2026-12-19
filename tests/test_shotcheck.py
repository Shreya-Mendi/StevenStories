"""Shotcheck stage: labels, dataset build, features, the three models and the scorecard.

Expected outputs are written before running. The dataset tests build fake downloads in a tmp dir:
trailershotscale/data.json + images/{tt...}_shot_{n}_{k}.jpg, and shotbench/test.tsv +
extracted/image/{id}.jpg, in the same layout as the real files.
"""

import json
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts.shotcheck.features import extract_features, hist_dim, hog_dim, split_features
from scripts.shotcheck.frames import trim_black_bars
from scripts.shotcheck.labels import SCALE5, SHOTBENCH_TO_SCALE5, UNPARSED, scale5_to_scale3, shotbench_to_scale5
from scripts.shotcheck.make_dataset import (COLUMNS, build_dataset, load_split, middle_frames, parse_trailer_name,
                                            split_films)
from scripts.shotcheck.scorecard import check_alignment, read_predictions, score, write_predictions
from scripts.shotcheck.train_classical import C_GRID, to_labels, tune
from scripts.shotcheck.train_naive import ClassPriorGuesser
from scripts.shotcheck.vlm_reference import PROMPT, parse_choice, parse_label


def flat_frame(film_idx, shot, frame, label):
    return np.full((12, 20, 3), 40 + 30 * SCALE5.index(label), dtype=np.uint8)


def make_trailer(root, n_films, shots_per_film, frames=6, label_at=None, frame_at=flat_frame):
    """Fake trailerShotScale download. Returns the list of film ids."""
    label_at = label_at or (lambda f, s: SCALE5[(f + s) % 5])
    tdir = root / "trailershotscale" / "images"
    tdir.mkdir(parents=True)
    images, labels, films = [], [], []
    for f in range(n_films):
        film = f"tt{1000000 + f}"
        films.append(film)
        for s in range(shots_per_film):
            label = label_at(f, s)
            for k in range(frames):
                name = f"{film}_shot_{s:04d}_{k}.jpg"
                Image.fromarray(frame_at(f, s, k, label)).save(tdir / name)
                images.append(name)
                labels.append(label)
    (root / "trailershotscale" / "data.json").write_text(
        json.dumps({"images": images, "labels": labels, "values": [SCALE5.index(x) for x in labels]}))
    return films


def make_shotbench(root, answers):
    """Fake ShotBench: one shot-size question per answer, plus one unrelated question."""
    sdir = root / "shotbench" / "extracted" / "image"
    sdir.mkdir(parents=True)
    rows = []
    for i, ans in enumerate(answers):
        name = f"IMG{i:04d}.jpg"
        Image.fromarray(np.full((12, 20, 3), 50, dtype=np.uint8)).save(sdir / name)
        opts = {"A": ans, "B": "Wide", "C": "Medium", "D": "Close Up"}
        rows.append({"index": i, "type": '["image"]', "path": str([f"image/{name}"]),
                     "question": "What's the shot size of this shot?", "options": json.dumps(opts),
                     "answer": "A", "category": "shot size"})
    rows.append({"index": 999, "type": '["image"]', "path": str(["image/OTHER.jpg"]), "question": "Lighting?",
                 "options": json.dumps({"A": "Hard"}), "answer": "A", "category": "lighting"})
    pd.DataFrame(rows).to_csv(root / "shotbench" / "test.tsv", sep="\t", index=False)


SHOTBENCH_ANSWERS = ["Extreme Close Up", "Close Up", "Medium Close Up", "Medium", "Medium Wide", "Wide",
                     "Extreme Wide", "Close Up, Medium Close Up", "Medium, Medium Wide"]


# --- labels ---------------------------------------------------------------------------------

def test_shotbench_answers_map_to_movieshots_classes():
    assert SHOTBENCH_TO_SCALE5 == {"Extreme Close Up": "ECS", "Close Up": "CS", "Medium Close Up": "CS",
                                   "Medium": "MS", "Medium Wide": "FS", "Wide": "LS", "Extreme Wide": "LS"}
    assert shotbench_to_scale5("Close Up, Medium Close Up") == "CS"     # both land in CS: keep
    assert shotbench_to_scale5("Extreme Wide, Wide") == "LS"
    assert shotbench_to_scale5("Medium, Medium Wide") is None           # spans MS and FS: ambiguous
    assert shotbench_to_scale5("Bird's eye") is None
    assert [scale5_to_scale3(c) for c in SCALE5] == ["close", "close", "medium", "wide", "wide"]
    assert scale5_to_scale3(UNPARSED) == UNPARSED


# --- make_dataset ---------------------------------------------------------------------------

def test_trailer_names_split_counts_and_middle_frame():
    assert parse_trailer_name("tt0444850_shot_0014_2.jpg") == {"film": "tt0444850", "shot": 14, "frame": 2}
    assert parse_trailer_name("poster.jpg") is None
    s = split_films([f"tt{i}" for i in range(20)], seed=0)
    assert sorted(Counter(s.values()).items()) == [("test", 3), ("train", 14), ("val", 3)]
    assert s == split_films([f"tt{i}" for i in reversed(range(20))], seed=0)   # order of input does not matter
    df = pd.DataFrame({"film": ["a"] * 6 + ["b"] * 4, "shot": [0] * 6 + [1] * 4, "frame": list(range(6)) + [3, 1, 0, 2]})
    assert middle_frames(df)["frame"].tolist() == [3, 2]


def test_build_dataset_splits_by_film_and_keeps_one_frame_per_eval_shot(tmp_path):
    films = make_trailer(tmp_path, n_films=20, shots_per_film=2, frames=6)
    make_shotbench(tmp_path, SHOTBENCH_ANSWERS)
    out = tmp_path / "processed"
    stats = build_dataset(tmp_path, out, tmp_path / "stats.json", seed=0)
    splits = {s: load_split(s, out) for s in ("train", "val", "test", "shotbench")}

    for df in splits.values():
        assert list(df.columns) == COLUMNS
    # 20 films -> 14 / 3 / 3; train keeps 6 frames per shot, val and test keep the middle one
    assert {s: splits[s]["film"].nunique() for s in ("train", "val", "test")} == {"train": 14, "val": 3, "test": 3}
    assert {s: len(splits[s]) for s in ("train", "val", "test")} == {"train": 14 * 2 * 6, "val": 6, "test": 6}
    assert set(splits["val"]["frame"]) == set(splits["test"]["frame"]) == {3}
    # no film in two splits, every film somewhere
    sets = [set(splits[s]["film"]) for s in ("train", "val", "test")]
    assert set.union(*sets) == set(films) and sum(map(len, sets)) == 20
    # paths are relative to the data root and resolve
    assert all((tmp_path / p).exists() for p in splits["test"]["path"])
    assert splits["test"]["path"].iloc[0].startswith("trailershotscale/images/")

    # ShotBench: 9 answers, the MS/FS one is ambiguous -> 8 rows; CU+MCU -> CS
    sb = splits["shotbench"]
    assert len(sb) == 8 and stats["shotbench_dropped_ambiguous"]["count"] == 1
    assert dict(zip(sb["label_raw"], sb["label5"]))["Close Up, Medium Close Up"] == "CS"
    assert sb["path"].iloc[0] == "shotbench/extracted/image/IMG0000.jpg"
    assert json.loads((tmp_path / "stats.json").read_text())["splits"]["train"]["films"] == 14

    # same seed, same split
    build_dataset(tmp_path, tmp_path / "again", tmp_path / "stats2.json", seed=0)
    assert load_split("test", tmp_path / "again").equals(splits["test"])


def test_black_frames_are_dropped_and_eval_takes_the_middle_visible_frame(tmp_path):
    # Found in the data look: 3.6% of train frames are fades with no visible content but a label.
    def fades(f, s, k, label):
        black = (s == 0 and k in (2, 3)) or s == 1      # shot 0: fade mid-shot; shot 1: all black
        return np.zeros((12, 20, 3), np.uint8) if black else flat_frame(f, s, k, label)

    make_trailer(tmp_path, n_films=20, shots_per_film=3, frames=6, frame_at=fades)
    make_shotbench(tmp_path, ["Wide"])
    stats = build_dataset(tmp_path, tmp_path / "p", tmp_path / "s.json", seed=0)
    test = load_split("test", tmp_path / "p")
    # shot 1 is gone everywhere; shot 0 keeps frames 0, 1, 4, 5 and the middle visible one is 4
    assert set(test["shot"]) == {0, 2}
    assert test.loc[test["shot"] == 0, "frame"].tolist() == [4, 4, 4]
    train = load_split("train", tmp_path / "p")
    assert len(train) == 14 * (4 + 6)
    assert stats["trailer_black_frames_dropped"] == 20 * (2 + 6)


def test_missing_frames_fail_with_what_was_found(tmp_path):
    make_trailer(tmp_path, n_films=4, shots_per_film=1, frames=2)
    make_shotbench(tmp_path, ["Wide"])
    (tmp_path / "trailershotscale" / "images" / "tt1000000_shot_0000_0.jpg").unlink()
    with pytest.raises(FileNotFoundError) as err:
        build_dataset(tmp_path, tmp_path / "p", tmp_path / "s.json")
    msg = str(err.value)
    assert "Frames missing: 1 of 8" in msg and "tt1000000_shot_0000_0.jpg" in msg and "Found 7 image files" in msg


# --- frames and features --------------------------------------------------------------------

def test_black_bars_trimmed_only_when_paired():
    rng = np.random.default_rng(0)
    content = rng.integers(50, 256, size=(100, 200, 3), dtype=np.uint8)

    letterbox = content.copy()
    letterbox[:15] = 0
    letterbox[85:] = 0
    assert trim_black_bars(letterbox).shape == (70, 200, 3)

    pillarbox = content.copy()
    pillarbox[:, :25] = 0
    pillarbox[:, 175:] = 0
    assert trim_black_bars(pillarbox).shape == (100, 150, 3)

    dark_sky = content.copy()
    dark_sky[:30] = 0                       # only on top: part of the shot, keep it
    assert trim_black_bars(dark_sky).shape == (100, 200, 3)

    black = np.zeros((100, 200, 3), dtype=np.uint8)   # fade to black stays whole
    assert trim_black_bars(black).shape == (100, 200, 3)


def test_feature_shapes():
    # 96 x 160 with 16 px cells -> 6 x 10 cells -> 5 x 9 blocks of 2 x 2 cells x 9 orientations
    assert hog_dim() == 5 * 9 * 2 * 2 * 9 == 1620
    assert hist_dim() == 8 * 4 * 4 == 128
    rng = np.random.default_rng(0)
    color = extract_features(rng.integers(0, 256, size=(50, 80, 3), dtype=np.uint8))
    gray = extract_features(rng.integers(0, 256, size=(300, 400), dtype=np.uint8))
    assert color.shape == gray.shape == (1748,)
    assert color.dtype == np.float32
    assert color[1620:].sum() == pytest.approx(1.0, abs=1e-5)


def test_feature_cache_is_reused(tmp_path, monkeypatch):
    raw, out = tmp_path, tmp_path / "processed"
    make_trailer(raw, n_films=8, shots_per_film=2, frames=2)
    make_shotbench(raw, ["Wide"])
    build_dataset(raw, out, tmp_path / "s.json")
    test = load_split("test", out)
    X, y = split_features(test, tmp_path / "f.npz", root=raw, n_jobs=1)
    assert X.shape == (len(test), 1748) and y.shape == (len(test),)

    import scripts.shotcheck.features as features
    monkeypatch.setattr(features, "featurize_paths", lambda *a, **k: pytest.fail("cache not used"))
    X2, _ = split_features(test, tmp_path / "f.npz", root=raw, n_jobs=1)
    assert np.array_equal(X, X2)


# --- naive and classical --------------------------------------------------------------------

def test_naive_guesses_follow_training_frequencies():
    model = ClassPriorGuesser().fit(["CS"] * 6 + ["LS"] * 2 + ["MS"] * 2)
    assert model.priors == {"ECS": 0.0, "CS": 0.6, "MS": 0.2, "FS": 0.0, "LS": 0.2}
    preds = model.predict(1000, seed=0)
    assert set(preds) <= {"CS", "MS", "LS"}
    assert preds == model.predict(1000, seed=0)
    assert 0.55 < preds.count("CS") / 1000 < 0.65


# Ellipse height as a fraction of frame height: big subject = close shot, small = wide.
SUBJECT_HEIGHT = {"ECS": 1.5, "CS": 0.8, "MS": 0.5, "FS": 0.28, "LS": 0.12}


def by_shot(film_idx, shot):
    return SCALE5[shot % 5]


def subject_frame(film_idx, shot, frame, label):
    """Noisy background with one filled ellipse whose size encodes the shot scale."""
    rng = np.random.default_rng(1000 * film_idx + 10 * shot + frame)
    h, w = 72, 128
    img = rng.integers(60, 120, size=(h, w, 3), dtype=np.uint8)
    axis_h = SUBJECT_HEIGHT[label] * h / 2
    center = (int(w / 2 + rng.uniform(-0.1, 0.1) * w), int(h / 2 + rng.uniform(-0.1, 0.1) * h))
    color = tuple(int(c) for c in rng.integers(150, 256, size=3))
    cv2.ellipse(img, center, (max(1, int(axis_h * 0.6)), max(1, int(axis_h))), 0, 0, 360, color, -1)
    return img


def test_classical_beats_naive_when_subject_size_encodes_scale(tmp_path):
    raw, out = tmp_path, tmp_path / "processed"
    # 20 films x 15 shots (3 per class); 14 / 3 / 3 films; train 2 frames per shot, eval 1
    make_trailer(raw, n_films=20, shots_per_film=15, frames=2, label_at=by_shot, frame_at=subject_frame)
    make_shotbench(raw, ["Wide"])
    build_dataset(raw, out, tmp_path / "s.json", seed=0)
    train, val, test = (load_split(s, out) for s in ("train", "val", "test"))
    assert (len(train), len(val), len(test)) == (420, 45, 45)

    Xtr, ytr = split_features(train, tmp_path / "train.npz", root=raw, n_jobs=1)
    Xva, yva = split_features(val, tmp_path / "val.npz", root=raw, n_jobs=1)
    Xte, _ = split_features(test, tmp_path / "test.npz", root=raw, n_jobs=1)
    pipe, C, table = tune(Xtr, ytr, Xva, yva)
    assert C in C_GRID and [r["C"] for r in table] == C_GRID

    classical = score(list(test["label5"]), to_labels(pipe.predict(Xte)))
    naive = score(list(test["label5"]), ClassPriorGuesser().fit(list(train["label5"])).predict(len(test), 0))
    assert classical["scale5"]["n"] == naive["scale5"]["n"] == 45
    assert classical["scale5"]["macro_f1"] >= 0.7
    assert naive["scale5"]["macro_f1"] <= 0.4
    assert classical["scale5"]["macro_f1"] > naive["scale5"]["macro_f1"] + 0.3


# --- scorecard ------------------------------------------------------------------------------

def test_metric_math_on_a_hand_computed_example():
    y_true = ["ECS", "CS", "CS", "MS", "FS", "LS"]
    y_pred = ["ECS", "CS", "MS", "MS", "LS", "LS"]
    m = score(y_true, y_pred)
    five, three = m["scale5"], m["scale3"]
    # 4 of 6 right. F1: ECS 1, CS (P 1, R .5) .6667, MS (P .5, R 1) .6667, FS 0, LS .6667
    assert five["accuracy"] == 0.6667
    assert five["per_class_f1"] == {"ECS": 1.0, "CS": 0.6667, "MS": 0.6667, "FS": 0.0, "LS": 0.6667}
    assert five["macro_f1"] == 0.6
    assert five["confusion"] == [[1, 0, 0, 0, 0],
                                 [0, 1, 1, 0, 0],
                                 [0, 0, 1, 0, 0],
                                 [0, 0, 0, 0, 1],
                                 [0, 0, 0, 0, 1]]
    # 3-class: close,close,close,medium,wide,wide vs close,close,medium,medium,wide,wide
    assert three["accuracy"] == 0.8333
    assert three["per_class_f1"] == {"close": 0.8, "medium": 0.6667, "wide": 1.0}
    assert three["macro_f1"] == 0.8222
    assert three["confusion"] == [[2, 1, 0], [0, 1, 0], [0, 0, 2]]


def test_unparsed_answers_count_as_wrong():
    m = score(["CS", "MS"], ["CS", UNPARSED])["scale5"]
    assert m["accuracy"] == 0.5
    assert m["n_unparsed"] == 1
    assert m["per_class_f1"] == {"ECS": None, "CS": 1.0, "MS": 0.0, "FS": None, "LS": None}
    assert m["macro_f1"] == 0.5
    assert m["confusion"][2] == [0, 0, 0, 0, 0]


def test_predictions_must_cover_the_same_test_frames(tmp_path):
    test = pd.DataFrame({"path": ["a.jpg", "b.jpg", "c.jpg"], "label5": ["CS", "MS", "LS"]})
    write_predictions("m", test, ["CS", "MS", "XX"], {"params": {"total": 1}}, pred_dir=tmp_path)
    preds, meta = read_predictions("m", test, pred_dir=tmp_path)
    assert preds == ["CS", "MS", UNPARSED] and meta == {"params": {"total": 1}}
    assert read_predictions("other", test, pred_dir=tmp_path) is None
    with pytest.raises(ValueError, match="2 predictions but the test split has 3"):
        check_alignment(test, test.head(2))
    with pytest.raises(ValueError, match="do not match"):
        check_alignment(test, test.iloc[::-1])
    with pytest.raises(ValueError):
        write_predictions("m", test, ["CS"], {}, pred_dir=tmp_path)


# --- VLM answer parsing (no model needed) ---------------------------------------------------

def test_vlm_answers_parse_to_one_label():
    cases = {
        "D": "MS",                                  # bare letter: D = Medium
        "C. Medium Close Up": "CS",                  # the longer name wins over "Medium"
        "The answer is E. Medium Wide.": "FS",
        "Extreme Wide": "LS",
        "A": "ECS",
        "Not Close Up, it is a Wide shot": "LS",      # last option named wins
        "I cannot tell": UNPARSED,
    }
    assert {text: parse_label(text) for text in cases} == cases
    for letter, name in zip("ABCDEFG", ["Extreme Close Up", "Close Up", "Medium Close Up", "Medium",
                                        "Medium Wide", "Wide", "Extreme Wide"]):
        assert f"{letter}. {name}" in PROMPT
    # the original ShotBench 4-option format is parsed against its own options
    opts = {"A": "Extreme Close Up", "B": "Medium Close Up", "C": "Close Up", "D": "Medium Wide"}
    assert parse_choice("D", opts) == "Medium Wide" and parse_choice("B. Medium Close Up", opts) == "Medium Close Up"


# --- deep learning (only where torch is installed, i.e. Colab) --------------------------------

def test_resnet_freeze_modes_forward_backward():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from scripts.shotcheck.train_deep_learning import (build_model, class_weights, count_params,
                                                       set_train_mode)

    net = build_model("partial", pretrained=False)
    assert not any(p.requires_grad for p in net.layer3.parameters())
    assert all(p.requires_grad for p in net.layer4.parameters())
    assert count_params(build_model("features", pretrained=False))["trainable"] == 2048 * 5 + 5
    full = build_model("full", pretrained=False)
    assert count_params(full)["trainable"] == count_params(full)["total"]

    set_train_mode(net, "partial")
    assert not net.layer1.training and not net.layer3[0].bn1.training
    assert net.layer4.training and net.fc.training

    out = net(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 5)
    torch.nn.functional.cross_entropy(out, torch.tensor([0, 4])).backward()
    assert net.fc.weight.grad is not None
    assert net.layer1[0].conv1.weight.grad is None

    # balanced weights: n / (k * count); FS and ECS missing -> counted once
    assert torch.allclose(class_weights(["CS", "CS", "LS"]), torch.tensor([0.6, 0.3, 0.6, 0.6, 0.6]))


def test_train_augmentations_never_change_scale():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from scripts.shotcheck.train_deep_learning import SCALE_CHANGING, build_transforms

    train_tf, eval_tf = build_transforms((64, 96), train=True), build_transforms((64, 96), train=False)
    assert not any(isinstance(t, SCALE_CHANGING) for t in train_tf.transforms)
    assert not any(type(t).__name__.startswith("Random") for t in eval_tf.transforms)
    image = Image.fromarray(np.zeros((50, 200, 3), dtype=np.uint8))
    assert tuple(train_tf(image).shape) == tuple(eval_tf(image).shape) == (3, 64, 96)


def test_resnet_tiny_training_run(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from scripts.shotcheck import train_deep_learning as dl

    raw, out = tmp_path, tmp_path / "processed"
    make_trailer(raw, n_films=10, shots_per_film=5, frames=2, label_at=by_shot, frame_at=subject_frame)
    make_shotbench(raw, ["Wide"])
    build_dataset(raw, out, tmp_path / "s.json")
    cfg = dl.TrainConfig(freeze="partial", epochs=1, batch_size=8, image_size=(64, 96), num_workers=0,
                         pretrained=False)
    result = dl.train(cfg, load_split("train", out), load_split("val", out), root=raw,
                      out_path=tmp_path / "ckpt.pt", log=False)
    assert len(result["checkpoint_sha256"]) == 64 and len(result["history"]) == 1
    preds, info = dl.predict_paths(tmp_path / "ckpt.pt", list(load_split("test", out)["path"]), root=raw,
                                   num_workers=0)
    assert len(preds) == 10 and set(preds) <= set(SCALE5)   # 2 test films x 5 shots
    assert info["checkpoint_sha256"] == result["checkpoint_sha256"]


# --- Colab plumbing -------------------------------------------------------------------------

def test_pack_frames_holds_exactly_the_split_frames(tmp_path):
    import tarfile
    from scripts.shotcheck.make_dataset import pack_frames

    raw, out = tmp_path, tmp_path / "processed"
    make_trailer(raw, n_films=8, shots_per_film=2, frames=3)
    make_shotbench(raw, ["Wide", "Medium"])
    build_dataset(raw, out, tmp_path / "s.json")
    archive = pack_frames(tmp_path / "frames.tar", out, raw)
    listed = set(pd.concat(load_split(s, out) for s in ("train", "val", "test", "shotbench"))["path"])
    with tarfile.open(archive) as tar:
        assert set(tar.getnames()) == listed
    # 8 films -> 6 / 1 / 1: train 6 x 2 shots x 3 frames, val and test 2 middle frames, ShotBench 2
    assert len(listed) == 36 + 2 + 2 + 2


def test_notebook_calls_scripts_and_holds_no_model_code():
    from src.almighty.runlog import ROOT

    nb = json.loads((ROOT / "notebooks" / "shotcheck_train.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "/content/drive/MyDrive/almighty-steven" in code and "sys.path.insert" in code
    assert "train(TrainConfig(" in code and "vlm_reference.main(" in code and "evaluate.main(" in code
    for banned in ("def ", "class ", "from_pretrained", "nn.", "import torch", "from torch", "optim."):
        assert banned not in code, banned


def test_ask_counts_cut_off_and_empty_answers(monkeypatch):
    """A fake model: one answer ends with the end token, one hits the token limit, one decodes to ''."""
    import torch
    from scripts.shotcheck import vlm_reference as vr
    EOS, PAD, SPECIAL = 9, 0, 8
    vocab = {1: "B", 2: "The", 3: " shot", SPECIAL: "<|special|>", EOS: "<|im_end|>", PAD: "<|endoftext|>"}

    class Tok:
        pad_token_id = PAD
        padding_side = "left"

        def decode(self, ids, skip_special_tokens=False):
            ids = [int(i) for i in ids if not (skip_special_tokens and int(i) in (EOS, PAD, SPECIAL))]
            return "".join(vocab[i] for i in ids)

    class Inputs(dict):
        def to(self, device):
            return self

    class Proc:
        tokenizer = Tok()

        def apply_chat_template(self, conversations, **kw):
            return Inputs(input_ids=torch.ones((len(conversations), 2), dtype=torch.long))

        def batch_decode(self, rows, skip_special_tokens=True):
            return [self.tokenizer.decode(r, skip_special_tokens) for r in rows]

    class Model:
        device = "cpu"
        generation_config = type("G", (), {"eos_token_id": [EOS]})()

        def generate(self, input_ids, max_new_tokens, do_sample):
            gen = torch.tensor([[1, EOS, PAD], [2, 3, 3], [SPECIAL, EOS, PAD]])
            return torch.cat([input_ids, gen], dim=1)

    monkeypatch.setattr(vr, "load_vlm", lambda model_id: (Model(), Proc()))
    monkeypatch.setattr(vr, "_image", lambda path, max_side=None: None)
    vr.reset_diag()
    answers = vr.ask(["a.jpg", "b.jpg", "c.jpg"], ["q"] * 3)
    assert answers == ["B", "The shot shot", ""]
    assert vr.diag_summary() == {"answers": 3, "hit_token_limit": 1, "empty_answers": 1}
    assert vr.DIAG["empty"] == [{"image": "c.jpg", "tokens": "<|special|><|im_end|><|endoftext|>"}]


def test_shot_sampler_draws_k_frames_per_shot_each_epoch():
    from scripts.shotcheck.train_deep_learning import ShotSampler
    groups = ["a"] * 6 + ["b"] * 6 + ["c"] * 2
    s = ShotSampler(groups, k=1, seed=0)
    s.set_epoch(1)
    e1 = list(s)
    assert len(e1) == len(s) == 3 and sorted({groups[i] for i in e1}) == ["a", "b", "c"]
    draws = set()
    for epoch in range(1, 9):
        s.set_epoch(epoch)
        draws.add(tuple(sorted(s)))
    assert len(draws) > 1                                   # a new draw each epoch
    s.set_epoch(1)
    assert list(s) == e1                                    # same (seed, epoch) -> same frames


def test_discriminative_lrs_and_per_batch_schedules():
    pytest.importorskip("torchvision")
    from scripts.shotcheck.train_deep_learning import (TrainConfig, build_model, make_optimizer, make_scheduler,
                                                       param_groups)
    net = build_model("full", pretrained=False)
    one = param_groups(net, TrainConfig(freeze="full", lr=3e-5))
    assert len(one) == 1 and one[0]["lr"] == 3e-5
    two = param_groups(net, TrainConfig(freeze="full", lr=1e-5, head_lr=1e-3))
    assert [g["name"] for g in two] == ["head", "backbone"] and [g["lr"] for g in two] == [1e-3, 1e-5]
    assert sum(p.numel() for g in two for p in g["params"]) == sum(p.numel() for p in net.parameters())
    frozen = param_groups(build_model("features", pretrained=False), TrainConfig(freeze="features", head_lr=1e-3))
    assert [g["name"] for g in frozen] == ["head"]

    cfg = TrainConfig(freeze="full", lr=1e-5, head_lr=1e-3, schedule="warmup_cosine", epochs=2, warmup_frac=0.1)
    opt = make_optimizer(param_groups(net, cfg), cfg)
    sched, per_batch, total = make_scheduler(opt, cfg, steps_per_epoch=10)
    assert per_batch and total == 20
    seen = []
    for _ in range(total):
        seen.append([g["lr"] for g in opt.param_groups])
        opt.step()
        sched.step()
    assert seen[0][0] < seen[1][0] == 1e-3 and seen[1][1] == 1e-5    # 2-step warmup, ratio kept per group
    assert seen[-1][0] < 1e-4 and seen[-1][1] < 1e-6                  # decayed inside the 2 epochs

    sgd = TrainConfig(freeze="full", optimizer="sgd", lr=3e-3, head_lr=3e-2, schedule="one_cycle", epochs=1)
    opt = make_optimizer(param_groups(net, sgd), sgd)
    sched, per_batch, total = make_scheduler(opt, sgd, steps_per_epoch=10)
    peak = 0.0
    for _ in range(total - 1):
        opt.step()
        sched.step()
        peak = max(peak, opt.param_groups[0]["lr"])
    assert isinstance(opt, __import__("torch").optim.SGD) and abs(peak - 3e-2) < 1e-6


def test_tiny_experiment_run_with_shot_sampling_and_sgd(tmp_path):
    pytest.importorskip("torchvision")
    from scripts.shotcheck import train_deep_learning as dl
    raw, out = tmp_path, tmp_path / "processed"
    make_trailer(raw, n_films=10, shots_per_film=5, frames=3, label_at=by_shot, frame_at=subject_frame)
    make_shotbench(raw, ["Wide"])
    build_dataset(raw, out, tmp_path / "s.json")
    train = load_split("train", out)
    for extra in [dict(head_lr=1e-3, schedule="warmup_cosine", frames_per_shot=1, tag="dlr_shot1"),
                  dict(optimizer="sgd", head_lr=1e-2, schedule="one_cycle", tag="sgd")]:
        cfg = dl.TrainConfig(freeze="full", lr=1e-3, epochs=2, batch_size=8, image_size=(64, 96), num_workers=0,
                             pretrained=False, **extra)
        r = dl.train(cfg, train, load_split("val", out), root=raw, out_path=tmp_path / f"{cfg.run_name}.pt", log=False)
        assert len(r["history"]) == 2
        if cfg.frames_per_shot:
            n_shots = train.groupby(["source", "film", "shot"]).ngroups
            assert all(h["train_frames"] == n_shots < len(train) for h in r["history"])
            assert "head_lr" in r["history"][0]


def test_experiment_plan_picks_on_val_and_reruns_the_winner_with_a_new_seed():
    from scripts.shotcheck import optimize as sopt
    val = {"exp_adamw_bb1e-05": 0.84, "exp_adamw_bb3e-05": 0.86, "exp_adamw_bb0.0001": 0.83,
           "exp_shot1": 0.87, "exp_sgd_bb0.003": 0.85, "exp_sgd_bb0.01": 0.80, "exp_seed1": 0.865}
    calls = []

    def fake_step(name, cfg):
        calls.append((name, cfg))
        return {"best_val_macro_f1": val[name], "epochs_run": 3}

    results, winner = sopt.run_experiment(fake_step)
    names = [n for n, _ in calls]
    assert names == sopt.EXP_STEPS[:-1]
    cfg = dict(calls)
    assert cfg["exp_shot1"].lr == 3e-5 and cfg["exp_shot1"].frames_per_shot == 1      # best backbone LR
    assert cfg["exp_sgd_bb0.003"].frames_per_shot == 1                                # shot1 beat all-frames
    assert cfg["exp_sgd_bb0.003"].head_lr == 0.03 and cfg["exp_sgd_bb0.003"].schedule == "one_cycle"
    assert winner == "exp_shot1" and cfg["exp_seed1"].seed == 1
    assert cfg["exp_seed1"].run_name == "full_dlr_bb3e-05_shot1_seed1"
    assert all(c.freeze == "full" for c in cfg.values())
