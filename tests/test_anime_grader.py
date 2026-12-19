"""Anime grader (shotcheck, anime mode): the training-script options it needs and its own helpers.

Expected values are written before running. Torch tests skip where torch is not installed.
"""

import fnmatch
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts.shotcheck import anime_grader as ag
from scripts.shotcheck.labels import SCALE5
from scripts.shotcheck.make_dataset import build_dataset, load_split
from tests.test_shotcheck import by_shot, make_shotbench, make_trailer, subject_frame


def test_device_picker_prefers_cuda_then_mps_then_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    from scripts.shotcheck import train_deep_learning as dl

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert dl.pick_device().type == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert dl.pick_device().type == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert dl.pick_device().type == "cpu"


def test_anime_files_never_take_live_action_names():
    pytest.importorskip("torch")
    from scripts.shotcheck.train_deep_learning import TrainConfig, checkpoint_path

    # live-action names unchanged, so the A100 runs reproduce and evaluate.py finds them
    assert TrainConfig().name == "resnet50_partial"
    assert checkpoint_path("full").name == "shotcheck_resnet50_full.pt"
    cfg = ag.base_cfg(freeze="full", lr=3e-5, tag="la")
    assert cfg.name == "anime_resnet50_full_la"
    path = checkpoint_path(cfg.run_name, cfg.domain)
    assert path.name == "shotcheck_anime_resnet50_full_la.pt"
    assert not fnmatch.fnmatch(path.name, "shotcheck_resnet50_*.pt")      # evaluate.py's glob
    assert ag.run_log_path(cfg.run_name).name == "shotcheck_anime_deep_learning_train_full_la.json"
    assert (cfg.batch_size, cfg.seed, cfg.keep_checkpoint) == (32, 0, True)


def test_init_from_checkpoint_keeps_weights_and_freeze_plan(tmp_path):
    torch = pytest.importorskip("torch")
    from scripts.shotcheck.train_deep_learning import build_model, init_from_checkpoint

    source = build_model("full", pretrained=False)
    torch.save({"state_dict": source.state_dict(), "classes": SCALE5, "config": {"freeze": "full"}},
               tmp_path / "la.pt")
    net = build_model("partial", pretrained=False)
    init_from_checkpoint(net, tmp_path / "la.pt")
    assert torch.equal(net.fc.weight, source.fc.weight)                   # the 5-class head is kept
    assert torch.equal(net.layer1[0].conv1.weight, source.layer1[0].conv1.weight)
    assert not any(p.requires_grad for p in net.layer3.parameters())      # freeze plan still holds
    assert all(p.requires_grad for p in net.layer4.parameters())

    torch.save({"state_dict": source.state_dict(), "classes": ["A", "B"], "config": {}}, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        init_from_checkpoint(build_model("full", pretrained=False), tmp_path / "bad.pt")


def test_adabn_sets_running_stats_to_the_target_average():
    torch = pytest.importorskip("torch")
    from scripts.shotcheck.train_deep_learning import adapt_batchnorm

    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.BatchNorm2d(4, momentum=0.1))
    weight = net[0].weight.clone()
    batches = [(torch.randn(8, 3, 5, 5) * 3 + 2, torch.zeros(8)) for _ in range(4)]   # equal batch sizes
    with torch.no_grad():
        expected = torch.stack([net[0](x).mean(dim=(0, 2, 3)) for x, _ in batches]).mean(0)
    adapt_batchnorm(net, batches, torch.device("cpu"))
    assert torch.allclose(net[1].running_mean, expected, atol=1e-5)
    assert torch.equal(net[0].weight, weight)                              # no weight moved
    assert net[1].momentum == 0.1 and not net.training


def test_tiny_run_from_a_checkpoint_keeps_no_file_when_told(tmp_path):
    pytest.importorskip("torch")
    from scripts.shotcheck import train_deep_learning as dl

    raw, out = tmp_path, tmp_path / "processed"
    make_trailer(raw, n_films=10, shots_per_film=5, frames=2, label_at=by_shot, frame_at=subject_frame)
    make_shotbench(raw, ["Wide"])
    build_dataset(raw, out, tmp_path / "s.json")
    tr, va = load_split("train", out), load_split("val", out)
    small = dict(epochs=1, batch_size=8, image_size=(64, 96), num_workers=0, pretrained=False)
    first = dl.train(dl.TrainConfig(freeze="full", **small), tr, va, root=raw, out_path=tmp_path / "la.pt", log=False)
    before = sorted(p.name for p in tmp_path.iterdir())
    second = dl.train(dl.TrainConfig(freeze="partial", init_checkpoint=str(tmp_path / "la.pt"),
                                     keep_checkpoint=False, domain="anime", **small),
                      tr, va, root=raw, log=False)
    assert second["checkpoint"] is None and second["checkpoint_sha256"] is None
    assert second["init_checkpoint_sha256"] == first["checkpoint_sha256"]
    assert second["epochs_run"] == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_nested_subsets_are_stratified_and_nested():
    labels = ["ECS"] * 10 + ["CS"] * 30 + ["MS"] * 30 + ["FS"] * 20 + ["LS"] * 10
    df = pd.DataFrame({"label5": labels, "path": [f"f{i}.jpg" for i in range(100)]})
    small, big = ag.nested_subset(df, 20), ag.nested_subset(df, 50)
    assert set(small.index) <= set(big.index)
    assert small["label5"].value_counts().to_dict() == {"CS": 6, "MS": 6, "FS": 4, "ECS": 2, "LS": 2}
    assert len(big) == 50
    assert ag.nested_subset(df, 20).index.equals(small.index)             # seeded


def test_training_budget_scales_with_the_slice_and_is_capped():
    assert ag.budget(2262, 2262) == (15, 3)        # the live-action recipe at full size
    assert ag.budget(1000, 2262) == (34, 7)
    assert ag.budget(250, 2262) == (40, 8)         # capped


def test_every_row_has_the_same_n_and_blind_uses_only_labeled_frames():
    test_df = pd.DataFrame({"label5": ["CS", "MS", "FS", "LS"], "shot": [1, 2, 3, 4]})
    blind = pd.Series(["CS", "DROP", None, "MS"])
    mask = blind.isin(SCALE5)
    r = ag._row(["CS", "MS", "FS", "FS"], {}, test_df, blind, mask)
    assert r["final"]["scale5"]["n"] == 4 and r["final"]["scale5"]["accuracy"] == 0.75
    assert r["blind"]["scale5"]["n"] == 2 and r["blind"]["scale5"]["accuracy"] == 0.5   # CS ok, MS vs FS wrong
    with pytest.raises(ValueError):
        ag._row(["CS"], {}, test_df, blind, mask)


def test_captioned_sheet_lays_out_rows(tmp_path):
    paths = []
    for i in range(7):
        p = tmp_path / f"{i}.jpg"
        Image.fromarray(np.full((90, 160, 3), 30 * i, dtype=np.uint8)).save(p)
        paths.append((p, f"#{i}"))
    sheet = ag.captioned_sheet(paths, tmp_path / "s.jpg", cols=5, thumb=(64, 36))
    assert Image.open(sheet).size == (5 * 70, 2 * (36 + 30 + 6))


def test_selected_anime_checkpoint_loads():
    """Smoke test for the checkpoint the app will use in anime mode (skips until it exists)."""
    pytest.importorskip("torch")
    from scripts.shotcheck.scorecard import file_sha256
    from scripts.shotcheck.train_deep_learning import load_checkpoint

    if not ag.out_path("selection").exists():
        pytest.skip("no anime model selected yet")
    sel = json.loads(ag.out_path("selection").read_text())
    path = ag.ROOT / sel["checkpoint"]
    if not path.exists():
        pytest.skip(f"{path.name} is not on this machine")
    assert file_sha256(path) == sel["checkpoint_sha256"]
    net, cfg = load_checkpoint(path)
    assert net.fc.out_features == len(SCALE5) and cfg["domain"] == "anime"


def test_lr_sweep_extends_past_an_edge_winner_and_stops_inside(monkeypatch, tmp_path):
    """Val F1 peaks at 2.7e-4 (fake). From 3e-5, the sweep tries 1e-5 and 9e-5, extends to 2.7e-4
    (9e-5 was the top edge), then to 8.1e-4 (2.7e-4 was the top edge), and stops: the peak is inside."""
    peak = 2.7e-4
    f1 = lambda lr: round(0.8 - abs(np.log(lr / peak)) / 50, 4)
    tried = []

    def fake_run(cfg, train_df=None):
        tried.append(cfg.lr)
        return {"run_name": cfg.run_name, "lr": cfg.lr, "best_val_macro_f1": f1(cfg.lr),
                "checkpoint": f"models/{cfg.run_name}.pt", "checkpoint_sha256": "x"}

    saved = {}
    monkeypatch.setattr(ag, "run", fake_run)
    monkeypatch.setattr(ag, "live_action_checkpoint", lambda: (ag.ROOT / "models" / "la.pt", "full"))
    monkeypatch.setattr(ag, "read", lambda step: {"metrics": {"winner_mode": "full", "by_mode": {"full": {
        "run_name": "full_la", "lr": 3e-5, "best_val_macro_f1": f1(3e-5), "checkpoint": "m.pt",
        "checkpoint_sha256": "y"}}}})
    monkeypatch.setattr(ag, "save", lambda step, **kw: saved.setdefault(step, kw))
    monkeypatch.setattr(ag, "run_log_path", lambda name: tmp_path / "log.json")
    (tmp_path / "log.json").write_text(json.dumps({"config": {}}))
    ag.lr_sweep()
    assert [f"{lr:.2g}" for lr in tried] == ["1e-05", "9e-05", "0.00027", "0.00081"]
    assert saved["selection"]["metrics"]["lr"] == pytest.approx(2.7e-4)
    assert saved["lr"]["metrics"]["extensions"] == 2 and not saved["lr"]["metrics"]["selected_is_grid_edge"]
