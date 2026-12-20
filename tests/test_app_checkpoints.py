"""Smoke test: every checkpoint the app uses loads, with a head the size of its classes, and runs.

CLAUDE.md: "A smoke test loads every checkpoint the app uses" (the UAV app built a 2-class head for
6-class checkpoints). The list comes from the app itself (scripts/producer/framing.CHECKPOINTS), so a
checkpoint added to the app is tested without editing this file. Checkpoints live off-repo in models/
under STEVEN_HOME (default: the repo); a missing file is skipped, not failed. When the run that made a
checkpoint logged its sha256 in data/outputs, the file must match it.
"""

import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from scripts.producer.framing import CHECKPOINTS, FramingCheck, file_sha256, load_grader  # noqa: E402
from scripts.shotcheck.labels import SCALE5  # noqa: E402
from scripts.story import interview  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("STEVEN_HOME") or ROOT)


def logged_sha(checkpoint: Path) -> str | None:
    """The sha256 the training run recorded for this checkpoint (its results JSON names the file)."""
    for outputs in (HOME / "data" / "outputs", ROOT / "data" / "outputs"):
        for p in sorted(outputs.glob("shotcheck*.json")):
            try:
                r = json.loads(p.read_text())
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if r.get("checkpoint_sha256") and Path(str(r.get("checkpoint") or "")).name == checkpoint.name:
                return r["checkpoint_sha256"]
    return None


def test_every_render_mode_has_a_framing_checkpoint():
    assert set(CHECKPOINTS) == set(interview.MODES)


@pytest.mark.parametrize("mode", sorted(CHECKPOINTS))
def test_checkpoint_loads_with_the_right_head_and_runs(mode):
    path = HOME / CHECKPOINTS[mode]
    if not path.is_file():
        pytest.skip(f"{path} is not on this machine")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    n = len(ckpt["classes"])
    assert list(ckpt["classes"]) == SCALE5
    assert ckpt["state_dict"]["fc.weight"].shape == (n, 2048)

    net, cfg, classes = load_grader(path)            # the exact loader the app uses
    assert classes == SCALE5 and net.fc.out_features == n and not net.training
    with torch.no_grad():
        out = net(torch.zeros(2, 3, *cfg["image_size"]))
    assert out.shape == (2, n)

    sha = logged_sha(path)
    if sha is not None:
        assert file_sha256(path) == sha, f"{path.name} differs from the file its run logged"


def test_framing_check_reads_a_still_end_to_end(tmp_path):
    from PIL import Image
    if not (HOME / CHECKPOINTS["live_action"]).is_file():
        pytest.skip("live-action checkpoint not on this machine")
    still = tmp_path / "still.png"
    Image.new("RGB", (832, 480), (90, 120, 160)).save(still)
    probs = FramingCheck(HOME, tmp_path).read("live_action", [still])[0]
    assert set(probs) == set(SCALE5) and sum(probs.values()) == pytest.approx(1.0, abs=1e-4)


def test_a_checkpoint_trained_on_other_classes_is_refused(tmp_path):
    """The UAV bug, caught here: a head built for the wrong number of classes never loads."""
    bad = tmp_path / "six_classes.pt"
    torch.save({"classes": ["a", "b", "c", "d", "e", "f"], "config": {"freeze": "full", "image_size": (224, 384)},
                "state_dict": {}}, bad)
    with pytest.raises(ValueError, match="expected"):
        load_grader(bad)
