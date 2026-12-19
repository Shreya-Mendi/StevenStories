"""The one-session Colab run: selection on val, the breakdown gate, and the results zip.

Trainers are faked, so these run on the Mac without a GPU.
"""

import json
import zipfile

import pytest

from scripts import colab_session
from scripts.breakdown import optimize as bopt
from scripts.shotcheck import optimize as sopt


def test_shotcheck_selection_uses_val_and_breaks_ties_toward_fewer_params(monkeypatch, tmp_path):
    from src.almighty import runlog
    monkeypatch.setattr(runlog, "OUTPUTS", tmp_path)
    vals = {"features": 0.61, "partial": 0.66, "full": 0.66}
    out = sopt.run(train_fn=lambda cfg: {"best_val_macro_f1": vals[cfg.freeze], "params": {}, "checkpoint_sha256": "x"})
    assert out["selected"] == "partial"        # tie with full -> fewer trainable params wins
    assert json.loads((tmp_path / "shotcheck_dl_selection.json").read_text())["metrics"]["selected"] == "partial"


def _fake_breakdown_main(outputs, losses, sweep_scores):
    def main(argv):
        args = dict(zip(argv[::2], argv[1::2]))
        name = args["--run-name"]
        log = {"history": [{"loss": l} for l in losses]}
        if name.startswith("dl_sweep_"):
            log["best_val_f1_within_1_subset"] = sweep_scores[name]
        if name == "deep_learning":
            log.update({"val_f1_within_1": 0.85, "threshold": 0.6, "best_val_f1_within_1_subset": 0.84})
        (outputs / f"breakdown_{name}_training.json").write_text(json.dumps(log))
    return main


def test_breakdown_sweep_picks_best_val_and_runs_the_winner(monkeypatch, tmp_path):
    from src.almighty import runlog
    monkeypatch.setattr(runlog, "OUTPUTS", tmp_path)
    monkeypatch.setattr(bopt, "OUTPUTS", tmp_path)
    scores = {"dl_sweep_partial_lr1e-05": 0.70, "dl_sweep_partial_lr3e-05": 0.78,
              "dl_sweep_partial_lr5e-05": 0.76, "dl_sweep_full_lr2e-05": 0.78}
    out = bopt.run(main_fn=_fake_breakdown_main(tmp_path, [2.0] * 10 + [1.0] * 10, scores))
    assert out["selected"] == ("partial", 3e-5)    # tie with full -> earlier grid entry
    sel = json.loads((tmp_path / "breakdown_dl_selection.json").read_text())["metrics"]
    assert sel["full_run_val_f1_within_1"] == 0.85 and sel["selected"] == {"freeze": "partial", "lr": 3e-5}


def test_breakdown_gate_stops_when_loss_does_not_fall(monkeypatch, tmp_path):
    monkeypatch.setattr(bopt, "OUTPUTS", tmp_path)
    with pytest.raises(RuntimeError, match="GATE FAILED"):
        bopt.run(main_fn=_fake_breakdown_main(tmp_path, [1.0] * 20, {}))


def test_pack_results_keeps_relative_paths(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "shotcheck_resnet50_partial.pt").write_bytes(b"w")
    (tmp_path / "data" / "outputs").mkdir(parents=True)
    (tmp_path / "data" / "outputs" / "shotcheck_test_summary.json").write_text("{}")
    (tmp_path / "data" / "outputs" / "breakdown_x.json").write_text("{}")
    z = colab_session.pack_results("shotcheck_results", ["models/shotcheck_*.pt", "data/outputs/shotcheck_*.json"],
                                   root=tmp_path)
    with zipfile.ZipFile(z) as f:
        assert sorted(f.namelist()) == ["data/outputs/shotcheck_test_summary.json", "models/shotcheck_resnet50_partial.pt"]


def test_a100_notebook_is_documented_and_holds_no_model_code():
    from src.almighty.runlog import ROOT
    nb = json.loads((ROOT / "notebooks" / "colab_a100_run.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    notes = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    for banned in ("def ", "class ", "from_pretrained", "nn.", "import torch", "from torch", "optim."):
        assert banned not in code, banned
    # order matters: a non-A100 runtime and a token that cannot write are refused before any stage starts
    assert code.index("require_a100()") < code.index("HubStore(HF_REPO") < code.index("run_shotcheck(STORE)")
    assert code.index("run_shotcheck(STORE)") < code.index("run_breakdown(STORE)")
    assert "drive.mount" not in code                          # no Drive: results go to the private repo + zips
    # one cell per stage: no step logic in the notebook (the drivers in scripts/colab_run.py do it)
    for step_call in ("sopt.", "bopt.", "files.download", "pack_results"):
        assert step_call not in code, step_call
    for section in ("Data pipeline", "Architecture", "Validation", "How this cell runs", "If this fails",
                    "Troubleshooting", "run_log.txt", "last_error.txt", "write** access", "Download"):
        assert section in notes, section
    assert "—" not in code + notes


class FakeHubApi:
    """Records calls instead of talking to huggingface.co."""

    def __init__(self, user="ShreyaMendi"):
        self.user, self.repos, self.commits = user, [], []

    def whoami(self):
        return {"name": self.user}

    def create_repo(self, repo_id, private, exist_ok, repo_type):
        self.repos.append((repo_id, private, repo_type))

    def create_commit(self, repo_id, operations, commit_message, repo_type):
        self.commits.append((commit_message, sorted(op.path_in_repo for op in operations)))


def test_hub_store_fails_fast_and_commits_under_the_run_prefix(tmp_path):
    from scripts.colab_run import HubStore
    # a token that belongs to someone else is refused before anything is created
    with pytest.raises(PermissionError, match="belongs to 'someone'"):
        HubStore("ShreyaMendi/almighty-steven-runs", api=FakeHubApi(user="someone"))

    api = FakeHubApi()
    store = HubStore("ShreyaMendi/almighty-steven-runs", api=api)
    assert api.repos == [("ShreyaMendi/almighty-steven-runs", True, "model")]       # private, model repo
    assert api.commits[0] == ("write check", ["runs/a100/.write_check"])             # write access proven up front

    ckpt = tmp_path / "w.pt"
    ckpt.write_bytes(b"weights")
    store.commit({"shotcheck/artifacts/models/w.pt": ckpt}, {"shotcheck/gate.done": "{}"}, "shotcheck: gate")
    assert api.commits[1] == ("shotcheck: gate", ["runs/a100/shotcheck/artifacts/models/w.pt",
                                                  "runs/a100/shotcheck/gate.done"])


def test_hub_store_reads_missing_files_as_none(monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError
    from scripts.colab_run import HubStore

    def missing(*a, **k):
        raise EntryNotFoundError("not there")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", missing)
    store = HubStore("ShreyaMendi/almighty-steven-runs", api=FakeHubApi())
    assert store.read_text("shotcheck/gate.done") is None
