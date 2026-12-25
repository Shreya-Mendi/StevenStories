import json

from src.almighty import runlog


def test_save_results_records_code_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "OUTPUTS", tmp_path)
    path = runlog.save_results(
        "unit_test", stage="breakdown", model="naive", split="test",
        n={"films": 2}, metrics={"f1": 0.5}, code_files=["src/almighty/runlog.py"], seed=0,
    )
    rec = json.loads(path.read_text())
    assert rec["metrics"] == {"f1": 0.5}
    assert len(rec["code_sha256"]) == 64
    assert rec["code_sha256"] == runlog.code_hash(["src/almighty/runlog.py"])


def test_saved_paths_leave_out_this_computers_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "OUTPUTS", tmp_path)
    code = runlog.ROOT / "src" / "almighty" / "runlog.py"
    path = runlog.save_results("unit_test", stage="film", model="none", split="test", n={}, metrics={}, code_files=[code],
                               config={"story": f"{runlog.ROOT}/.claude/worktrees/agent-1/stories/a/story.json"})
    rec = json.loads(path.read_text())
    assert rec["code_files"] == ["src/almighty/runlog.py"] and rec["config"]["story"] == "stories/a/story.json"
