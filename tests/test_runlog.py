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
