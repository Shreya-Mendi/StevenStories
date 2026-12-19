"""The Colab drivers, end to end on a CPU before the A100 is spent (about 2 minutes).

Runs scripts.colab_run.smoke(): both stages on a tiny copy of the project (real frames and screenplay
text, a tiny ModernBERT, ResNet without ImageNet weights, a fake VLM, no downloads), then again on a
"fresh machine" with local outputs deleted. Expected: every step finishes and leaves a .done marker
on the first run; the second run restores outputs from Drive and skips every step.
"""

import pytest

from src.almighty.runlog import ROOT

pytestmark = pytest.mark.skipif(
    not (ROOT / "data/processed/breakdown/train_units.parquet").exists()
    or not (ROOT / "data/raw/trailershotscale").exists(),
    reason="needs the Mac's local data (breakdown tables and trailerShotScale frames)")

SHOTCHECK_STEPS = {"gate", "train_features", "train_partial", "train_full", "select", "replication_t256",
                   "grade_vlm_shotvl_t256", "grade_vlm_qwen3vl_t256", "exp_adamw_bb1e-05", "exp_adamw_bb3e-05",
                   "exp_adamw_bb0.0001", "exp_shot1", "exp_sgd_bb0.003", "exp_sgd_bb0.01", "exp_seed1",
                   "exp_select", "evaluate_r2"}
BREAKDOWN_STEPS = {"gate", "sweep_dl_sweep_partial_lr1e-05", "sweep_dl_sweep_partial_lr3e-05",
                   "sweep_dl_sweep_partial_lr5e-05", "sweep_dl_sweep_full_lr2e-05", "full", "select", "evaluate"}


def test_drivers_run_end_to_end_and_resume_on_a_fresh_machine():
    from scripts.colab_run import smoke
    r = smoke()
    assert {m.removesuffix(".done") for m in r["done_markers"]["shotcheck"]} == SHOTCHECK_STEPS
    assert {m.removesuffix(".done") for m in r["done_markers"]["breakdown"]} == BREAKDOWN_STEPS
    for stage, log in r["second_run"].items():
        assert ": start" not in log, f"{stage}: a finished step ran again"
        assert "FAILED" not in log
    assert r["restored_on_rerun"]["shotcheck"] > 0 and r["restored_on_rerun"]["breakdown"] > 0
    assert all(r["restored_files_exist"].values())
    for stage in ("shotcheck", "breakdown"):
        assert "result test" in r["logs"][stage] and f"=== {stage} stage finished" in r["logs"][stage]


WRITER_STEPS = {"bakeoff_qwen3.5-9b", "bakeoff_gemma4-12b", "bakeoff_qwen3.6-27b", "pick", "gate", "sweep_lr0.001",
                "sweep_lr0.003", "train_ft_acclaimed", "train_ft_all", "test_naive", "test_retrieval",
                "test_ft_acclaimed", "test_ft_all", "judge_instrument", "judge_naive", "judge_retrieval",
                "judge_ft_acclaimed", "judge_ft_all", "evaluate"}


@pytest.mark.skipif(not (ROOT / "data/processed/writer/test_packs.parquet").exists(), reason="writer data not built")
def test_writer_driver_runs_end_to_end_and_resumes_on_a_fresh_machine():
    from huggingface_hub import try_to_load_from_cache
    from scripts.colab_run import SMOKE_TOKENIZER, smoke_writer
    if not isinstance(try_to_load_from_cache(SMOKE_TOKENIZER, "tokenizer_config.json"), str):
        pytest.skip("Qwen3 tokenizer not cached")
    r = smoke_writer()
    assert {m.removesuffix(".done") for m in r["done_markers"]} == WRITER_STEPS
    assert ": start" not in r["second_run"] and "FAILED" not in r["log"]
    assert r["checkpoints_left"] == [] and all(r["adapters_restored"])
    by_tier = r["summary"]["metrics"]["by_tier"]
    assert set(by_tier) == {"naive", "retrieval", "ft_acclaimed", "ft_all"}
    assert {m["n"] for m in by_tier.values()} == {6}                     # every tier on the same cards
    assert all(m["fool_rate"] is None for m in by_tier.values())         # the untrusted judge is not reported
