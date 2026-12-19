"""ModernBERT breakdown tagger: window plumbing and a CPU mini-fit gate before any GPU run.

A tiny random-weight ModernBERT and a word-level tokenizer built from the synthetic corpus, so
nothing is downloaded. The gate: training loss must fall to under 70% of its start within 60 steps
(8 epochs over ~7 batches),
and predictions must line up with the evaluation format.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tests.test_breakdown_models import KITCHEN, STREET, _corpus  # noqa: E402
from scripts.breakdown import train_deep_learning as dl  # noqa: E402


@pytest.fixture(scope="module")
def tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {t: k for k, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(set((KITCHEN + " " + STREET).split())))}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]",
                                   cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")


def _tiny_backbone(tokenizer):
    from transformers import ModernBertConfig, ModernBertModel
    cfg = ModernBertConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=2, max_position_embeddings=256, local_attention=64,
                           pad_token_id=tokenizer.pad_token_id, cls_token_id=tokenizer.cls_token_id,
                           sep_token_id=tokenizer.sep_token_id, bos_token_id=tokenizer.cls_token_id,
                           eos_token_id=tokenizer.sep_token_id)
    return ModernBertModel(cfg)


def test_windows_cover_every_unit_and_mask_first(tokenizer):
    units, _ = _corpus(3, seed=1)
    w = dl.make_windows(units, max_len=64, unit_max_tokens=8, overlap=False)
    assert sorted(np.concatenate(w).tolist()) == list(range(len(units)))
    wo = dl.make_windows(units, max_len=64, unit_max_tokens=8, overlap=True)
    assert set(np.concatenate(wo).tolist()) == set(range(len(units)))
    token_ids = dl.tokenize_units(units, tokenizer, 8)
    ids, markers = dl.pack(w[1], token_ids, tokenizer)
    assert ids[0] == tokenizer.cls_token_id and len(markers) == len(w[1])
    assert all(ids[m - 1] in (tokenizer.cls_token_id, tokenizer.sep_token_id) for m in markers)
    labels = dl.unit_labels(units, _corpus(3, seed=1)[1])
    batch = dl.collate([(ids, markers, w[1])], tokenizer.pad_token_id, labels, units["i"].to_numpy())
    # w[1] starts mid-film, so its first unit's boundary label is masked.
    assert units["i"].iloc[w[1][0]] != 0 and batch["boundary"][0].item() == dl.IGNORE


def test_minifit_loss_falls_and_predictions_align(tokenizer, tmp_path, monkeypatch):
    tu, ts = _corpus(10, seed=1)
    vu, vs = _corpus(3, seed=2)
    cfg = dl.Config(max_len=64, unit_max_tokens=8, batch_size=8, lr=3e-3, epochs=8, freeze="full",
                    eval_every=0, warmup_ratio=0.0)
    model = dl.build_model(cfg, backbone=_tiny_backbone(tokenizer))
    hist = dl.train(cfg, tu, ts, vu, vs, tokenizer, model, torch.device("cpu"), log=lambda *_: None)
    losses = [h["loss"] for h in hist["history"]]
    assert hist["steps"] <= 60
    assert np.mean(losses[-5:]) < 0.7 * np.mean(losses[:5])

    probs = dl.predict_probs(model, vu, tokenizer, cfg, torch.device("cpu"))
    assert probs["boundary"].shape == (len(vu), 2)
    assert np.allclose(probs["shot"].sum(1), 1.0)
    monkeypatch.setattr(dl, "PREDS", tmp_path)
    dl.write_preds("deep_learning", "val", vu, vs, probs, threshold=0.5)
    import pandas as pd
    pu = pd.read_parquet(tmp_path / "deep_learning_val_units.parquet")
    ps = pd.read_parquet(tmp_path / "deep_learning_val_scenes.parquet")
    assert pu[["film", "i"]].equals(vu[["film", "i"]]) and len(ps) == len(vs)
    assert set(ps["int_ext"]) <= set(dl.INT_EXT)
