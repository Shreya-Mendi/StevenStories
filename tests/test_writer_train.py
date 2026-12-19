"""Writer training data: loss falls on the scenes only, with the real Qwen3 chat template (cached)."""

import os

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def _qwen_tokenizer():
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(try_to_load_from_cache("Qwen/Qwen3-8B", "tokenizer_config.json"), str):
        pytest.skip("Qwen3 tokenizer not cached")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")


MSGS = [{"role": "system", "content": "You are a screenwriter."},
        {"role": "user", "content": "STORY: Anna waits.\n\nSCENE CARD\nHeading: INT. A - DAY"},
        {"role": "assistant", "content": "INT. A - DAY\n\nRain on the glass.\n"},
        {"role": "user", "content": "SCENE CARD\nHeading: INT. B - NIGHT"},
        {"role": "assistant", "content": "INT. B - NIGHT\n\nANNA\nStill here.\n"}]


def test_labels_cover_scenes_and_stop_tokens_only():
    from scripts.writer.chat_data import IGNORE, tokenize_pack
    tok = _qwen_tokenizer()
    out = tokenize_pack(tok, MSGS, max_len=4096)
    learned = tok.decode([i for i, l in zip(out["input_ids"], out["labels"]) if l != IGNORE])
    assert learned == ("INT. A - DAY\n\nRain on the glass.\n<|im_end|>"
                       "INT. B - NIGHT\n\nANNA\nStill here.\n<|im_end|>")
    prompt = tok.decode([i for i, l in zip(out["input_ids"], out["labels"]) if l == IGNORE])
    assert "Anna waits" in prompt and "SCENE CARD" in prompt and "Rain" not in prompt
    assert not out["truncated"]


def test_truncation_is_reported():
    from scripts.writer.chat_data import tokenize_pack
    out = tokenize_pack(_qwen_tokenizer(), MSGS, max_len=20)
    assert out["truncated"] and len(out["input_ids"]) == 20


def test_prompt_ends_where_the_scene_starts():
    from scripts.writer.chat_data import prompt_text
    p = prompt_text(_qwen_tokenizer(), MSGS[:4])
    assert p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_collator_pads_with_ignored_labels():
    from scripts.writer.chat_data import IGNORE, Collator
    b = Collator(pad_id=0)([{"input_ids": [5, 6, 7], "labels": [IGNORE, 6, 7]},
                            {"input_ids": [5], "labels": [5]}])
    assert b["input_ids"].tolist() == [[5, 6, 7], [5, 0, 0]]
    assert b["labels"].tolist() == [[IGNORE, 6, 7], [5, IGNORE, IGNORE]]
    assert b["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def tiny_causal_lm(vocab: int = 120):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256)
    return Qwen3ForCausalLM(cfg).eval()


def test_sequence_nll_matches_the_library_loss():
    import torch
    from scripts.writer.chat_data import IGNORE
    from scripts.writer.score import sequence_nll
    model = tiny_causal_lm()
    ids = torch.randint(0, 120, (1, 30))
    labels = ids.clone()
    labels[:, :12] = IGNORE
    batch = {"input_ids": ids, "labels": labels, "attention_mask": torch.ones_like(ids)}
    mean_loss = model(**batch).loss                       # library: mean over labeled, shifted tokens
    n = int((labels[:, 1:] != IGNORE).sum())
    assert torch.allclose(sequence_nll(model, batch)[0], mean_loss * n, rtol=1e-4)


def test_format_card_and_copying_metrics():
    from scripts.writer.score import NGramIndex, card_fidelity, format_validity
    card = {"heading": "INT. A - DAY", "speakers": ["ANNA", "BEN"], "length": "short"}
    good = "INT. A - DAY\n\nRain on the glass.\n\nANNA\nStill here.\n"
    assert format_validity(good, card)["valid"]
    assert not format_validity("Rain on the glass.\n", card)["valid"]          # no heading
    assert not format_validity("EXT. B - NIGHT\n\nRain.\n", card)["valid"]      # wrong heading
    fid = card_fidelity(good, card)
    assert fid["speakers_covered"] == 0.5 and fid["heading_match"] and fid["length_match"]
    idx = NGramIndex(["the rain falls on the old glass of the harbor office tonight"], n=8)
    assert idx.copy_rate("the rain falls on the old glass of the harbor office tonight") == 1.0
    assert idx.copy_rate("snow covers a quiet field where nobody has walked for years now") == 0.0


def test_retrieval_finds_the_matching_scene_and_inserts_before_the_card():
    import json
    import pandas as pd
    from scripts.writer.retrieval import CardIndex, with_examples
    def card(h, loc, opening):
        return json.dumps({"heading": h, "location": loc, "opening": opening, "speakers": ["A", "B"], "length": "short"})
    scenes = pd.DataFrame({"imdb_id": ["x", "y", "z", "w"],
                           "card": [card("INT. SUBMARINE - NIGHT", "SUBMARINE", "Sonar pings in the dark hull."),
                                    card("EXT. DESERT - DAY", "DESERT", "Heat shimmers over the dunes."),
                                    card("INT. KITCHEN - DAY", "KITCHEN", "Eggs sizzle in a pan."),
                                    card("INT. SUBMARINE - DAY", "SUBMARINE", "The crew eats in silence.")],
                           "target": ["SUB SCENE", "DESERT SCENE", "KITCHEN SCENE", "SUB SCENE TWO"]})
    idx = CardIndex(scenes, {})
    q = {"heading": "INT. SUBMARINE - NIGHT", "location": "SUBMARINE", "opening": "Sonar pings again.",
         "speakers": ["A", "B"], "length": "short"}
    assert scenes.at[idx.neighbors(q, [])[0], "target"] == "SUB SCENE"
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "STORY: x\n\nSCENE CARD\nHeading: H"}]
    out = with_examples(msgs, idx.examples_block(q, []))
    assert out[1]["content"].index("EXAMPLE 1") < out[1]["content"].index("SCENE CARD")
    assert msgs[1]["content"].startswith("STORY: x\n\nSCENE CARD")       # input not mutated


def test_manifest_round_trip_and_hash_check(tmp_path):
    import pytest
    from scripts.colab_run import LocalStore
    from scripts.writer.manifest import fetch, upload
    src, dst, hub = tmp_path / "mac", tmp_path / "colab", LocalStore(tmp_path / "hub")
    files = ["data/processed/writer/a.parquet", "data/raw/wikidata/genres.csv"]
    for rel, body in zip(files, [b"scenes", b"imdb,genre"]):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_bytes(body)
    upload(hub, root=src, files=files)
    assert fetch(hub, root=dst)["downloaded"] is True
    assert (dst / files[1]).read_bytes() == b"imdb,genre"
    assert fetch(hub, root=dst)["downloaded"] is False          # resumed session: no second download
    (tmp_path / "hub" / "writer" / "a.parquet").write_bytes(b"stale")
    (dst / files[0]).unlink()
    with pytest.raises(ValueError, match="sha256"):
        fetch(hub, root=dst)


# --- train_lora ------------------------------------------------------------------------------

def _synthetic(n: int, seed: int, length: int = 24) -> list[dict]:
    """Counting sequences (next token = this token + 1): learnable by a tiny model in a few steps.
    The first half is prompt (ignored), the second half is the 'scene'."""
    import numpy as np
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        start = int(rng.integers(10, 60))
        ids = np.arange(start, start + length, dtype=np.int32)
        labels = ids.copy()
        labels[: length // 2] = -100
        out.append({"input_ids": ids, "labels": labels, "truncated": False,
                    "n_target_tokens": int((labels != -100).sum()), "words": length // 4, "pack": f"s{start}"})
    return out


def _tiny_lora(cfg):
    from scripts.writer.train_lora import add_lora
    return add_lora(tiny_causal_lm(), cfg)


def _cfg(**kw):
    from scripts.writer.train_lora import TrainConfig
    base = dict(lr=5e-3, rank=8, alpha=16, dropout=0.05, batch_packs=4, micro_batch=2, max_len=64,
                eval_every=0, checkpoint_every=0, grad_checkpointing=True, dtype="float32", seed=0)
    return TrainConfig(**{**base, **kw})


def test_lora_targets_skip_the_vision_tower_and_head():
    import torch
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
    from scripts.writer.train_lora import lora_targets
    torch.manual_seed(0)
    cfg = AutoConfig.for_model("qwen3_5")
    for k, v in dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, vocab_size=300, linear_num_key_heads=2,
                     linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16).items():
        setattr(cfg.text_config, k, v)
    cfg.text_config.layer_types = ["linear_attention"] * 3 + ["full_attention"]
    for k, v in dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64).items():
        setattr(cfg.vision_config, k, v)
    targets = lora_targets(Qwen3_5ForConditionalGeneration(cfg))
    assert targets and all("language_model" in t for t in targets)
    assert not any("visual" in t or t.endswith("lm_head") for t in targets)
    assert any(t.endswith("in_proj_qkv") for t in targets) and any(t.endswith("q_proj") for t in targets)


def test_fresh_adapter_is_the_base_model_and_training_learns(tmp_path):
    from scripts.writer.train_lora import evaluate_nll, gate
    model = _tiny_lora(_cfg())
    val = _synthetic(6, seed=1)
    with model.disable_adapter():
        base = evaluate_nll(model, val)
    assert evaluate_nll(model, val) == base                      # B = 0: step 0 is the naive tier
    result = gate(model, _synthetic(40, seed=0), val, _cfg(), tmp_path / "gate")
    assert result["passed"] and result["val_after"]["nll_per_word"] < base["nll_per_word"]
    assert result["params"]["trainable"] < result["params"]["total"] and result["tokens_per_second"] > 0


def test_resume_after_a_crash_gives_the_same_adapter(tmp_path):
    import pytest
    import torch
    from scripts.writer.train_lora import adapter_state, run_training
    cfg = _cfg(max_steps=6, checkpoint_every=3)
    train = _synthetic(24, seed=0)
    straight = run_training(_tiny_lora(cfg), train, None, cfg, tmp_path / "straight")

    class Disconnect(Exception):
        pass

    def crash(path):
        raise Disconnect

    with pytest.raises(Disconnect):
        run_training(_tiny_lora(cfg), train, None, cfg, tmp_path / "resumed", on_checkpoint=crash)
    logs = []
    model = _tiny_lora(cfg)                                      # a fresh machine: same init, then resume
    resumed = run_training(model, train, None, cfg, tmp_path / "resumed", log=logs.append)
    assert any("resumed at step 3" in line for line in logs)
    assert [h["train_loss"] for h in resumed["history"]] == [h["train_loss"] for h in straight["history"]]
    from peft import PeftModel
    reloaded = PeftModel.from_pretrained(tiny_causal_lm(), tmp_path / "straight" / "adapter")
    a, b = adapter_state(model), adapter_state(reloaded)
    assert a.keys() == b.keys() and all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
    assert resumed["adapter_sha256"] and not (tmp_path / "resumed" / "checkpoint").exists()


def test_early_stopping_keeps_the_best_adapter(tmp_path):
    from scripts.writer.train_lora import run_training
    scores = iter([3.0, 2.5, 2.6, 2.7, 2.8, 2.9])
    fake_eval = lambda model, val, pad_id=0: {"nll_per_word": next(scores)}
    cfg = _cfg(max_steps=12, eval_every=2, patience=3)
    r = run_training(_tiny_lora(cfg), _synthetic(48, seed=0), [{}], cfg, tmp_path, evaluate=fake_eval)
    assert r["stopped_early"] and r["best_step"] == 4 and r["step"] == 10 and r["best"]["nll_per_word"] == 2.5


def test_schedule_budget_and_batch_order():
    import numpy as np
    from scripts.writer.train_lora import batch_order, lr_at, packs_for_hours
    cfg = _cfg(lr=1e-4, warmup_frac=0.1)
    lrs = [lr_at(s, 100, cfg) for s in range(100)]
    assert lrs[0] < lrs[9] == 1e-4 and abs(lrs[-1] - 1e-5) < 2e-7 and lrs[50] < lrs[10]
    assert packs_for_hours(2000, 3, 2100, 16) == 8736           # 2000*10800*0.85/2100 = 8742 -> 546 steps
    o = batch_order(10, 4, 5, seed=0)
    assert o.shape == (5, 4) and sorted(o.ravel()[:10]) == list(range(10))
    assert np.array_equal(o, batch_order(10, 4, 5, seed=0))


def test_encode_packs_counts_scene_words():
    from pathlib import Path
    data = Path("data/processed/writer")
    if not (data / "val_packs.parquet").exists():
        pytest.skip("writer data not built")
    from scripts.writer.chat_data import PackSource
    from scripts.writer.score import words_in_targets
    from scripts.writer.train_lora import encode_packs
    tok = _qwen_tokenizer()
    src = PackSource(data, "val", {})
    packs = src.packs.head(2)
    enc = encode_packs(tok, src, packs, max_len=4608)
    assert [e["words"] for e in enc] == [words_in_targets(src.messages(p)) for _, p in packs.iterrows()]
    assert enc[0]["input_ids"].dtype.name == "int32" and enc[0]["pack"].startswith(packs.iloc[0]["imdb_id"])


# --- generate --------------------------------------------------------------------------------

def test_eval_cards_are_seeded_capped_per_film_and_have_a_previous_scene():
    from pathlib import Path
    data = Path("data/processed/writer")
    if not (data / "val_scenes.parquet").exists():
        pytest.skip("writer data not built")
    from scripts.writer.chat_data import PackSource
    from scripts.writer.generate import card_messages, eval_cards
    src = PackSource(data, "val", {})
    cards = eval_cards(src, 60, seed=0)
    assert len(cards) == 60 and (cards["scene_idx"] > 0).all()
    assert cards.groupby("imdb_id").size().max() <= 5
    assert all(src.films[i]["acclaimed"] for i in cards["imdb_id"])
    assert cards[["imdb_id", "scene_idx"]].equals(eval_cards(src, 60, seed=0)[["imdb_id", "scene_idx"]])
    msgs = card_messages(src, cards.iloc[0])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert "THE SCENE BEFORE ENDS" in msgs[1]["content"]


def test_generate_keeps_input_order_across_sorted_padded_batches():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from scripts.writer.generate import batch_check, generate
    tok = _qwen_tokenizer()
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok) + 8, hidden_size=32, intermediate_size=64,
                                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                         head_dim=8, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))).eval()
    prompts = ["INT. KITCHEN - DAY. A long prompt about eggs, coffee and a quiet morning before the storm.",
               "EXT. PIER", "INT. CAR - NIGHT. Rain."]
    greedy = {"do_sample": False}
    one_by_one = [generate(model, tok, [p], 6, batch_size=1, sampling=greedy)[0] for p in prompts]
    batched = generate(model, tok, prompts, 6, batch_size=2, sampling=greedy)
    assert [r["text"] for r in batched] == [r["text"] for r in one_by_one]
    assert all(r["new_tokens"] <= 6 for r in batched)
    assert batch_check(model, tok, prompts, new_tokens=6)


def test_clean_strips_fences_and_think_but_not_chatter():
    from scripts.writer.score import clean, format_validity
    card = {"heading": "INT. A - DAY", "speakers": [], "length": "short"}
    scene = "INT. A - DAY\n\nRain on the glass.\n"
    assert clean("```fountain\n" + scene + "```") == scene
    assert clean("<think>\n\n</think>\n\n" + scene) == scene
    assert format_validity("```\n" + scene + "\n```", card)["valid"]
    assert not format_validity("Here is the scene:\n\n" + scene, card)["valid"]


# --- bake-off --------------------------------------------------------------------------------

def test_bakeoff_scores_a_candidate_end_to_end_on_real_val_data(tmp_path):
    import json
    from pathlib import Path
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    data = Path("data/processed/writer")
    if not (data / "val_packs.parquet").exists():
        pytest.skip("writer data not built")
    from scripts.writer import bakeoff
    from scripts.writer.chat_data import PackSource
    tok = _qwen_tokenizer()

    def tiny_loader(model_id, cfg):
        torch.manual_seed(0)
        m = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok) + 8, hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                         head_dim=8, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>")))
        return m.eval(), {"class": "tiny"}

    r = bakeoff.score_candidate("qwen3.5-9b", PackSource(data, "val", {}), tmp_path, log=lambda s: None,
                                loader=tiny_loader, tokenizer_loader=lambda mid: tok, n_packs=1, n_cards=3,
                                batch_size=2, max_new_tokens=8)
    assert r["nll"]["n_packs"] == 1 and r["nll"]["nll_per_word"] > 0 and r["n_cards"] == 3
    assert r["format_valid"] == 0.0 and r["batch_matches_single"] is True     # random weights write junk
    rows = [json.loads(l) for l in open(tmp_path / "bakeoff_qwen3.5-9b_val.jsonl")]
    assert len(rows) == 3 and all(row["real"].strip() for row in rows)


def test_bakeoff_pick_respects_the_format_bar():
    from scripts.writer.bakeoff import pick
    res = {"a": {"model_id": "A", "quant4": False, "nll": {"nll_per_word": 2.0}, "format_valid": 0.5},
           "b": {"model_id": "B", "quant4": False, "nll": {"nll_per_word": 2.4}, "format_valid": 0.9},
           "c": {"model_id": "C", "quant4": True, "nll": {"nll_per_word": 2.2}, "format_valid": 0.85}}
    assert pick(res)["winner"] == "c" and pick(res)["met_format_bar"]
    low = {k: {**v, "format_valid": 0.1} for k, v in res.items()}
    assert pick(low)["winner"] == "a" and not pick(low)["met_format_bar"]


# --- judge -----------------------------------------------------------------------------------

class _LetterJudge(__import__("torch").nn.Module):
    """A fake judge: prefers A always, or prefers whichever scene contains the word 'professional'."""

    def __init__(self, tok, mode):
        import torch
        super().__init__()
        self.tok, self.mode, self.emb = tok, mode, torch.nn.Embedding(4, 2)
        self.a, self.b = (tok.encode(x, add_special_tokens=False)[0] for x in ("A", "B"))

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, attention_mask=None, **kw):
        import torch
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], max(self.a, self.b) + 1)
        for r, ids in enumerate(input_ids):
            text = self.tok.decode(ids[attention_mask[r].bool()])
            scene_a = text.split("=== SCENE A ===")[1].split("=== SCENE B ===")[0]
            prefer_a = self.mode == "always_a" or "professional" in scene_a
            logits[r, -1, self.a if prefer_a else self.b] = 1.0
        return type("Out", (), {"logits": logits})()


def test_judge_reads_letters_from_logits_and_swaps_order():
    from scripts.writer.judge import instrument_ok, judge_for, judge_pairs, letter_ids, summarize
    tok = _qwen_tokenizer()
    assert all(isinstance(i, int) for i in letter_ids(tok))
    cards = [{"heading": f"INT. ROOM {i} - DAY", "int_ext": "INT", "time_of_day": "DAY", "location": f"ROOM {i}",
              "speakers": [], "also_present": [], "opening": "A door.", "words": 20, "length": "short",
              "dialogue_share": 0.0} for i in range(5)]
    reals = [f"INT. ROOM {i} - DAY\n\nA professional line." for i in range(5)]
    gens = [f"INT. ROOM {i} - DAY\n\nA generated line." for i in range(5)]
    blind = summarize(judge_pairs(_LetterJudge(tok, "always_a"), tok, cards, reals, gens, batch_size=3))
    assert blind["judge_accuracy"] == 0.5 and blind["says_a_share"] == 1.0 and not instrument_ok(blind)
    sharp = summarize(judge_pairs(_LetterJudge(tok, "spots_real"), tok, cards, reals, gens, batch_size=3))
    assert sharp["judge_accuracy"] == 1.0 and sharp["fool_rate"] == 0.0 and instrument_ok(sharp)
    assert sharp["n_cards"] == 5 and sharp["n_trials"] == 10
    assert judge_for("Qwen/Qwen3.5-9B") == "google/gemma-4-31B-it" and judge_for("google/gemma-4-12B-it") == "Qwen/Qwen3.6-27B"


def test_resume_refuses_a_checkpoint_from_a_different_run(tmp_path):
    from scripts.writer.train_lora import run_training
    cfg = _cfg(max_steps=6, checkpoint_every=3)
    train = _synthetic(24, seed=0)

    class Disconnect(Exception):
        pass

    def crash(path):
        raise Disconnect

    with pytest.raises(Disconnect):
        run_training(_tiny_lora(cfg), train, None, cfg, tmp_path, on_checkpoint=crash)
    with pytest.raises(ValueError, match="different run"):
        run_training(_tiny_lora(cfg), train, None, _cfg(max_steps=6, checkpoint_every=3, lr=1e-2), tmp_path)
