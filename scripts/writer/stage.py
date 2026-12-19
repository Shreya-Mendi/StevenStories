"""
Writer stage steps, called one by one by run_writer (scripts/colab_run.py), each a resumable step.

  bakeoff (x3) -> pick -> gate -> sweep (x3) -> train ft_acclaimed -> train ft_all (focused experiment)
  -> per tier: test scenes + NLL -> judge instrument check -> per tier: judge -> evaluate

One writer model per session. The winner is loaded once, a LoRA adapter is attached once, and every
training and test step reuses it: a step resets the adapter to the fresh one (B = 0, so the model
equals the base) or loads a trained one. So the gate, the sweep and both arms start from the exact same
adapter, and the naive tier is the base model itself, computed by the same code as the fine-tuned
tiers. The judge is held the same way while the judge steps run. Holding one model at a time keeps
the 40 GB A100 from filling up across steps.

Every step writes under data/outputs (result JSONs, through save_results) and data/processed/writer/runs
(generated scenes, judge trials, adapters), and run_writer pushes those to the store, so a later session
restores them. Rationale for each number: docs/writer_training_plan.md.
"""

import gc
import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from scripts.writer import bakeoff, judge
from scripts.writer.chat_data import PackSource, tokenize_pack
from scripts.writer.generate import card_messages, eval_cards, generate, prompts_for, summarize_lengths
from scripts.writer.retrieval import CardIndex, with_examples
from scripts.writer.score import NGramIndex, card_fidelity, format_validity, words_in_targets
from scripts.writer.train_lora import (TrainConfig, add_lora, adapter_state, encode_packs, evaluate_nll, gate,
                                       load_model, mean_pack_tokens, packs_for_hours, run_training,
                                       set_adapter_state, sweep)
from src.almighty.runlog import ROOT, save_results

RUNS = ROOT / "data/processed/writer/runs"
TIERS = ["naive", "retrieval", "ft_acclaimed", "ft_all"]
ARMS = {"ft_acclaimed": True, "ft_all": False}       # arm -> trained on acclaimed films only
CODE = ["scripts/writer/stage.py", "scripts/writer/train_lora.py", "scripts/writer/chat_data.py",
        "scripts/writer/generate.py", "scripts/writer/score.py", "scripts/writer/judge.py",
        "scripts/writer/retrieval.py", "scripts/writer/bakeoff.py", "scripts/writer/pack.py"]


@dataclass
class Plan:
    """Sizes of every step. The defaults are the A100 plan; the CPU smoke run shrinks them."""
    data_dir: Path = ROOT / "data/processed/writer"
    candidates: list = field(default_factory=lambda: list(bakeoff.CANDIDATES))
    bakeoff_packs: int = bakeoff.N_PACKS
    bakeoff_cards: int = bakeoff.N_CARDS
    gate_packs: int = 200
    gate_val_packs: int = 100
    val_packs: int = 300
    sweep_lrs: list = field(default_factory=lambda: [5e-5, 1e-4, 2e-4])
    sweep_packs: int = 2400
    budget_hours: float = 3.0
    max_train_packs: int | None = None    # cap on the gate's budget (smoke)
    test_cards: int = 300
    gen_batch: int = 8
    judge_batch: int = 4
    max_new_tokens: int | None = None     # None = generate.MAX_NEW_TOKENS
    strict_gate: bool = True
    judge_untrusted: bool = False         # run the judge tiers even if the instrument check fails (smoke)
    train: TrainConfig = field(default_factory=TrainConfig)
    loader: object = None                 # model loader override (smoke)
    tokenizer_loader: object = None


# --- shared ---------------------------------------------------------------------------------

_SOURCES: dict = {}
_HELD: dict = {"key": None}


def source(plan: Plan, split: str) -> PackSource:
    key = (str(plan.data_dir), split)
    if key not in _SOURCES:
        from scripts.writer.genres import film_genres
        _SOURCES[key] = PackSource(plan.data_dir, split, film_genres())
    return _SOURCES[key]


def tokenizer(plan: Plan, model_id: str):
    if plan.tokenizer_loader:
        return plan.tokenizer_loader(model_id)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id)


def _load(plan: Plan, model_id: str, quant4: bool):
    cfg = replace(plan.train, quant4=quant4)
    return (plan.loader or load_model)(model_id, cfg)


def release() -> None:
    """Drop the held model and empty the CUDA cache."""
    _HELD.clear()
    _HELD["key"] = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def writer(plan: Plan, choice: dict):
    """(model with the LoRA adapter, fresh adapter state, tokenizer) for the bake-off winner."""
    key = ("writer", choice["model_id"], choice["quant4"])
    if _HELD["key"] != key:
        release()
        model, info = _load(plan, choice["model_id"], choice["quant4"])
        model = add_lora(model, replace(plan.train, quant4=choice["quant4"]))
        _HELD.update(key=key, model=model, init=adapter_state(model), info=info,
                     tok=tokenizer(plan, choice["model_id"]))
    return _HELD["model"], _HELD["init"], _HELD["tok"]


def judge_model(plan: Plan, judge_id: str):
    key = ("judge", judge_id)
    if _HELD["key"] != key:
        release()
        model, _ = _load(plan, judge_id, quant4=True)
        _HELD.update(key=key, model=model, tok=tokenizer(plan, judge_id))
    return _HELD["model"], _HELD["tok"]


def pad_id(tok) -> int:
    return tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


def packs(src: PackSource, n: int, seed: int, acclaimed_only: bool = True):
    pool = src.packs[src.packs["acclaimed"]] if acclaimed_only else src.packs
    return pool.sample(min(n, len(pool)), random_state=seed).reset_index(drop=True)


def _save(name: str, metrics: dict, n: dict, split: str, model: str, **extra) -> None:
    save_results(f"writer_{name}", stage="writer", model=model, split=split, n=n, metrics=metrics,
                 code_files=CODE, seed=0, extra=extra or None)


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


# --- 1. bake-off ----------------------------------------------------------------------------

def bakeoff_step(plan: Plan, key: str, log=print) -> dict:
    release()
    try:
        r = bakeoff.score_candidate(key, source(plan, "val"), RUNS / "bakeoff", log, loader=plan.loader,
                                    tokenizer_loader=plan.tokenizer_loader, n_packs=plan.bakeoff_packs,
                                    n_cards=plan.bakeoff_cards, batch_size=plan.gen_batch,
                                    max_new_tokens=plan.max_new_tokens)
    finally:
        release()
    _save(f"bakeoff_{key}", r, {"val_packs": r["nll"]["n_packs"], "val_cards": r["n_cards"]}, "val", key)
    return {"model_id": r["model_id"], "quant4": r["quant4"], "nll": {"nll_per_word": r["nll"]["nll_per_word"]},
            "format_valid": r["format_valid"], "batch_matches_single": r["batch_matches_single"]}


def pick_step(results: dict) -> dict:
    choice = bakeoff.pick(results)
    _save("bakeoff_selection", choice, {"candidates": len(results)}, "val", choice["winner"])
    return choice


# --- 2. training ----------------------------------------------------------------------------

def _val_set(plan: Plan, tok, n: int):
    return encode_packs(tok, source(plan, "val"), packs(source(plan, "val"), n, seed=0), plan.train.max_len)


def gate_step(plan: Plan, choice: dict, log=print) -> dict:
    model, init, tok = writer(plan, choice)
    set_adapter_state(model, init)
    train_src = source(plan, "train")
    train_set = encode_packs(tok, train_src, packs(train_src, plan.gate_packs, seed=1), plan.train.max_len)
    val_set = _val_set(plan, tok, plan.gate_val_packs)
    r = gate(model, train_set, val_set, plan.train, RUNS / "gate", pad_id(tok), log)
    acclaimed = int(train_src.packs["acclaimed"].sum())
    budget = packs_for_hours(r["tokens_per_second"], plan.budget_hours, mean_pack_tokens(train_set),
                             plan.train.batch_packs)
    r["budget_packs"] = min(budget, acclaimed, plan.max_train_packs or budget)
    r["budget_hours"] = plan.budget_hours
    r["acclaimed_train_packs"] = acclaimed
    _save("gate", r, {"train_packs": len(train_set), "val_packs": len(val_set)}, "val", choice["winner"],
          load=_HELD.get("info"))
    msg = (f"loss {r['train_loss_first_quarter']} -> {r['train_loss_last_quarter']}, val NLL/word "
           f"{r['val_before']['nll_per_word']} -> {r['val_after']['nll_per_word']}")
    if not r["passed"]:
        if plan.strict_gate:
            raise RuntimeError(f"WRITER GATE FAILED: {msg}")
        log(f"gate did not pass ({msg}); not strict, continuing")
    log(f"gate: {msg}; {r['tokens_per_second']:,.0f} tok/s -> {r['budget_packs']} packs per full run "
        f"in {plan.budget_hours} h; peak GPU {r['peak_gpu_gb']} GB")
    return {k: r[k] for k in ("passed", "tokens_per_second", "budget_packs", "peak_gpu_gb")}


def sweep_step(plan: Plan, choice: dict, lr: float, budget_packs: int, log=print) -> dict:
    """The same fresh adapter and the same packs for every learning rate; scored on val NLL per word."""
    model, init, tok = writer(plan, choice)
    n = min(plan.sweep_packs, budget_packs)
    steps = max(1, n // plan.train.batch_packs)
    train_set = encode_packs(tok, source(plan, "train"), packs(source(plan, "train"), n, seed=2), plan.train.max_len)
    val_set = _val_set(plan, tok, plan.val_packs)
    r = sweep(model, init, train_set, val_set, plan.train, [lr], steps, RUNS / "sweep", pad_id(tok), log)
    rec = r["by_lr"][f"{lr:g}"]
    _save(f"sweep_lr{lr:g}", rec, {"train_packs": len(train_set), "val_packs": len(val_set), "steps": steps},
          "val", choice["winner"])
    return {"lr": lr, "val_nll_per_word": rec["val"]["nll_per_word"], "steps": steps}


def train_arm_step(plan: Plan, choice: dict, arm: str, lr: float, n_packs: int, store=None, log=print) -> dict:
    """One fine-tuned arm, n_packs packs (the same n for both arms). Checkpoints go to the store every
    checkpoint_every steps, so a disconnect costs at most that many steps."""
    model, init, tok = writer(plan, choice)
    set_adapter_state(model, init)
    out = RUNS / arm
    prefix = f"writer/checkpoints/{arm}"
    if store is not None and not (out / "checkpoint" / "state.json").exists():
        if store.pull(prefix, out / "checkpoint"):
            log(f"{arm}: resuming from the checkpoint in the store")
    src = source(plan, "train")
    train_set = encode_packs(tok, src, packs(src, n_packs, seed=0, acclaimed_only=ARMS[arm]), plan.train.max_len)
    val_set = _val_set(plan, tok, plan.val_packs)

    def push(ckpt: Path):
        if store is not None:
            store.commit({f"{prefix}/{f.name}": f for f in ckpt.iterdir() if f.is_file()}, {}, f"writer: {arm} checkpoint")
            log(f"{arm}: checkpoint pushed")

    r = run_training(model, train_set, val_set, replace(plan.train, lr=lr), out, pad_id(tok), log, on_checkpoint=push)
    if store is not None:
        try:                                   # a finished arm's checkpoint would only confuse a later redo
            store.delete(prefix)
        except Exception as e:                 # never fail a finished run over cleanup
            log(f"{arm}: could not delete its checkpoint from the store ({e}); harmless")
    _save(f"train_{arm}", {k: v for k, v in r.items() if k != "history"},
          {"train_packs": len(train_set), "val_packs": len(val_set)}, "val", choice["winner"], history=r["history"])
    return {"best_val_nll_per_word": r["best"]["nll_per_word"] if r["best"] else None, "best_step": r["best_step"],
            "steps": r["step"], "adapter_sha256": r["adapter_sha256"], "tokens_per_second": r["tokens_per_second"]}


# --- 3. test --------------------------------------------------------------------------------

def _tier(plan: Plan, choice: dict, tier: str):
    """The writer set up as one tier: fresh adapter (= base) for naive and retrieval, else the trained one."""
    model, init, tok = writer(plan, choice)
    if tier in ARMS:
        from safetensors.torch import load_file
        set_adapter_state(model, load_file(RUNS / tier / "adapter" / "adapter_model.safetensors"))
    else:
        set_adapter_state(model, init)
    return model, tok


_INDEX: dict = {}


def _retrieval(plan: Plan):
    """Puts the 3 most similar acclaimed TRAIN scenes in front of the card (test cards never see test scenes)."""
    if "index" not in _INDEX:
        train = source(plan, "train")
        s = train.scenes.reset_index()
        acclaimed = {i for i, f in train.films.items() if f.get("acclaimed")}
        _INDEX["index"] = CardIndex(s[s["keep"] & s["imdb_id"].isin(acclaimed)], train.genres)
    index, genres = _INDEX["index"], source(plan, "test").genres

    def extra(msgs, row):
        card = json.loads(row["card"])
        return with_examples(msgs, index.examples_block(card, genres.get(row["imdb_id"], {}).get("coarse", [])))
    return extra


def test_tier_step(plan: Plan, choice: dict, tier: str, log=print) -> dict:
    """Writes the tier's scene for each of the same test cards, and scores the REAL test scenes' NLL per
    word in that tier's context (retrieval: with its examples)."""
    model, tok = _tier(plan, choice, tier)
    test = source(plan, "test")
    cards = eval_cards(test, plan.test_cards, seed=0)
    extra = _retrieval(plan) if tier == "retrieval" else None

    examples = []
    for _, row in cards.iterrows():
        msgs = card_messages(test, row)
        if extra is not None:
            msgs = extra(msgs[:-1], row) + [msgs[-1]]
        examples.append({**tokenize_pack(tok, msgs, plan.train.max_len * 2), "words": words_in_targets(msgs)})
    nll = evaluate_nll(model, examples, pad_id(tok))

    prompts, reals, card_dicts = prompts_for(tok, test, cards, extra)
    t0 = time.time()
    gens = generate(model, tok, prompts, batch_size=plan.gen_batch, seed=0,
                    **({"max_new_tokens": plan.max_new_tokens} if plan.max_new_tokens else {}))
    gen_s = time.time() - t0
    out = RUNS / "test" / f"{tier}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for (_, row), g, c, real in zip(cards.iterrows(), gens, card_dicts, reals):
            f.write(json.dumps({"imdb_id": row["imdb_id"], "scene_idx": int(row["scene_idx"]), "card": c,
                                "generated": g["text"], "new_tokens": g["new_tokens"], "hit_limit": g["hit_limit"],
                                "real": real}) + "\n")
    log(f"{tier}: test NLL/word {nll['nll_per_word']} on {nll['n_packs']} scenes; {len(gens)} scenes written "
        f"in {gen_s / 60:.1f} min")
    return {"nll": nll, "n": len(gens), **summarize_lengths(gens), "generate_seconds": round(gen_s, 1)}


def _judge(plan: Plan, choice: dict, rows: list[dict]):
    model, tok = judge_model(plan, judge.judge_for(choice["model_id"]))
    trials = judge.judge_pairs(model, tok, [r["card"] for r in rows], [r["real"] for r in rows],
                               [r["generated"] for r in rows], batch_size=plan.judge_batch)
    return trials, judge.summarize(trials)


def instrument_step(plan: Plan, choice: dict, log=print) -> dict:
    """The judge has to tell the winner's zero-shot val scenes (from the bake-off) from the real ones,
    in both orders, before any of its test numbers count."""
    rows = _jsonl(RUNS / "bakeoff" / f"bakeoff_{choice['winner']}_val.jsonl")
    trials, summary = _judge(plan, choice, rows)
    summary["passed"] = judge.instrument_ok(summary)
    summary["judge_model"] = judge.judge_for(choice["model_id"])
    _save("judge_instrument", summary, {"val_cards": len(rows)}, "val", summary["judge_model"], trials=trials)
    log(f"judge instrument check on val: accuracy {summary['accuracy_real_first']} (real first) / "
        f"{summary['accuracy_real_second']} (real second), bar {judge.INSTRUMENT_MIN} -> "
        f"{'PASS' if summary['passed'] else 'FAIL'}")
    return summary


def judge_tier_step(plan: Plan, choice: dict, tier: str, log=print) -> dict:
    rows = _jsonl(RUNS / "test" / f"{tier}.jsonl")
    trials, summary = _judge(plan, choice, rows)
    with open(RUNS / "test" / f"judge_{tier}.jsonl", "w", encoding="utf-8") as f:
        for t in trials:
            f.write(json.dumps(t) + "\n")
    log(f"{tier}: judge accuracy {summary['judge_accuracy']} -> fool rate {summary['fool_rate']}")
    return summary


def evaluate_step(plan: Plan, choice: dict, tested: dict, judged: dict, instrument: dict, log=print) -> dict:
    """The test table: the same cards for every tier. Copying is measured against every training scene
    (the all-films arm saw all of them); the real test scenes' own rate is the floor."""
    train = source(plan, "train").scenes
    copy_index = NGramIndex(train[train["keep"]]["target"])
    trusted = bool(instrument.get("passed"))
    table, real_copy = {}, None
    for tier in TIERS:
        path = RUNS / "test" / f"{tier}.jsonl"
        if not path.exists():
            continue
        rows = _jsonl(path)
        if real_copy is None:
            real_copy = [copy_index.copy_rate(r["real"]) for r in rows]
        fmt = [format_validity(r["generated"], r["card"]) for r in rows]
        fid = [card_fidelity(r["generated"], r["card"]) for r in rows]
        copy = [copy_index.copy_rate(r["generated"]) for r in rows]
        table[tier] = {
            "format_valid": round(float(np.mean([v["valid"] for v in fmt])), 4),
            "heading_match": round(float(np.mean([v["heading_match"] for v in fmt])), 4),
            "speakers_covered": round(float(np.mean([x["speakers_covered"] for x in fid])), 4),
            "length_match": round(float(np.mean([x["length_match"] for x in fid])), 4),
            "copy_rate_mean": round(float(np.mean(copy)), 4),
            "scenes_over_10pct_copied": int(sum(c > 0.10 for c in copy)),
            "nll_per_word": ((tested.get(tier) or {}).get("nll") or {}).get("nll_per_word"),
            "judge_accuracy": (judged.get(tier) or {}).get("judge_accuracy"),
            "fool_rate": (judged.get(tier) or {}).get("fool_rate") if trusted else None,
            "hit_limit": int(sum(r["hit_limit"] for r in rows)), "n": len(rows)}
    metrics = {"by_tier": table, "real_scene_copy_rate_mean": round(float(np.mean(real_copy or [0.0])), 4),
               "judge_trusted": trusted, "judge_model": instrument.get("judge_model"), "writer": choice["model_id"]}
    _save("test_summary", metrics, {"test_cards": plan.test_cards}, "test", choice["winner"])
    for tier, m in table.items():
        log(f"result {tier:13s} format {m['format_valid']}  NLL/word {m['nll_per_word']}  fool {m['fool_rate']}  "
            f"copy {m['copy_rate_mean']}")
    return metrics
