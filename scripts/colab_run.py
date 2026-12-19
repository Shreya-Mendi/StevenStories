"""
Colab drivers: one notebook cell per stage, resumable, saving every step's outputs to a store.

Why, from the audit of the first A100 run (2026-10-16):
  - queued cells were lost when the browser tab disconnected, and a later Run all skipped the cells
    still marked "pending" (ResNet gate and sweep, VLM grading, shotcheck evaluate)
  - files.download was blocked, so finished results never left the runtime
  - long outputs render inside frames, so progress could not be read from outside the tab
So: each stage is ONE function call (once the cell starts, the runtime finishes it even if the tab
disconnects, and no step needs another cell's variables). Every step pushes its outputs, its .done
marker and the run log to the store in one commit the moment it finishes; running the stage again
skips finished steps and restores their outputs, so a disconnect costs at most the step that was
running. Each stage ends with a local zip and a download. The frames are deleted only after every
step that reads them is done.

Stores (Shreya, 2026-10-16: no Drive space, so zip + download and push to Hugging Face):
  HubStore    a PRIVATE Hugging Face model repo; checks write access before any training starts
  LocalStore  a folder; used by the CPU smoke run

smoke=True runs the same drivers on a CPU with a few frames and films, a tiny randomly initialized
ModernBERT, a fake VLM and a ResNet without ImageNet weights, against a LocalStore. It proves the
code path end to end before the A100 is spent:  python -m scripts.colab_run --smoke
(also tests/test_colab_drivers.py).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from src.almighty.runlog import OUTPUTS, ROOT

VLM_ORDER = ["vlm_shotvl", "vlm_qwen3vl"]
# Bumped when the steps feeding the shotcheck table change, so evaluate reruns on its own (round 2,
# 2026-12-10: VLM answers at 256 tokens, the ResNet focused experiment).
EVAL_ROUND = 2
SHOTCHECK_TESTS = ["tests/test_shotcheck.py", "tests/test_colab_run.py"]
BREAKDOWN_TESTS = ["tests/test_screenplay.py", "tests/test_breakdown_metrics.py",
                   "tests/test_breakdown_models.py", "tests/test_breakdown_dl.py"]
WRITER_TESTS = ["tests/test_writer_data.py", "tests/test_writer_train.py"]


# --- stores ---------------------------------------------------------------------------------
# Layout in either store, under one stage name:
#   <stage>/run_log.txt   <stage>/<step>.done   <stage>/last_error.txt   <stage>/artifacts/<path in repo>

class LocalStore:
    """A folder standing in for the hub (smoke runs, tests)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def read_text(self, path: str) -> str | None:
        p = self.root / path
        return p.read_text() if p.exists() else None

    def commit(self, files: dict[str, Path], texts: dict[str, str], message: str) -> None:
        for dest, src in files.items():
            (self.root / dest).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, self.root / dest)
        for dest, text in texts.items():
            (self.root / dest).parent.mkdir(parents=True, exist_ok=True)
            (self.root / dest).write_text(text)

    def delete(self, prefix: str) -> None:
        shutil.rmtree(self.root / prefix, ignore_errors=True)

    def pull(self, prefix: str, dest: Path) -> int:
        """Copy every file under prefix/ into dest (relative paths kept). Returns the count."""
        n = 0
        for f in (self.root / prefix).rglob("*") if (self.root / prefix).exists() else []:
            if f.is_file():
                out = dest / f.relative_to(self.root / prefix)
                if not out.exists() or out.stat().st_size != f.stat().st_size:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, out)
                    n += 1
        return n

    def describe(self) -> str:
        return str(self.root)


class HubStore:
    """A PRIVATE Hugging Face model repo. One commit per step keeps under the hub's commit rate limits.

    The constructor fails fast: it checks the token's owner matches the repo owner, creates the
    private repo if needed, and writes a small file, so a read-only token stops the run before any
    training, not after an hour of it.
    """

    def __init__(self, repo_id: str, token: str | None = None, prefix: str = "runs/a100", api=None):
        from huggingface_hub import HfApi
        self.repo_id, self.prefix, self.token = repo_id, prefix.strip("/"), token
        self.api = api or HfApi(token=token)
        owner = repo_id.split("/")[0]
        user = self.api.whoami()["name"]
        if user != owner:
            raise PermissionError(f"the token belongs to {user!r}, but the repo is under {owner!r}")
        self.api.create_repo(repo_id, private=True, exist_ok=True, repo_type="model")
        self.commit({}, {".write_check": time.strftime("%Y-%m-%d %H:%M:%S")}, "write check")

    def _p(self, path: str) -> str:
        return f"{self.prefix}/{path}"

    def read_text(self, path: str) -> str | None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError
        try:
            local = hf_hub_download(self.repo_id, self._p(path), token=self.token, repo_type="model")
        except EntryNotFoundError:
            return None
        return Path(local).read_text()

    def commit(self, files: dict[str, Path], texts: dict[str, str], message: str) -> None:
        from huggingface_hub import CommitOperationAdd
        ops = [CommitOperationAdd(path_in_repo=self._p(dest), path_or_fileobj=str(src)) for dest, src in files.items()]
        ops += [CommitOperationAdd(path_in_repo=self._p(dest), path_or_fileobj=text.encode()) for dest, text in texts.items()]
        if ops:
            self.api.create_commit(self.repo_id, operations=ops, commit_message=message, repo_type="model")

    def pull(self, prefix: str, dest: Path) -> int:
        from huggingface_hub import snapshot_download
        with tempfile.TemporaryDirectory() as tmp:
            snapshot_download(self.repo_id, repo_type="model", token=self.token, local_dir=tmp,
                              allow_patterns=[self._p(prefix) + "/**"])
            return LocalStore(tmp).pull(self._p(prefix), dest)

    def delete(self, prefix: str) -> None:
        from huggingface_hub.errors import EntryNotFoundError
        try:
            self.api.delete_folder(self._p(prefix), repo_id=self.repo_id, repo_type="model",
                                   commit_message=f"delete {prefix}")
        except EntryNotFoundError:
            pass

    def describe(self) -> str:
        return f"https://huggingface.co/{self.repo_id}/tree/main/{self.prefix} (private)"


def as_store(store) -> "LocalStore | HubStore":
    return LocalStore(store) if isinstance(store, (str, Path)) else store


class StageRun:
    """Step bookkeeping for one stage: .done markers, saved outputs and the run log, all in the store."""

    def __init__(self, store, stage: str):
        self.store, self.stage = as_store(store), stage
        self.local = ROOT / "runs" / stage            # local copy of the log and the error file
        self.local.mkdir(parents=True, exist_ok=True)
        self.log_file = self.local / "run_log.txt"
        if not self.log_file.exists():
            self.log_file.write_text(self.store.read_text(f"{stage}/run_log.txt") or "")
        self.t0 = time.time()

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  +{(time.time() - self.t0) / 60:6.1f} min  {msg}"
        print(line, flush=True)
        with open(self.log_file, "a") as f:
            f.write(line + "\n")

    def push(self, files: list[str] = (), texts: dict[str, str] | None = None, message: str = "update") -> None:
        """Commit files (paths relative to ROOT) as artifacts, plus texts and the current run log."""
        payload = {f"{self.stage}/artifacts/{rel}": ROOT / rel for rel in files}
        texts = {**(texts or {}), f"{self.stage}/run_log.txt": self.log_file.read_text()}
        self.store.commit(payload, texts, f"{self.stage}: {message}")

    def done(self, step: str) -> dict | None:
        text = self.store.read_text(f"{self.stage}/{step}.done")
        return json.loads(text) if text else None

    def restore(self) -> int:
        """Pull outputs saved in earlier sessions back into ROOT, so later steps can use them."""
        return self.store.pull(f"{self.stage}/artifacts", ROOT)

    def fail(self, name: str, detail: str) -> None:
        (self.local / "last_error.txt").write_text(detail)
        try:
            self.push(texts={f"{self.stage}/last_error.txt": detail}, message=f"{name} failed")
        except Exception as e:   # the store itself may be the problem; never hide the original error
            print(f"could not push the error report: {e}", flush=True)

    def step(self, name: str, fn, outputs=()):
        """Run fn once across sessions: skip if done before, else run, push outputs + marker in one commit."""
        prior = self.done(name)
        if prior is not None:
            self.log(f"{name}: done in an earlier session, skipped")
            return prior.get("result")
        self.log(f"{name}: start")
        try:
            result = fn()
        except Exception as e:
            self.log(f"{name}: FAILED {type(e).__name__}: {e} (full traceback in last_error.txt)")
            self.fail(name, traceback.format_exc())
            raise
        files = sorted({f.relative_to(ROOT).as_posix() for pattern in outputs for f in ROOT.glob(pattern) if f.is_file()})
        marker = {"result": result, "files": files, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.log(f"{name}: done -> {json.dumps(result, default=str)[:300]} ({len(files)} files)")
        self.push(files, {f"{self.stage}/{name}.done": json.dumps(marker, indent=1, default=str)}, name)
        return result


def zip_and_download(run: StageRun, name: str, patterns: list[str]) -> Path:
    """Local zip of a stage's outputs, then the browser download (Colab). The store already has everything."""
    from scripts import colab_session as cs
    out_dir = Path("/content") if Path("/content").exists() else ROOT / "dist"
    out_dir.mkdir(parents=True, exist_ok=True)
    z = cs.pack_results(name, patterns, out_dir=out_dir)
    run.log(f"zip ready: {z} ({z.stat().st_size / 1e6:.1f} MB)")
    try:
        from google.colab import files
        files.download(str(z))
        run.log("download started; if your browser blocked it: Files panel -> right-click the zip -> Download")
    except ImportError:
        pass
    return z


def run_tests(run: StageRun, files: list[str]) -> str:
    out = subprocess.run([sys.executable, "-m", "pytest", *files, "-q"], cwd=ROOT, capture_output=True, text=True)
    summary = (out.stdout.strip().splitlines() or ["no output"])[-1]
    if out.returncode != 0:
        run.log(f"tests FAILED: {summary} (output in last_error.txt)")
        run.fail("tests", out.stdout[-6000:] + "\n" + out.stderr[-3000:])
        raise RuntimeError(f"tests failed: {summary}")
    run.log(f"tests: {summary}")
    return summary


# --- shotcheck ------------------------------------------------------------------------------

def _ensure_frames(run: StageRun, data_root: Path, smoke: bool) -> None:
    from scripts.shotcheck import make_dataset
    from scripts.shotcheck.frames import resolve_frame
    if not smoke:
        make_dataset.download(data_root)
        make_dataset.unpack(data_root)
    expected = json.loads((OUTPUTS / "shotcheck_dataset_stats.json").read_text())["splits"]
    for split in ["train", "val", "test", "shotbench"]:
        df = make_dataset.load_split(split)
        missing = sum(not resolve_frame(p).exists() for p in df["path"])
        run.log(f"frames {split}: {len(df)} (Mac build {expected[split]['frames']}), {missing} missing")
        if missing:
            raise FileNotFoundError(f"{missing} {split} frames missing under {data_root}")
        if not smoke and len(df) != expected[split]["frames"]:
            raise ValueError(f"{split} split has {len(df)} frames, the Mac build has {expected[split]['frames']}")


def _contact_sheet(path: Path) -> None:
    """Look at the data before trusting any number: 5 frames per class, from trailers and ShotBench."""
    from scripts.shotcheck import make_dataset
    from scripts.shotcheck.frames import resolve_frame
    from scripts.shotcheck.inspect_data import contact_sheet
    rows = []
    for split in ("train", "shotbench"):
        df = make_dataset.load_split(split)
        for label in ("ECS", "CS", "MS", "FS", "LS"):
            pick = df[df["label5"] == label]
            pick = pick.sample(min(5, len(pick)), random_state=0)
            rows.append((f"{split} {label}", [resolve_frame(p) for p in pick["path"]]))
    contact_sheet(rows, path)


def _fake_vlm(vlm_reference) -> None:
    """Smoke only: answers without a model, so the grading, saving and evaluation code still runs."""
    import random

    class _NoModel:
        device = "cpu"

        def parameters(self):
            return iter(())

    def fake_ask(paths, prompts, model=None, **kw):
        rng = random.Random(len(paths))
        return [rng.choice("ABCDEFG") for _ in paths]

    vlm_reference.ask = fake_ask
    vlm_reference.load_vlm = lambda model_id: (_NoModel(), None)


def run_shotcheck(store, data_root: str | Path = "/content/raw", smoke: bool = False,
                  train_overrides: dict | None = None) -> dict:
    from scripts import colab_session as cs
    from scripts.shotcheck import evaluate, vlm_reference
    from scripts.shotcheck import optimize as sopt
    from scripts.shotcheck.train_deep_learning import TrainConfig, train

    run = StageRun(store, "shotcheck")
    data_root = Path(data_root)
    os.environ["SHOTCHECK_DATA_DIR"] = str(data_root)
    run.log(f"=== shotcheck stage (smoke={smoke}); {run.restore()} files restored from {run.store.describe()}")
    overrides = dict(train_overrides or {})
    if smoke:
        overrides = {"epochs": 1, "pretrained": False, "image_size": (64, 96), "batch_size": 8, "num_workers": 0,
                     **overrides}
        _fake_vlm(vlm_reference)
    else:
        run_tests(run, SHOTCHECK_TESTS)

    tag = vlm_reference.RUN_TAG
    evaluate_step = f"evaluate_r{EVAL_ROUND}"
    frame_steps = (["gate"] + [f"train_{m}" for m, _ in sopt.GRID] + [f"replication_{tag}"]
                   + [f"grade_{v}_{tag}" for v in VLM_ORDER] + sopt.EXP_STEPS + [evaluate_step])
    if any(run.done(s) is None for s in frame_steps):
        _ensure_frames(run, data_root, smoke)
        _contact_sheet(run.local / "samples.jpg")
        run.log("data look: 5 frames per class per source in samples.jpg")
        run.push([(run.local / "samples.jpg").relative_to(ROOT).as_posix()], message="data look")

    run.step("gate", lambda: sopt.gate(train_fn=train, out_path=str(ROOT / "models" / "shotcheck_gate.pt"),
                                       strict=not smoke, **overrides))
    for mode, lr in sopt.GRID:
        def train_mode(mode=mode, lr=lr):
            r = train(TrainConfig(freeze=mode, lr=lr, **overrides))
            cs.free_gpu()
            return {"best_val_macro_f1": r["best_val_macro_f1"], "params": r["params"],
                    "epochs_run": len(r["history"]), "ms_per_image": r["ms_per_image_forward"]}
        run.step(f"train_{mode}", train_mode,
                 [f"models/shotcheck_resnet50_{mode}.pt", f"data/outputs/shotcheck_deep_learning_train_{mode}.json"])
    run.step("select", lambda: sopt.select_from_logs(), ["data/outputs/shotcheck_dl_selection.json"])

    run.step(f"replication_{tag}", lambda: vlm_reference.replicate_shotbench("vlm_shotvl"),
             ["data/outputs/shotcheck_vlm_shotvl_shotbench_replication.json",
              "data/processed/shotcheck/predictions/vlm_shotvl_shotbench_replication_raw.csv"])
    for v in VLM_ORDER:
        def grade(v=v):
            out = vlm_reference.main(v)
            if not smoke:
                cs.free_gpu()
                run.log(f"{v}: freed {cs.clear_model_cache([vlm_reference.VLMS[v]['model_id']])} GB of weights")
            return {s: {"macro_f1_5": m["scale5"]["macro_f1"], "unparsed": m["scale5"]["n_unparsed"]}
                    for s, m in out.items()}
        run.step(f"grade_{v}_{tag}", grade, [f"data/processed/shotcheck/predictions/{v}_*",
                                             f"data/outputs/shotcheck_{v}_*.json"])

    def exp_step(name, cfg):
        def fit():
            r = train(cfg)
            cs.free_gpu()
            return {"best_val_macro_f1": r["best_val_macro_f1"], "epochs_run": len(r["history"]),
                    "run_name": cfg.run_name, "params": r["params"]}
        return run.step(name, fit, [f"models/shotcheck_resnet50_{cfg.run_name}.pt",
                                    f"data/outputs/shotcheck_deep_learning_train_{cfg.run_name}.json"])
    exp_results, exp_winner = sopt.run_experiment(exp_step, overrides)
    exp = run.step("exp_select", lambda: sopt.write_experiment(exp_results, exp_winner),
                   ["data/outputs/shotcheck_dl_experiment.json"])

    def evaluate_all():
        evaluate.main()
        return {s: json.loads((OUTPUTS / f"shotcheck_{s}_summary.json").read_text())["metrics"]
                for s in ("test", "shotbench")}
    summary = run.step(evaluate_step, evaluate_all,
                       ["data/outputs/shotcheck_*_test.json", "data/outputs/shotcheck_*_shotbench.json",
                        "data/outputs/shotcheck_test_summary.json", "data/outputs/shotcheck_shotbench_summary.json",
                        "data/processed/shotcheck/predictions/resnet50_*"])
    for split, rows in (summary or {}).items():
        for name, m in rows.items():
            run.log(f"result {split:9s} {name:20s} macro-F1(5) {m['macro_f1_5']}  macro-F1(3) {m['macro_f1_3']}")

    # Every checkpoint is in the store; the zip carries the three modes and the experiment winner only.
    keep = [f"models/shotcheck_resnet50_{m}.pt" for m, _ in sopt.GRID]
    keep += [f"models/shotcheck_resnet50_{exp['winner_run_name']}.pt"] if exp else []
    zip_and_download(run, "shotcheck_results", keep + ["data/outputs/shotcheck_*.json",
                                                       "data/processed/shotcheck/predictions/*", "runs/shotcheck/*"])
    if not smoke and all(run.done(s) for s in frame_steps):
        shutil.rmtree(data_root, ignore_errors=True)
        run.log(f"all shotcheck steps done; frames deleted from {data_root}")
    run.log("=== shotcheck stage finished")
    run.push(message="finished")
    return summary or {}


# --- breakdown ------------------------------------------------------------------------------

def _ensure_breakdown_tables(run: StageRun, smoke: bool) -> None:
    tables = ROOT / "data" / "processed" / "breakdown"
    have = all((tables / f"{s}_{t}.parquet").exists() for s in ("train", "val", "test") for t in ("units", "scenes"))
    if smoke or have:
        run.log(f"breakdown tables present ({'smoke' if smoke else 'reused'})")
        return
    mac = OUTPUTS / "breakdown_dataset_stats.mac.json"
    if not mac.exists():
        shutil.copy2(OUTPUTS / "breakdown_dataset_stats.json", mac)   # the Mac build's stats, from the code zip
    out = subprocess.run([sys.executable, "setup.py", "--stage", "breakdown", "--data", "--features"],
                         cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        run.fail("data", out.stdout[-6000:] + "\n" + out.stderr[-3000:])
        raise RuntimeError("breakdown data build failed (see last_error.txt)")
    expected = json.loads(mac.read_text())["splits"]
    built = json.loads((OUTPUTS / "breakdown_dataset_stats.json").read_text())["splits"]
    for s in ("train", "val", "test"):
        here = (built[s]["films_out"], built[s]["scenes"], built[s]["units"])
        there = (expected[s]["films_out"], expected[s]["scenes"], expected[s]["units"])
        run.log(f"breakdown data {s}: films, scenes, units here {here}, Mac {there}")
        if here != there:
            raise ValueError("rebuild differs from the Mac build; predictions would not line up")


def run_breakdown(store, smoke: bool = False, extra=(), subset_films: int | None = None) -> dict:
    from scripts.breakdown import optimize as bopt
    from scripts.breakdown.evaluate import main as evaluate_breakdown
    from scripts.breakdown.train_deep_learning import main as dl_main

    run = StageRun(store, "breakdown")
    run.log(f"=== breakdown stage (smoke={smoke}); {run.restore()} files restored from {run.store.describe()}")
    extra = list(extra)
    subset = subset_films or bopt.SUBSET_FILMS
    if not smoke:
        run_tests(run, BREAKDOWN_TESTS)
    sweep_names = [bopt.run_name(f, l) for f, l in bopt.GRID]
    if any(run.done(s) is None for s in ["gate", *[f"sweep_{n}" for n in sweep_names], "full", "evaluate"]):
        _ensure_breakdown_tables(run, smoke)

    gate_result = run.step("gate", lambda: bopt.gate(dl_main, extra, strict=not smoke),
                           ["data/outputs/breakdown_dl_minifit_training.json"])
    scores = {}
    for (freeze, lr), name in zip(bopt.GRID, sweep_names):
        def sweep(freeze=freeze, lr=lr, name=name):
            dl_main(bopt.sweep_args(freeze, lr, subset, extra))
            return bopt.training_log(name)["best_val_f1_within_1_subset"]
        scores[(freeze, lr)] = run.step(f"sweep_{name}", sweep, [f"data/outputs/breakdown_{name}_training.json"])
    freeze, lr = bopt.select(scores)
    run.log(f"selected on val: {freeze}, lr {lr} (sweep val F1@1: "
            + ", ".join(f"{n} {s:.4f}" for n, s in zip(sweep_names, scores.values())) + ")")

    def full():
        dl_main(bopt.full_run_args(freeze, lr, extra))
        log = bopt.training_log("deep_learning")
        return {"freeze": freeze, "lr": lr, "val_f1_within_1": log.get("val_f1_within_1"),
                "threshold": log.get("threshold"), "train_seconds": log.get("seconds")}
    run.step("full", full, ["models/breakdown_deep_learning.pt", "data/outputs/breakdown_deep_learning_training.json",
                            "data/processed/breakdown/preds/deep_learning_*.parquet"])
    run.step("select", lambda: bopt.write_selection(scores, gate_result, subset),
             ["data/outputs/breakdown_dl_selection.json"])

    def evaluate_both():
        return {s: {k: v for k, v in evaluate_breakdown(s).get("deep_learning", {}).items() if k != "n"}
                for s in ("val", "test")}
    summary = run.step("evaluate", evaluate_both,
                       ["data/outputs/breakdown_deep_learning_val.json", "data/outputs/breakdown_deep_learning_test.json",
                        "data/outputs/breakdown_comparison_*.json"])
    for split, m in (summary or {}).items():
        run.log(f"result {split:5s} deep_learning " + "  ".join(f"{k} {v}" for k, v in m.items()))

    zip_and_download(run, "breakdown_results", ["models/breakdown_deep_learning.pt", "data/outputs/breakdown_*.json",
                                                "data/processed/breakdown/preds/deep_learning_*.parquet", "runs/breakdown/*"])
    run.log("=== breakdown stage finished")
    run.push(message="finished")
    return summary or {}


# --- writer ---------------------------------------------------------------------------------

def _writer_env(run: StageRun, plan) -> None:
    """Fail before any download if a needed package is missing; say which fast kernels are in use."""
    import importlib.util
    import transformers
    from transformers import CONFIG_MAPPING
    from scripts.writer import bakeoff
    missing = [t for t in ("qwen3_5", "gemma4_unified") if t not in CONFIG_MAPPING]
    if missing:
        raise RuntimeError(f"transformers {transformers.__version__} does not know {missing}; install transformers>=5.20")
    for pkg in ("peft", "accelerate", "bitsandbytes"):
        if importlib.util.find_spec(pkg) is None:
            raise RuntimeError(f"{pkg} is not installed (bitsandbytes: the 27B candidate and the judge load in 4-bit)")
    fla = importlib.util.find_spec("fla") is not None
    run.log(f"transformers {transformers.__version__}; flash-linear-attention "
            f"{'present' if fla else 'MISSING: Qwen3.5 linear attention runs on slow torch kernels'}")
    need = sum(bakeoff.SIZE_GB[k] for k in plan.candidates)
    free = shutil.disk_usage("/content" if Path("/content").exists() else ROOT).free / 1e9
    run.log(f"disk free {free:.0f} GB; the bake-off downloads ~{need:.0f} GB of weights")
    if free < need + 10:
        run.log("WARNING: the bake-off may run out of disk; free space (old model caches) before continuing")


def run_writer(store, data_store=None, smoke: bool = False, plan=None) -> dict:
    """The writer stage, every step resumable. data_store: where the writer data lives (the private repo
    under data/), fetched and checked against its sha256 manifest; None when it is already local."""
    from scripts import colab_session as cs
    from scripts.writer import judge as wjudge
    from scripts.writer import manifest
    from scripts.writer import stage as ws

    run = StageRun(store, "writer")
    run.log(f"=== writer stage (smoke={smoke}); {run.restore()} files restored from {run.store.describe()}")
    plan = plan or ws.Plan()
    if data_store is not None:                 # data first, so the tests that read it run instead of skipping
        man = manifest.fetch(data_store)
        run.log(f"writer data: {len(man['files'])} files, sha256 checked "
                f"({'downloaded' if man['downloaded'] else 'already here'})")
    if not smoke:
        run_tests(run, WRITER_TESTS)
        _writer_env(run, plan)
    runs = "data/processed/writer/runs"

    bake = {}
    for key in plan.candidates:
        bake[key] = run.step(f"bakeoff_{key}", lambda key=key: ws.bakeoff_step(plan, key, run.log),
                             [f"data/outputs/writer_bakeoff_{key}.json", f"{runs}/bakeoff/bakeoff_{key}_val.jsonl"])
    choice = run.step("pick", lambda: ws.pick_step(bake), ["data/outputs/writer_bakeoff_selection.json"])
    judge_id = wjudge.judge_for(choice["model_id"])
    run.log(f"writer: {choice['model_id']} ({'4-bit' if choice['quant4'] else 'bf16'}); judge: {judge_id}")
    if not smoke:
        losers = [bakeoff_id for bakeoff_id in (v["model_id"] for v in bake.values())
                  if bakeoff_id not in (choice["model_id"], judge_id)]
        run.log(f"freed {cs.clear_model_cache(losers)} GB of bake-off weights no longer needed")

    gate_result = run.step("gate", lambda: ws.gate_step(plan, choice, run.log), ["data/outputs/writer_gate.json"])
    budget = gate_result["budget_packs"]
    sweeps = {}
    for lr in plan.sweep_lrs:
        sweeps[lr] = run.step(f"sweep_lr{lr:g}", lambda lr=lr: ws.sweep_step(plan, choice, lr, budget, run.log),
                              [f"data/outputs/writer_sweep_lr{lr:g}.json"])
    lr = min(sweeps.values(), key=lambda r: r["val_nll_per_word"])["lr"]
    run.log("learning rate picked on val NLL/word: " + ", ".join(f"{r['lr']:g} {r['val_nll_per_word']}"
                                                                for r in sweeps.values()) + f" -> {lr:g}")
    arms = {}
    for arm in ws.ARMS:
        arms[arm] = run.step(f"train_{arm}", lambda arm=arm: ws.train_arm_step(plan, choice, arm, lr, budget,
                                                                              run.store, run.log),
                             [f"data/outputs/writer_train_{arm}.json", f"{runs}/{arm}/adapter/*"])

    tested = {}
    for tier in ws.TIERS:
        tested[tier] = run.step(f"test_{tier}", lambda tier=tier: ws.test_tier_step(plan, choice, tier, run.log),
                                [f"{runs}/test/{tier}.jsonl"])
    ws.release()
    instrument = run.step("judge_instrument", lambda: ws.instrument_step(plan, choice, run.log),
                          ["data/outputs/writer_judge_instrument.json"])
    judged = {}
    if instrument["passed"] or plan.judge_untrusted:
        for tier in ws.TIERS:
            judged[tier] = run.step(f"judge_{tier}", lambda tier=tier: ws.judge_tier_step(plan, choice, tier, run.log),
                                    [f"{runs}/test/judge_{tier}.jsonl"])
    else:
        run.log("the judge failed its instrument check on val: no fool rates are reported")
    ws.release()
    summary = run.step("evaluate", lambda: ws.evaluate_step(plan, choice, tested, judged, instrument, run.log),
                       ["data/outputs/writer_test_summary.json"])

    zip_and_download(run, "writer_results", ["data/outputs/writer_*.json", f"{runs}/*/adapter/*", f"{runs}/test/*",
                                             f"{runs}/bakeoff/*", "runs/writer/*"])
    run.log("=== writer stage finished")
    run.push(message="finished")
    return summary or {}


# --- CPU smoke run --------------------------------------------------------------------------

def _tiny_modernbert(out_dir: Path, texts) -> None:
    """A randomly initialized 2-layer ModernBERT plus a word-level tokenizer, saved locally (no download)."""
    import re
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast
    words = sorted({w for t in texts for w in re.findall(r"\w+|[^\w\s]", t)})[:20000]
    vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words)}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
                                  sep_token="[SEP]", mask_token="[MASK]")
    cfg = ModernBertConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=2, max_position_embeddings=256, local_attention=64,
                           pad_token_id=0, cls_token_id=2, sep_token_id=3, bos_token_id=2, eos_token_id=3)
    tok.save_pretrained(out_dir)
    ModernBertModel(cfg).save_pretrained(out_dir)


def smoke(workdir: str | Path | None = None) -> dict:
    """Build a tiny copy of the project in a temp folder and run both drivers twice (second run must resume)."""
    import pandas as pd
    tmp = Path(workdir or tempfile.mkdtemp(prefix="almighty_smoke_"))
    for item in ["scripts", "src", "tests", "setup.py"]:
        src = ROOT / item
        if src.is_dir():
            shutil.copytree(src, tmp / item, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
        else:
            shutil.copy2(src, tmp / item)
    for rel in ["data/outputs/shotcheck_naive_train.json", "data/outputs/shotcheck_dataset_stats.json",
                "data/outputs/breakdown_dataset_stats.json", "models/shotcheck_naive.json",
                "models/shotcheck_classical.joblib"]:
        if (ROOT / rel).exists():
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, tmp / rel)

    sc_in, sc_out = ROOT / "data/processed/shotcheck", tmp / "data/processed/shotcheck"
    sc_out.mkdir(parents=True, exist_ok=True)
    for split, per_class in [("train", 12), ("val", 4), ("test", 4), ("shotbench", 4)]:
        df = pd.read_csv(sc_in / f"{split}.csv")
        df.groupby("label5", group_keys=False).head(per_class).to_csv(sc_out / f"{split}.csv", index=False)

    bd_in, bd_out = ROOT / "data/processed/breakdown", tmp / "data/processed/breakdown"
    bd_out.mkdir(parents=True, exist_ok=True)
    texts = []
    for split, n_films in [("train", 6), ("val", 2), ("test", 2)]:
        units = pd.read_parquet(bd_in / f"{split}_units.parquet")
        films = units["film"].unique()[:n_films]
        units = units[units["film"].isin(films)]
        units.to_parquet(bd_out / f"{split}_units.parquet", index=False)
        scenes = pd.read_parquet(bd_in / f"{split}_scenes.parquet")
        scenes[scenes["film"].isin(films)].to_parquet(bd_out / f"{split}_scenes.parquet", index=False)
        texts += units["text"].tolist()
    _tiny_modernbert(tmp / "tiny_modernbert", texts)

    store = tmp / "store"
    extra = ["--model-name", str(tmp / "tiny_modernbert"), "--allow-cpu", "1", "--max-len", "64",
             "--unit-max-tokens", "8", "--batch-size", "8"]
    code = (f"from scripts.colab_run import run_shotcheck, run_breakdown\n"
            f"run_shotcheck({str(store)!r}, data_root={str(ROOT / 'data' / 'raw')!r}, smoke=True)\n"
            f"run_breakdown({str(store)!r}, smoke=True, extra={extra!r}, subset_films=3)\n")
    env = {**os.environ, "PYTHONPATH": str(tmp), "HF_HUB_OFFLINE": "1"}
    timings = []
    for attempt in (1, 2):
        if attempt == 2:
            # A reconnect lands on a fresh machine: drop every local output so run 2 must restore from the store.
            shutil.rmtree(tmp / "runs", ignore_errors=True)
            for pattern in ["models/shotcheck_resnet50_*.pt", "models/breakdown_*.pt", "data/outputs/shotcheck_*_test.json",
                            "data/outputs/*training*.json", "data/outputs/*selection.json",
                            "data/processed/shotcheck/predictions/*", "data/processed/breakdown/preds/*"]:
                for f in tmp.glob(pattern):
                    f.unlink()
        t0 = time.time()
        out = subprocess.run([sys.executable, "-c", code], cwd=tmp, env=env, capture_output=True, text=True)
        timings.append(round(time.time() - t0, 1))
        if out.returncode != 0:
            raise RuntimeError(f"smoke run {attempt} failed:\n{out.stdout[-4000:]}\n{out.stderr[-4000:]}")
    logs = {s: (store / s / "run_log.txt").read_text() for s in ("shotcheck", "breakdown")}
    second = {s: log.split(f"=== {s} stage (smoke=True)")[-1] for s, log in logs.items()}
    restored = {s: int(log.split(f"=== {s} stage (smoke=True); ")[-1].split(" files restored")[0])
                for s, log in logs.items()}
    return {"workdir": str(tmp), "seconds": timings, "logs": logs, "second_run": second, "restored_on_rerun": restored,
            "restored_files_exist": {p: (tmp / p).exists() for p in ["models/shotcheck_resnet50_partial.pt",
                                                                       "models/breakdown_deep_learning.pt"]},
            "done_markers": {s: sorted(p.name for p in (store / s).glob("*.done")) for s in logs}}


# --- writer CPU smoke run -------------------------------------------------------------------
# Real writer data from a few films (only packs of <= SMOKE_PACK_TOKENS tokens, so a tiny model's
# 151k-word logits stay small on a CPU), the real Qwen tokenizer from the local cache, a tiny randomly
# initialized Qwen3 for every model id (writer candidates and judge alike), and no downloads.

SMOKE_TOKENIZER = "Qwen/Qwen3-8B"
SMOKE_PACK_TOKENS = 1900


def _smoke_tokenizer(model_id=None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(SMOKE_TOKENIZER)


def _tiny_writer(model_id, cfg):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    tok = _smoke_tokenizer()
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                     num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                     max_position_embeddings=8192, pad_token_id=tok.pad_token_id,
                                     eos_token_id=tok.convert_tokens_to_ids("<|im_end|>")))
    m.config.use_cache = False
    return m, {"class": "tiny Qwen3 (smoke)", "missing_keys": [], "unexpected_keys": []}


def _smoke_writer_plan():
    from scripts.writer.stage import Plan
    from scripts.writer.train_lora import TrainConfig
    train = TrainConfig(lr=1e-3, batch_packs=4, micro_batch=1, max_len=2048, eval_every=1, checkpoint_every=1,
                        patience=3, dtype="float32")
    return Plan(bakeoff_packs=2, bakeoff_cards=4, gate_packs=8, gate_val_packs=2, val_packs=2, sweep_lrs=[1e-3, 3e-3],
                sweep_packs=8, max_train_packs=8, test_cards=6, gen_batch=3, judge_batch=2, max_new_tokens=8,
                strict_gate=False, judge_untrusted=True, train=train, loader=_tiny_writer,
                tokenizer_loader=_smoke_tokenizer)


def _writer_smoke_data(tmp: Path) -> None:
    import pandas as pd
    src, out = ROOT / "data/processed/writer", tmp / "data/processed/writer"
    out.mkdir(parents=True, exist_ok=True)
    films = set()
    for split, n_acclaimed, n_other in [("train", 3, 2), ("val", 2, 0), ("test", 2, 0)]:
        packs = pd.read_parquet(src / f"{split}_packs.parquet")
        short = packs[packs["tokens_total"] <= SMOKE_PACK_TOKENS]
        n = short.groupby(["imdb_id", "acclaimed"]).size().reset_index(name="n")
        n = n[n["n"] >= 4].sort_values("imdb_id")
        pick = list(n[n["acclaimed"]]["imdb_id"][:n_acclaimed]) + list(n[~n["acclaimed"]]["imdb_id"][:n_other])
        short[short["imdb_id"].isin(pick)].to_parquet(out / f"{split}_packs.parquet", index=False)
        pd.read_parquet(src / f"{split}_scenes.parquet", filters=[("imdb_id", "in", pick)]).to_parquet(
            out / f"{split}_scenes.parquet", index=False)
        films.update(pick)
    with open(src / "films.jsonl", encoding="utf-8") as f, open(out / "films.jsonl", "w", encoding="utf-8") as g:
        for line in f:
            if json.loads(line)["imdb_id"] in films:
                g.write(line)
    genres = ROOT / "data/raw/wikidata/genres.csv"
    (tmp / "data/raw/wikidata").mkdir(parents=True, exist_ok=True)
    shutil.copy2(genres, tmp / "data/raw/wikidata/genres.csv")


def smoke_writer(workdir: str | Path | None = None) -> dict:
    """run_writer on a CPU, twice: the second run is a fresh machine and must skip every step."""
    tmp = Path(workdir or tempfile.mkdtemp(prefix="almighty_writer_smoke_"))
    for item in ["scripts", "src", "tests", "setup.py"]:
        src = ROOT / item
        if src.is_dir():
            shutil.copytree(src, tmp / item, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
        else:
            shutil.copy2(src, tmp / item)
    _writer_smoke_data(tmp)
    store = tmp / "store"
    code = (f"from scripts.colab_run import run_writer, _smoke_writer_plan\n"
            f"run_writer({str(store)!r}, smoke=True, plan=_smoke_writer_plan())\n")
    env = {**os.environ, "PYTHONPATH": str(tmp), "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    timings, logs = [], []
    for attempt in (1, 2):
        if attempt == 2:      # a reconnect lands on a fresh machine: drop every local output
            shutil.rmtree(tmp / "runs", ignore_errors=True)
            shutil.rmtree(tmp / "data/processed/writer/runs", ignore_errors=True)
            for f in (tmp / "data/outputs").glob("writer_*.json"):
                f.unlink()
        t0 = time.time()
        out = subprocess.run([sys.executable, "-c", code], cwd=tmp, env=env, capture_output=True, text=True)
        timings.append(round(time.time() - t0, 1))
        if out.returncode != 0:
            raise RuntimeError(f"writer smoke run {attempt} failed:\n{out.stdout[-4000:]}\n{out.stderr[-4000:]}")
        logs.append((tmp / "runs/writer/run_log.txt").read_text())
    second = logs[1][len(logs[0]):] if logs[1].startswith(logs[0]) else logs[1]
    summary = json.loads((tmp / "data/outputs/writer_test_summary.json").read_text())
    return {"workdir": str(tmp), "seconds": timings, "log": logs[1], "second_run": second, "summary": summary,
            "done_markers": sorted(p.name for p in (store / "writer").glob("*.done")),
            "checkpoints_left": sorted(str(p.relative_to(store)) for p in (store / "writer").rglob("checkpoints/*/*")),
            "adapters_restored": [(tmp / f"data/processed/writer/runs/{a}/adapter/adapter_model.safetensors").exists()
                                  for a in ("ft_acclaimed", "ft_all")]}


if __name__ == "__main__":
    if "--smoke-writer" in sys.argv:
        r = smoke_writer()
        print(f"writer smoke runs took {r['seconds']} s in {r['workdir']}\n\n{r['log']}")
        sys.exit(0)
    if "--smoke" in sys.argv:
        r = smoke()
        print(f"smoke runs took {r['seconds']} s in {r['workdir']}")
        for stage, log in r["logs"].items():
            print(f"\n--- {stage} run_log.txt ---\n{log}")
