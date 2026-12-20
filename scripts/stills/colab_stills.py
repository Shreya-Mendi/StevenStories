"""
The stills stage on one Colab A100, as resumable steps (scripts/colab_run.StageRun). One notebook cell
per part; each part is one function call, so a disconnected tab does not stop a running cell, and a
rerun skips every finished step and pulls its outputs back from the store.

    bakeoff      per candidate: render (both modes it serves) -> grade; then the pick per mode
    experiment   on each mode's winner: stage a (text / pose / depth / both at 0.75), pick the control
                 type, stage b (that type at 0.5 and 1.0), the experiment table
    tiers        on each winner: character sheets, one LoRA per recurring character, naive / middle /
                 deep tiers, the tier table and the 5-mispredictions template
    round_one    the anime story in stories/round-one, drawn with the anime winner's picked tier (the
                 stills the app shows), graded so the app can say how each framing came out
    pack         a zip of the result JSONs and the round-one stills, downloaded

Storage (Shreya, 2026-12-19): no Google Drive anywhere. Everything a step keeps is pushed to her
PRIVATE Hugging Face repo through HubStore the moment the step ends: result JSONs, generated stills,
grades, and the trained character LoRAs (small, and needed to resume). Never pushed: base model
weights (they re-download from their own repos) and any trailer or anime frame. The control images
(pose skeletons, depth maps) come in the code zip and stay on the runtime.

Disk and memory: the GPU is emptied between candidates. A candidate's weights (40.7 GB at most,
models.disk_plan()) are deleted from the Hugging Face cache after use whenever less than KEEP_DISK_GB is
free, so the four never pile up (99.6 GB together) but a winner the next part needs is kept if it fits.

CPU smoke run of every part with fake renderers, stand-in graders and a fake LoRA trainer, twice (the
second run starts from an empty runtime and must restore everything from the store):
    python -m scripts.stills.colab_stills --smoke
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts.colab_run import StageRun, run_tests, zip_and_download
from scripts.stills import bakeoff, character_lora, character_sheets, evaluate, structure
from scripts.stills.models import IP_ADAPTER_PLUS, RUN_ORDER, get_candidate
from scripts.stills.shot_list import ROOT, load_story, recurring_cast

STAGE = "stills"
PARTS = ("bakeoff", "experiment", "tiers", "round_one", "pack")
TESTS = ["tests/test_stills.py", "tests/test_stills_structure.py", "tests/test_stills_graders.py",
         "tests/test_stills_pipeline.py", "tests/test_stills_story.py"]
OUT = bakeoff.DEFAULT_OUT
KEEP_DISK_GB = 90                          # room for the largest candidate (40.7 GB) twice, plus outputs (inferred)
SMOKE_SHOTS = ["S04_02", "S04_04"]         # Theo with Mara, then Theo alone: two recurring characters
TIER_ARM = {"tier_naive": "naive", "tier_middle": "middle", "tier_deep": "deep"}


def _rel(p: Path) -> str:
    return Path(p).relative_to(ROOT).as_posix()


def subset(story: dict, shot_ids) -> dict:
    if not shot_ids:
        return story
    keep = set(shot_ids)
    return {**story, "shots": [s for s in story["shots"] if s["id"] in keep]}


def cast_in(story: dict) -> list[str]:
    """Recurring characters who appear in at least one shot of this story."""
    return [c for c in recurring_cast(story) if any(c in s["characters"] for s in story["shots"])]


class Session:
    """Everything the parts share: store, story, graders, renderer factory, cleanup."""

    def __init__(self, store, smoke: bool, shot_ids=None, renderer_factory=None, graders=None, lora_runner=None,
                 candidates=None, sheet_seeds: int | None = None):
        from scripts.stills.graders import Graders

        self.run = StageRun(store, STAGE)
        self.smoke, self.shot_ids = smoke, shot_ids
        self.factory = renderer_factory
        self.graders = graders or Graders(stand_in=smoke, device="cpu" if smoke else "cuda")
        self.lora_runner = lora_runner
        self.candidates = list(candidates or RUN_ORDER)
        self.sheet_seeds = sheet_seeds or character_sheets.SEEDS
        self.device = "cpu" if smoke else "cuda"

    def story(self, slug: str) -> dict:
        return subset(load_story(structure.story_path(slug)), self.shot_ids if slug == "eval" else None)

    def records(self, slug: str) -> dict:
        path = structure.STRUCTURE_DIR / slug / "structure.json"
        if not path.exists():
            raise FileNotFoundError(f"{_rel(path)} is missing: build it on the Mac with "
                                    f"`python -m scripts.stills.structure --slug {slug}`, then rebuild the code zip")
        return structure.load_records(slug)

    def free(self, cand_key: str | None = None) -> None:
        """Empty the GPU; delete a candidate's weights only when the disk could not take the next one,
        so a winner used by the next part is not downloaded again."""
        gc.collect()
        if self.smoke:
            return
        from scripts import colab_session as cs
        cs.free_gpu()
        disk = cs.status(cand_key or "free").get("disk_free_gb", 0)
        if cand_key and disk < KEEP_DISK_GB:
            freed = cs.clear_model_cache(get_candidate(cand_key).repo_ids + [IP_ADAPTER_PLUS.repo_id])
            self.run.log(f"{disk} GB disk free < {KEEP_DISK_GB}: deleted {cand_key} weights ({freed} GB)")

    def render(self, cand_key: str, mode: str, arms: dict, slug: str = "eval", **kw) -> dict:
        return bakeoff.run_arms(cand_key, mode, arms, story=self.story(slug), slug=slug, out_root=OUT,
                                renderer_factory=self.factory, device=self.device, log=self.run.log, **kw)

    def grade(self, cand_key: str, mode: str, slug: str = "eval") -> int:
        if not self.smoke:      # a grader checkpoint missing from the code zip comes from the store
            from scripts.stills.graders import SHOT_SIZE_CHECKPOINTS
            from scripts.stills.story_stills import CHECKPOINT_SHA256, fetch_from_store
            ckpt = SHOT_SIZE_CHECKPOINTS[mode]
            fetch_from_store(self.run.store, ckpt, sha256=CHECKPOINT_SHA256.get(ckpt), log=self.run.log)
        cdir = bakeoff.candidate_dir(OUT, slug, cand_key)
        g = evaluate.grade_candidate(cdir, self.story(slug), mode, self.graders, self.records(slug), log=self.run.log)
        return len(g["images"])

    def outputs(self, cand_key: str, slug: str = "eval", mode: str | None = None, arms=("*",)) -> list[str]:
        base = f"{_rel(OUT)}/{slug}/{cand_key}"
        globs = [f"{base}/{bakeoff.RENDERS}", f"{base}/{evaluate.GRADES}", f"{base}/{evaluate.EMBEDDINGS}"]
        return globs + [f"{base}/{mode or '*'}/{a}/*.png" for a in arms]


# --- parts -------------------------------------------------------------------------------------

def part_bakeoff(s: Session) -> dict:
    s.records("eval")
    for key in s.candidates:
        cand = get_candidate(key)

        def render(cand=cand):
            out = {m: s.render(cand.key, m, bakeoff.BAKEOFF) for m in cand.modes}
            s.free(cand.key)
            return out

        s.run.step(f"render_{key}", render, s.outputs(key, arms=["bakeoff"]))
        s.run.step(f"grade_{key}", lambda cand=cand: {m: s.grade(cand.key, m) for m in cand.modes},
                   s.outputs(key, arms=[]))

    def pick():
        story, out = s.story("eval"), {}
        for mode in ("live_action", "anime"):
            keys = [k for k in s.candidates if mode in get_candidate(k).modes]
            rows = evaluate.summarize(OUT, "eval", story, mode, keys, arms=["bakeoff"])
            decision = evaluate.pick(rows, by="candidate", tie_break="speed")
            evaluate.save(f"stills_bakeoff_{mode}", rows, decision, story, mode)
            s.run.log(f"bake-off {mode}: {decision['reason']}")
            out[mode] = decision["winner"]
        return out

    return s.run.step("pick_bakeoff", pick, ["data/outputs/stills_bakeoff_*.json"])


def winners(s: Session) -> dict:
    marker = s.run.done("pick_bakeoff")
    if marker is None:
        raise RuntimeError("run the bakeoff part first: no pick_bakeoff marker in the store")
    return marker["result"]


def part_experiment(s: Session) -> dict:
    out = {}
    for mode, w in winners(s).items():
        arms_a = bakeoff.experiment_arms("a")
        s.run.step(f"exp_a_{mode}", lambda w=w, mode=mode: s.render(w, mode, arms_a), s.outputs(w, mode=mode, arms=arms_a))
        s.run.step(f"exp_a_grade_{mode}", lambda w=w, mode=mode: s.grade(w, mode), s.outputs(w, arms=[]))

        def choose(w=w, mode=mode):
            rows = evaluate.summarize(OUT, "eval", s.story("eval"), mode, [w], arms=list(arms_a))
            structured = [r for r in rows if r["arm"] != "exp_text"]
            overall = evaluate.pick(rows, by="arm", tie_break="speed")
            best = evaluate.pick(structured, by="arm", tie_break="speed")
            kind = best["winner"].removeprefix("exp_").rsplit("_", 1)[0]
            s.run.log(f"experiment {mode}: best of all {overall['winner']}; best structure {kind} ({best['reason']})")
            return {"kind": kind, "best_overall": overall["winner"]}

        kind = s.run.step(f"exp_choose_{mode}", choose)["kind"]
        arms_b = bakeoff.experiment_arms("b", kind)
        s.run.step(f"exp_b_{mode}", lambda w=w, mode=mode: s.render(w, mode, arms_b), s.outputs(w, mode=mode, arms=arms_b))
        s.run.step(f"exp_b_grade_{mode}", lambda w=w, mode=mode: s.grade(w, mode), s.outputs(w, arms=[]))

        def table(w=w, mode=mode, kind=kind):
            names = ["bakeoff", *arms_a, *arms_b]
            story = s.story("eval")
            rows = evaluate.summarize(OUT, "eval", story, mode, [w], arms=names)
            evaluate.save(f"stills_experiment_{mode}", rows, evaluate.pick(rows, by="arm"), story, mode,
                          extra={"candidate": w, "stage_a_structure_winner": kind})
            return {"rows": len(rows)}

        s.run.step(f"exp_table_{mode}", table, [f"data/outputs/stills_experiment_{mode}.json"])
        s.free(w)
        out[mode] = kind
    return out


def sheets_and_loras(s: Session, w: str, mode: str, slug: str, prefix: str, need_loras: bool) -> dict:
    story = s.story(slug)
    sheet_root = f"{_rel(OUT)}/{slug}/{w}/{mode}/sheets"
    sheets = s.run.step(f"{prefix}sheets_{mode}", lambda: character_sheets.make_sheets(
        w, mode, story, s.graders, slug=slug, out_root=OUT, characters=cast_in(story), seeds=s.sheet_seeds,
        renderer_factory=s.factory, device=s.device, log=s.run.log), [f"{sheet_root}/**/*"])
    loras = {}
    if need_loras:
        s.free()
        for ck, info in sheets.items():
            first = (bakeoff.resolve_path(info["train_dir"]) / "metadata.jsonl").read_text().splitlines()[0]
            prompt = json.loads(first)["text"]
            weights = character_lora.lora_path(w, mode, slug, ck)
            s.run.step(f"{prefix}lora_{mode}_{ck}", lambda ck=ck, info=info, prompt=prompt: character_lora.train(
                w, mode, slug, ck, bakeoff.resolve_path(info["train_dir"]), prompt, runner=s.lora_runner, log=s.run.log),
                [_rel(weights), f"data/outputs/stills_loras_{slug}_{mode}.json"])
            loras[ck] = _rel(weights)
    return {"refs": {c: i["reference"] for c, i in sheets.items()},
            "triggers": {c: i["trigger"] for c, i in sheets.items()}, "loras": loras}


def part_tiers(s: Session) -> dict:
    out = {}
    for mode, w in winners(s).items():
        assets = sheets_and_loras(s, w, mode, "eval", "", need_loras=True)
        for arm, arm_def in bakeoff.TIER_ARMS.items():
            s.run.step(f"{arm}_{mode}", lambda w=w, mode=mode, arm=arm, arm_def=arm_def: s.render(
                w, mode, {arm: arm_def}, char_refs=assets["refs"], char_loras=assets["loras"] or None,
                triggers=assets["triggers"]), s.outputs(w, mode=mode, arms=[arm]))
            s.run.step(f"{arm}_grade_{mode}", lambda w=w, mode=mode: s.grade(w, mode), s.outputs(w, arms=[]))

        def table(w=w, mode=mode):
            story = s.story("eval")
            rows = evaluate.summarize(OUT, "eval", story, mode, [w], arms=list(bakeoff.TIER_ARMS))
            decision = evaluate.pick(rows, by="arm", tie_break="identity")
            evaluate.save(f"stills_tiers_{mode}", rows, decision, story, mode, extra={"candidate": w})
            template = ROOT / "data" / "outputs" / f"stills_mispredictions_{mode}.json"
            if not template.exists():       # never overwrite causes and mitigations already written in
                template.write_text(json.dumps(evaluate.mispredictions(OUT, "eval", story, w, mode, decision["winner"]),
                                               indent=1))
            s.run.log(f"tiers {mode}: {decision['reason']}")
            return {"tier": decision["winner"]}

        out[mode] = s.run.step(f"tiers_table_{mode}", table, [f"data/outputs/stills_tiers_{mode}.json",
                                                               f"data/outputs/stills_mispredictions_{mode}.json"])
        s.free(w)
    return out


def part_round_one(s: Session, slug: str = "round-one") -> dict:
    story = s.story(slug)
    mode = story.get("mode", "anime")
    s.records(slug)
    w = winners(s)[mode]
    marker = s.run.done(f"tiers_table_{mode}")
    if marker is None:
        raise RuntimeError(f"run the tiers part first: no tiers_table_{mode} marker in the store")
    tier = marker["result"]["tier"]
    arm = bakeoff.TIER_ARMS[tier]
    assets = {"refs": {}, "triggers": {}, "loras": {}}
    if arm.character_reference or arm.character_lora:
        assets = sheets_and_loras(s, w, mode, slug, "round_one_", need_loras=arm.character_lora)
    s.run.step("round_one_render", lambda: s.render(w, mode, {tier: arm}, slug=slug, char_refs=assets["refs"],
                                                    char_loras=assets["loras"] or None, triggers=assets["triggers"]),
               s.outputs(w, slug=slug, mode=mode, arms=[tier]))
    s.run.step("round_one_grade", lambda: s.grade(w, mode, slug), s.outputs(w, slug=slug, arms=[]))

    def table():
        rows = evaluate.summarize(OUT, slug, story, mode, [w], arms=[tier])
        grades = json.loads((bakeoff.candidate_dir(OUT, slug, w) / evaluate.GRADES).read_text())["images"]
        shots = {g["shot_id"]: {"image": f"{_rel(OUT)}/{slug}/{w}/{rel}", "framing": g["framing"]["text"],
                                "verdict": g["framing"]["verdict"]}
                 for rel, g in grades.items() if g["arm"] == tier}
        evaluate.save(f"stills_{slug}", rows, None, story, mode, extra={"candidate": w, "tier": tier, "shots": shots})
        return {"tier": tier, "shots": len(shots)}

    result = s.run.step("round_one_table", table, [f"data/outputs/stills_{slug}.json"])
    s.free(w)
    return result


def part_pack(s: Session) -> str:
    z = zip_and_download(s.run, "stills_results", ["data/outputs/stills_*.json", f"{_rel(OUT)}/round-one/*/*/tier_*/*.png",
                                                    f"{_rel(OUT)}/*/*/*/sheets/*/train/front.png", "runs/stills/run_log.txt"])
    return str(z)


def run_stills(store, parts=PARTS, smoke: bool = False, **session_kw) -> dict:
    s = Session(store, smoke, **session_kw)
    s.run.log(f"=== stills stage (smoke={smoke}); {s.run.restore()} files restored from {s.run.store.describe()}")
    if not smoke:
        run_tests(s.run, TESTS)
    results = {}
    for part in parts:
        if part not in PARTS:
            raise ValueError(f"unknown part {part!r}; parts are {PARTS}")
        results[part] = globals()[f"part_{part}"](s)
    return results


# --- the CPU smoke run -------------------------------------------------------------------------

def _fake_lora_trainer(cmd: list[str]) -> None:
    """Writes a LoRA file with diffusers-style keys where the real trainer would."""
    import torch
    from safetensors.torch import save_file

    out = Path(cmd[cmd.index("--output_dir") + 1])
    out.mkdir(parents=True, exist_ok=True)
    r = int(cmd[cmd.index("--rank") + 1])
    save_file({"transformer.transformer_blocks.0.attn.to_q.lora_A.weight": torch.zeros(r, 8),
               "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": torch.zeros(8, r)},
              str(out / character_lora.WEIGHTS))


def _synthetic_reference(dest: Path, stories: dict[str, dict]) -> dict[str, dict[str, str]]:
    """A tiny reference index (one made-up frame per shot) so structure.build runs as on the Mac."""
    import pandas as pd
    from PIL import Image

    (dest / "depth").mkdir(parents=True, exist_ok=True)
    rows, refs = [], {}
    with open(dest / "poses.jsonl", "w") as f:
        for slug, story in stories.items():
            refs[slug] = {}
            for i, shot in enumerate(story["shots"]):
                ref_id = f"tt0000000_{slug}_{i:04d}"
                refs[slug][shot["id"]] = ref_id
                rows.append({"ref_id": ref_id, "film": "tt0000000", "width": 1920, "height": 800})
                kp = np.zeros((134, 3))
                kp[:18] = np.c_[np.linspace(0.45, 0.55, 18), np.linspace(0.2, 0.9, 18), np.full(18, 0.9)]
                people = [{"box": [0.4, 0.15, 0.6, 0.95], "main": True, "keypoints": kp.round(4).tolist()}]
                f.write(json.dumps({"ref_id": ref_id, "people": people}) + "\n")
                Image.fromarray(np.tile(np.linspace(0, 255, 768, dtype=np.uint8), (320, 1))).save(
                    dest / "depth" / f"{ref_id}.png")
    pd.DataFrame(rows).to_parquet(dest / "index.parquet", index=False)
    return refs


def smoke(workdir: str | Path | None = None) -> dict:
    """Copy the project to a temp folder, run every part twice on a CPU, and report what the second run did."""
    tmp = Path(workdir or tempfile.mkdtemp(prefix="stills_smoke_"))
    for item in ["scripts", "src", "tests", "setup.py", "data/examples"]:
        src = ROOT / item
        if src.is_dir():
            shutil.copytree(src, tmp / item, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
        else:
            (tmp / item).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, tmp / item)
    eval_story = subset(load_story(structure.EVAL_STORY), SMOKE_SHOTS)
    round_one = {**eval_story, "mode": "anime", "title": "smoke round one"}
    (tmp / "stories" / "round-one").mkdir(parents=True, exist_ok=True)
    (tmp / "stories" / "round-one" / "story.json").write_text(json.dumps(round_one))
    refs = _synthetic_reference(tmp / "reference", {"eval": eval_story, "round-one": round_one})
    for slug, story in (("eval", eval_story), ("round-one", round_one)):
        structure.build(slug, story, refs[slug], reference_dir=tmp / "reference",
                        out_dir=tmp / "data" / "processed" / "stills" / "structure")

    store = tmp / "store"
    code = ("from scripts.stills.colab_stills import run_stills, SMOKE_SHOTS, _fake_lora_trainer\n"
            "from scripts.stills.renderers import fake_factory\n"
            f"run_stills({str(store)!r}, smoke=True, shot_ids=SMOKE_SHOTS, renderer_factory=fake_factory(),\n"
            "           lora_runner=_fake_lora_trainer, sheet_seeds=2)\n")
    env = {**os.environ, "PYTHONPATH": str(tmp), "HF_HUB_OFFLINE": "1"}
    seconds = []
    for attempt in (1, 2):
        if attempt == 2:
            # A reconnect lands on a fresh runtime: only the code zip (structure included) is there.
            for rel in ["runs", "models", "data/outputs"]:
                shutil.rmtree(tmp / rel, ignore_errors=True)
            for d in (tmp / "data" / "processed" / "stills").iterdir():
                if d.name != "structure":
                    shutil.rmtree(d)
        t0 = time.time()
        out = subprocess.run([sys.executable, "-c", code], cwd=tmp, env=env, capture_output=True, text=True)
        seconds.append(round(time.time() - t0, 1))
        if out.returncode != 0:
            raise RuntimeError(f"smoke run {attempt} failed:\n{out.stdout[-4000:]}\n{out.stderr[-4000:]}")
    log = (tmp / "runs" / STAGE / "run_log.txt").read_text()       # the second runtime's log, store log first
    second = log.split("=== stills stage (smoke=True)")[-1]
    restored = int(second.split("; ")[1].split(" files restored")[0])
    return {"workdir": str(tmp), "seconds": seconds, "log": log, "second_run": second, "restored_on_rerun": restored,
            "done_markers": sorted(p.name for p in (store / STAGE).glob("*.done")),
            "outputs": sorted(p.name for p in (tmp / "data" / "outputs").glob("stills_*.json"))}


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        r = smoke()
        print(f"stills smoke runs took {r['seconds']} s in {r['workdir']}\n")
        print(r["log"])
        print("result files:", r["outputs"])
