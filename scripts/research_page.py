"""
The research page's numbers and sample frames, generated from data/outputs/*.json and never typed.

  python -m scripts.research_page        (or: python scripts/make_figures.py --site)
    -> site/results.json                  every number the page shows, each block naming its source file
    -> site/media/samples/*.jpg           a few downscaled dataset frames the page talks about
    -> site/media/samples/manifest.json   source, credit and sha256 of each sample

The page (site/index.html) fills every metric from results.json through data-num="dotted.path" spans
and table templates, so a number on the page can only come from a result file. PAEwall's README
drifted from its result files; tests/test_research_page.py rebuilds this JSON and fails if the
committed copy no longer matches, and fails if the page asks for a path the JSON does not have.

Sample frames (Shreya, 2026-12-20: "can add a few as a sample"): the trailer frames and anime frames
are owned by their studios. Only the frames the page discusses are copied, downscaled, each credited,
all listed in one manifest so they can be taken down in one step. Nothing else from data/raw or
data/processed reaches site/.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "data" / "outputs"
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SITE = ROOT / "site"
SAMPLES = SITE / "media" / "samples"

SAMPLE_WIDTH = 480
SHOW_LIVE_ERROR_FRAMES = False   # the five trailer frames on the live-action error cards wait for Shreya's yes; the cards stand without them

# One test-split trailer frame per shot-size class, picked by hand from a seeded draw of six per class
# for clarity (the class is easy to see). Test split, so nothing here is in the retrieval index.
CLASS_EXAMPLES = [
    ("ECS", "trailershotscale/images/tt2245151_shot_0072_3.jpg"),
    ("CS", "trailershotscale/images/tt2171809_shot_0091_3.jpg"),
    ("MS", "trailershotscale/images/tt2184338_shot_0043_3.jpg"),
    ("FS", "trailershotscale/images/tt2053378_shot_0013_3.jpg"),
    ("LS", "trailershotscale/images/tt2088003_shot_0016_3.jpg"),
]
# The retrieval example: round-one shot S01_03, its top-1 reference frame and the two control maps.
RETRIEVAL_SHOT = "S01_03"
# The five anime test mispredictions written up in decisions.md (2026-12-18), in that order.
ANIME_ERRORS = ["135939", "272441", "26042", "258603", "245691"]

BREAKDOWN_MODELS = [
    ("naive", "Cue words", "naive"),
    ("naive_structure", "Action after dialogue", "naive"),
    ("classical", "TF-IDF + LogReg + cohesion", "classical"),
    ("classical_text_only", "Classical, text only (ablation)", "classical"),
    ("deep_learning", "ModernBERT multitask, full fine-tune", "deep"),
]
SHOTCHECK_MODELS = [
    ("naive", "Class-prior random", "naive"),
    ("classical", "HOG + HSV + LinearSVC", "classical"),
    ("resnet50_features", "ResNet-50, frozen backbone", "deep"),
    ("resnet50_partial", "ResNet-50, partial fine-tune", "deep"),
    ("resnet50_full", "ResNet-50, full fine-tune", "deep"),
    ("vlm_qwen3vl", "Qwen3-VL-8B, zero-shot", "reference"),
    ("vlm_shotvl", "ShotVL-7B, from ShotBench's authors", "reference"),
]
ANIME_MODELS = [
    ("naive", "Class-prior random", "naive"),
    ("classical", "HOG + HSV + LinearSVC", "classical"),
    ("zeroshot_resnet50_full", "Live-action ResNet, zero-shot", "deep"),
    ("zeroshot_adabn_resnet50_full", "Zero-shot + AdaBN", "deep"),
    ("anime_resnet50_features_la", "Fine-tuned, frozen backbone", "deep"),
    ("anime_resnet50_partial_la", "Fine-tuned, partial", "deep"),
    ("anime_resnet50_full_la", "Fine-tuned, full, LR 3e-5", "deep"),
    ("anime_resnet50_full_la_lr9e-05", "Fine-tuned, full, LR 9e-5 (selected)", "deep"),
]


def _load(name: str) -> dict:
    return json.loads((OUTPUTS / f"{name}.json").read_text())


def _src(*names: str) -> list[str]:
    return [f"data/outputs/{n}.json" for n in names]


# --- per stage -------------------------------------------------------------------------------------

HEADS = {"boundary": "Scene break", "int_ext": "INT / EXT", "time_of_day": "Day / night", "shot": "Shot size"}
QUOTE_CHARS = 170


def _film_name(film: str) -> str:
    name, _, year = film.rpartition("_")
    return f"{name} ({year})" if year.isdigit() else film


def _clip(text: str, n: int = QUOTE_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


def _breakdown_quotes(e: dict) -> list[dict]:
    """The lines a card shows: for breaks, two lines before and the line in question; for scene labels,
    the scene before and the scene; for shot size, the raw line before camera words are removed."""
    if e["head"] == "boundary":
        lines = e["context"]
        k = next(i for i, c in enumerate(lines) if c.startswith("> "))
        return [{"text": _clip(c[2:]), "mark": i == k} for i, c in enumerate(lines[max(0, k - 2):k + 1], max(0, k - 2))]
    if e["head"] == "shot":
        return [{"text": _clip(e["raw_line"], 260), "mark": True, "note": "raw line, before camera words are removed"}]
    before, this = e["context"]
    label, _, text = before.partition("): ")
    return [{"text": _clip(text), "mark": False, "note": label.replace("Scene before (", "scene before, ")},
            {"text": _clip(this[2:]), "mark": True, "note": "this scene"}]


def _breakdown_errors() -> dict:
    r = _load("breakdown_errors")
    m = r["metrics"]
    show = {"boundary": {1: "new scene", 0: "same scene"}}
    out = []
    for e in m["mispredictions"]:
        fmt = show.get(e["head"], {})
        out.append({"number": e["number"], "head": HEADS[e["head"]], "kind": e["kind"], "film": _film_name(e["film"]),
                    "gold": fmt.get(e["gold"], e["gold"]), "pred": fmt.get(e["pred"], e["pred"]),
                    "classical_same": e["classical"] == e["pred"], "quotes": _breakdown_quotes(e),
                    "cause": e["cause"], "mitigation": e["mitigation"], "tested": e["mitigation_tested"]})
    sl = m["slices"]
    return {"written_up": out, "time_word_share": sl["tod"]["share_with_time_word"],
            "time_same_as_previous": sl["tod"]["same_as_previous_scene"],
            "missed_breaks": sl["boundary"]["missed"], "false_breaks": sl["boundary"]["false_breaks"]}


def breakdown() -> dict:
    test = {}
    for key, _, _ in BREAKDOWN_MODELS:
        r = _load(f"breakdown_{key}_test")
        m = r["metrics"]
        test[key] = {"boundary_exact": m["boundary"]["exact"]["f1"], "boundary_within_1": m["boundary"]["within_1"]["f1"],
                     "int_ext": m["int_ext"]["macro_f1"], "time_of_day": m["time_of_day"]["macro_f1"],
                     "shot": m["shot"]["macro_f1"], "code": r["code_sha256"][:8]}
        n = r["n"]
    val_dl = _load("breakdown_deep_learning_val")["metrics"]
    dl = _load("breakdown_deep_learning_test")["metrics"]
    sel = _load("breakdown_dl_selection")
    train = _load("breakdown_deep_learning_training")
    stats = _load("breakdown_dataset_stats")["splits"]
    sweep = [{"run": run.replace("dl_sweep_", ""), "val_f1_within_1": f1}
             for run, f1 in sel["metrics"]["sweep_val_f1_within_1"].items()]
    curve = [{"step": h["step"], "val_f1_within_1": h["val_f1_within_1"]}
             for h in train["history"] if "val_f1_within_1" in h]
    ie, sh = dl["int_ext"], dl["shot"]
    return {
        "source": _src("breakdown_{model}_test", "breakdown_deep_learning_val", "breakdown_dl_selection",
                       "breakdown_deep_learning_training", "breakdown_dataset_stats", "breakdown_errors"),
        "models": [{"key": k, "label": label, "tier": tier} for k, label, tier in BREAKDOWN_MODELS],
        "n": {"films": n["films"], "units": n["units"], "scenes": n["scenes"],
              "shot_labeled_units": n["shot_labeled_units"], "boundaries": dl["boundary"]["exact"]["n_true"],
              "boundary_share": round(dl["boundary"]["exact"]["n_true"] / n["units"], 4)},
        "data": {s: {"films": stats[s]["films_out"], "scenes": stats[s]["scenes"], "units": stats[s]["units"]}
                 for s in ("train", "val", "test")},
        "screenplays": sum(stats[s]["films_out"] for s in ("train", "val", "test")),
        "test": test,
        "gain": {"dl_over_classical_exact": round(test["deep_learning"]["boundary_exact"] - test["classical"]["boundary_exact"], 4),
                 "format_worth": round(test["classical"]["boundary_exact"] - test["classical_text_only"]["boundary_exact"], 4)},
        "val": {"deep_learning": {"boundary_exact": val_dl["boundary"]["exact"]["f1"],
                                  "boundary_within_1": val_dl["boundary"]["within_1"]["f1"]}},
        "selection": {"sweep": sweep, "subset_films": sel["n"]["subset_films"], "eval_films": sel["n"]["eval_films"],
                      "selected": sel["metrics"]["selected"]},
        "training": {"model": train["config"]["model_name"], "steps": train["steps"],
                     "minutes": round(train["seconds"] / 60, 1), "trainable_params": train["trainable_params"],
                     "threshold": train["threshold"], "curve": curve, "curve_eval_films": train["config"]["eval_films"]},
        "weak": {"int_ext_mixed_f1": ie["per_class_f1"]["INT/EXT"],
                 "int_ext_mixed_n": sum(ie["confusion"]["matrix"][2]), "int_ext_n": ie["n"],
                 "shot_medium_f1": sh["per_class_f1"]["medium"], "shot_medium_n": sum(sh["confusion"]["matrix"][1]),
                 "shot_medium_called_close": sh["confusion"]["matrix"][1][0],
                 "shot_close_n": sum(sh["confusion"]["matrix"][0]), "shot_wide_n": sum(sh["confusion"]["matrix"][2]),
                 "night_called_day": dl["time_of_day"]["confusion"]["matrix"][1][0],
                 "night_n": sum(dl["time_of_day"]["confusion"]["matrix"][1])},
        "errors": _breakdown_errors(),
    }


def _shotcheck_rows(summary: str) -> dict:
    rows = _load(summary)["metrics"]
    return {k: {"macro_f1_5": rows[k]["macro_f1_5"], "accuracy_5": rows[k]["accuracy_5"],
                "macro_f1_3": rows[k]["macro_f1_3"], "params": rows[k].get("params"),
                "ms_per_image": rows[k].get("ms_per_image")} for k, _, _ in SHOTCHECK_MODELS}


def shotcheck() -> dict:
    stats = _load("shotcheck_dataset_stats")["splits"]
    sel = _load("shotcheck_dl_selection")["metrics"]
    full_test = _load("shotcheck_resnet50_full_test")["metrics"]["scale5"]
    full_sb = _load("shotcheck_resnet50_full_shotbench")["metrics"]
    test_n, sb_n = _load("shotcheck_test_summary")["n"], _load("shotcheck_shotbench_summary")["n"]
    test, sb = _shotcheck_rows("shotcheck_test_summary"), _shotcheck_rows("shotcheck_shotbench_summary")
    return {
        "source": _src("shotcheck_test_summary", "shotcheck_shotbench_summary", "shotcheck_dataset_stats",
                       "shotcheck_dl_selection", "shotcheck_resnet50_full_test", "shotcheck_resnet50_full_shotbench",
                       "shotcheck_errors", "shotcheck_reference_check", "model_costs"),
        "models": [{"key": k, "label": label, "tier": tier} for k, label, tier in SHOTCHECK_MODELS],
        "n": {"test": test_n, "shotbench": sb_n},
        "data": {s: {"frames": stats[s]["frames"], "films": stats[s]["films"], "shots": stats[s]["shots"],
                     "label5": stats[s]["label5"]} for s in ("train", "val", "test", "shotbench")},
        "trailer_frames": sum(stats[s]["frames"] for s in ("train", "val", "test")),
        "trailer_films": sum(stats[s]["films"] for s in ("train", "val", "test")),
        "test": test, "shotbench": sb,
        "drop_to_shotbench": round(test["resnet50_full"]["macro_f1_5"] - sb["resnet50_full"]["macro_f1_5"], 4),
        "drop_to_shotbench_3": round(test["resnet50_full"]["macro_f1_3"] - sb["resnet50_full"]["macro_f1_3"], 4),
        "selection": {mode: {"lr": v["lr"], "val_macro_f1": v["best_val_macro_f1"],
                             "trainable": v["params"]["trainable"], "total": v["params"]["total"]}
                      for mode, v in sel["by_mode"].items()},
        "full_test": {"labels": full_test["labels"], "confusion": full_test["confusion"],
                      "per_class_f1": full_test["per_class_f1"],
                      "errors": sum(c for i, row in enumerate(full_test["confusion"]) for j, c in enumerate(row) if i != j),
                      "one_off_errors": sum(c for i, row in enumerate(full_test["confusion"])
                                            for j, c in enumerate(row) if abs(i - j) == 1)},
        "full_shotbench_per_class_f1": full_sb["scale5"]["per_class_f1"],
        "full_shotbench_macro_f1_3": full_sb["scale3"]["macro_f1"],
        "against_shotvl": _against_shotvl(),
        "gflops": round(_load("model_costs")["metrics"]["shotcheck_resnet50"]["flops"] / 1e9, 1),
        "errors": _live_errors(),
    }


def _against_shotvl() -> dict:
    """ShotBench at three sizes, our ResNet minus ShotVL-7B, with the 95% range from redrawing the frames."""
    m = _load("shotcheck_reference_check")["metrics"]["shotbench"]["shotvl"]
    out = {"unreadable": m["unreadable"]}
    for view in ("all_frames", "readable_only"):
        c = m["sizes3"][view]
        out[view] = {"n": c["n"], "difference": c["difference"], "low": c["range95"][0], "high": c["range95"][1]}
    return out


def _live_errors() -> dict:
    r = _load("shotcheck_errors")
    m = r["metrics"]
    sl = m["slices"]
    return {"wrong": r["n"]["wrong"], "frames": r["n"]["frames"],
            "rerun_matches_saved_labels": sl["rerun_matches_saved_labels"],
            "abstain": {k: sl["abstain"][k] for k in ("cutoff_from_val", "val_share_held", "test_share_held",
                                                       "errors_held", "error_rate_on_kept")},
            "qwen_agrees": sl["qwen_agrees_with_resnet"],
            "written_up": [{"number": e["number"], "frame": e["frame"], "film": e["film"], "kind": e["kind"],
                            "label": e["label"], "pred": e["pred"], "confidence": e["confidence"],
                            "classes_apart": e["classes_apart"], "cause": e["cause"], "mitigation": e["mitigation"],
                            "tested": e["mitigation_tested"], "image": f"media/samples/live_{e['frame']}.jpg" if SHOW_LIVE_ERROR_FRAMES else ""}
                           for e in m["mispredictions"]]}


def _first_person(text: str) -> str:
    """The error notes were written about her; the page and the paper are written by her."""
    for a, b in (("Shreya's blind label", "my blind label"), ("agrees with her.", "agrees with me."),
                 ("match her blind label", "match my blind label")):
        text = text.replace(a, b)
    return text


def anime() -> dict:
    summ = _load("shotcheck_anime_test_summary")
    rows, m = summ["metrics"]["rows"], summ["metrics"]
    exp = _load("shotcheck_anime_experiment")["metrics"]["by_run"]
    agree = _load("anime_label_agreement")
    errs = _load("shotcheck_anime_errors")
    seed = _load("shotcheck_anime_seed")["metrics"]
    ds = _load("anime_dataset_stats")
    notes = {r["post_id"]: r for r in csv.DictReader((PROCESSED / "anime" / "misprediction_notes.csv").open())}
    by_post = {str(e["post_id"]): e for e in errs["metrics"]["mispredictions"]}
    series = {}
    for r in exp:
        series.setdefault(r["init"], []).append({"train_frames": r["train_frames"], "lr": r["lr"],
                                                 "val_macro_f1": r["best_val_macro_f1"]})
    for s in series.values():
        s.sort(key=lambda p: p["train_frames"])
    la_test = m["live_action_test"]
    la, im = series["live_action"], series["imagenet"]
    same_lr = _load("shotcheck_anime_deep_learning_train_full_la")  # live-action start at full mode's grid LR
    assert same_lr["config"]["lr"] == im[-1]["lr"] and same_lr["n"]["train_frames"] == im[-1]["train_frames"]
    same_lr_val = same_lr["metrics"]["best_val_macro_f1"]
    return {
        "source": _src("shotcheck_anime_test_summary", "shotcheck_anime_experiment", "anime_label_agreement",
                       "shotcheck_anime_errors", "shotcheck_anime_seed", "anime_dataset_stats",
                       "shotcheck_anime_deep_learning_train_full_la")
                  + ["data/processed/anime/misprediction_notes.csv"],
        "models": [{"key": k, "label": label, "tier": tier} for k, label, tier in ANIME_MODELS],
        "n": summ["n"],
        "data": {"frames": ds["frames"], "franchises": ds["franchises"],
                 "total_frames": sum(ds["frames"].values()), "total_franchises": sum(ds["franchises"].values())},
        "test": {k: {f: rows[k][f] for f in ("macro_f1_5", "accuracy_5", "macro_f1_3", "accuracy_3")}
                 for k, _, _ in ANIME_MODELS},
        "selected": m["selected"],
        "selected_vs_blind": rows[m["selected"]]["blind_macro_f1_5"],
        "human_blind_vs_final": m["reference_blind_vs_final"],
        "forgetting": {"live_action_model": la_test["resnet50_full (live-action)"]["macro_f1_5"],
                       "anime_model": la_test["anime_resnet50_full_la_lr9e-05"]["macro_f1_5"],
                       "n": la_test["anime_resnet50_full_la_lr9e-05"]["n"],
                       "cost": round(la_test["resnet50_full (live-action)"]["macro_f1_5"]
                                     - la_test["anime_resnet50_full_la_lr9e-05"]["macro_f1_5"], 4)},
        "labels": {"kappa_5": agree["metrics"]["kappa_5"], "kappa_3": agree["metrics"]["kappa_3"],
                   "compared": agree["n"]["compared"], "both_kept": agree["n"]["both_kept"],
                   "trust_kappa": agree["trust_kappa"]},
        "seed_spread": seed["spread"],
        "experiment": {"val_frames": _load("shotcheck_anime_experiment")["n"]["val_frames"],
                       "live_action_start": la, "imagenet_start": im,
                       "gap_251": round(la[0]["val_macro_f1"] - im[0]["val_macro_f1"], 4),
                       "same_lr_live_action": same_lr_val,
                       "same_lr_gap": round(same_lr_val - im[-1]["val_macro_f1"], 4)},
        "errors": {"wrong": errs["n"]["wrong"], "frames": errs["n"]["frames"],
                   "written_up": [{"post_id": p, "franchise": by_post[p]["franchise"], "label": by_post[p]["label"],
                                   "pred": by_post[p]["pred"], "classes_apart": by_post[p]["classes_apart"],
                                   "cause": _first_person(notes[p]["cause"]), "mitigation": notes[p]["mitigation"],
                                   "image": f"media/samples/anime_{p}.jpg"} for p in ANIME_ERRORS]},
    }


def story() -> dict:
    r = _load("story_round-one_run")
    scene = r["metrics"]["scenes"][0]
    return {"source": _src("story_round-one_run"), "model": r["model"], "calls": r["n"]["calls"],
            "dollars": r["metrics"]["dollars"], "seconds_in_calls": r["metrics"]["seconds_in_calls"],
            "shots": r["n"]["shots"], "seconds_on_screen": r["metrics"]["shots"]["seconds_on_screen"],
            "scales": r["metrics"]["shots"]["scales"], "words": scene["words"], "valid": scene["valid"],
            "copy_rate_examples": scene["copy_rate_examples"], "copy_rate_corpus": scene["copy_rate_corpus"]}


def reference() -> dict:
    idx, ev, ro = _load("reference_index"), _load("reference_eval_queries"), _load("reference_round-one_queries")
    return {"source": _src("reference_index", "reference_eval_queries", "reference_round-one_queries"),
            "frames": idx["n"]["frames"], "films": idx["n"]["films"],
            "eval": {"shots": ev["n"]["shots"], "exact": ev["metrics"]["fallback"]["exact"],
                     "median_top1_clip": ev["metrics"]["median_top1_clip"]},
            "round_one": {"shots": ro["n"]["shots"], "exact": ro["metrics"]["fallback"]["exact"],
                          "median_top1_clip": ro["metrics"]["median_top1_clip"],
                          "median_candidates": ro["metrics"]["median_candidates"]}}


def animate() -> dict:
    g = _load("animate_grader_check")
    return {"source": _src("animate_grader_check"), "grader_train_clips": g["n"]["train_clips"],
            "grader_test_clips": g["n"]["test_clips"], "grader_test_accuracy": g["metrics"]["test_accuracy"],
            "classes": g["metrics"]["test_confusion"]["labels"]}


STILLS_RUNS = ("film", "retakes", "fixes", "ami", "again")      # the film's rounds of pictures, then the added shots' own run


def film() -> dict:
    """The finished film: how long, how it was made, and what our own graders read in its clips."""
    release, clips, gpu = _load("film_round-one_release"), _load("film_round-one_clips"), _load("shoot_gpu_hours_round-one")
    names = [f"stills_round-one_{r}" for r in STILLS_RUNS] + ["stills_round-one-pickups_film"]
    rounds, both = [_load(n) for n in names], _load("stills_round-one_retakes")["metrics"]["by_strength"]
    m, pictures = clips["metrics"], release["pictures"]
    return {"source": _src("film_round-one_release", "film_round-one_clips", "shoot_gpu_hours_round-one", *names),
            "seconds": release["metrics"]["seconds"], "shots": release["n"]["shots"], "voices": release["config"]["voices"],
            "effects_made": release["n"]["sound_model_effects_made"], "effects_used": release["n"]["sound_model_effects_used"],
            "clips_by_model": release["n"]["clips"] - len(pictures["clip_made_by_code"]),
            "pictures_changed": len(pictures["changed_by_hand_or_code"]),
            "camera_ok": m["camera_ok"], "size_ok": m["size_ok"], "both_ok": m["both_ok"], "clips": m["clips"],
            "moves_ok": m["moves_ok"], "moves_asked": m["moves_asked"], "static_ok": m["static_ok"], "static_asked": m["static_asked"],
            "pictures_drawn": sum(r["n"]["stills"] for r in rounds),
            "pictures_framed": sum(r["metrics"]["seeds_with_framing_match"] for r in rounds),
            "structure_test": {"without": both["none"], "with_half": both["0.5"]},
            "gpu_hours": round(sum(s["seconds"] for s in gpu["sessions"]) / 3600, 2), "gpu_sessions": len(gpu["sessions"]),
            "gpu_dollars": gpu["paid_dollars"]}


def results() -> dict:
    return {"note": "Generated by scripts/research_page.py from data/outputs. Do not edit by hand.",
            "breakdown": breakdown(), "shotcheck": shotcheck(), "anime": anime(), "story": story(),
            "reference": reference(), "animate": animate(), "film": film()}


# --- sample frames ---------------------------------------------------------------------------------

def _save_small(src: Path, dest: Path, crop_tb: float = 0.0) -> dict:
    from PIL import Image
    im = Image.open(src).convert("RGB")
    if crop_tb:
        cut = int(round(im.height * crop_tb))
        im = im.crop((0, cut, im.width, im.height - cut))
    if im.width > SAMPLE_WIDTH:
        im = im.resize((SAMPLE_WIDTH, round(im.height * SAMPLE_WIDTH / im.width)), Image.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, "JPEG", quality=82, optimize=True)
    return {"file": str(dest.relative_to(SITE)), "width": im.width, "height": im.height,
            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest()}


def samples() -> list[dict]:
    """Copy the few frames the page discusses, downscaled, and return the manifest entries."""
    import pandas as pd
    out = []
    owned = "Copyright of its owners. Shown downscaled, for research commentary only."
    for label, path in CLASS_EXAMPLES:
        film = Path(path).name.split("_shot_")[0]
        e = _save_small(RAW / path, SAMPLES / f"class_{label}.jpg")
        out.append({**e, "use": f"shot-size class example ({label}), trailer test split",
                    "source": f"trailerShotScale, {path}", "credit": f"Film trailer, IMDb {film}",
                    "link": f"https://www.imdb.com/title/{film}/", "rights": owned})
    structure = json.loads((PROCESSED / "stills" / "structure" / "round-one" / "structure.json").read_text())
    ref_id = structure["shots"][RETRIEVAL_SHOT]["ref_id"]
    index = pd.read_parquet(PROCESSED / "reference" / "index.parquet").set_index("ref_id")
    row = index.loc[ref_id]
    e = _save_small(RAW / row["path"], SAMPLES / "retrieval_frame.jpg", crop_tb=float(row["crop_tb"]))
    out.append({**e, "use": f"retrieval example: top-1 reference for round-one {RETRIEVAL_SHOT}",
                "source": f"trailerShotScale, {row['path']}", "credit": f"Film trailer, IMDb {row['film']}",
                "link": f"https://www.imdb.com/title/{row['film']}/", "rights": owned})
    for kind in ("pose", "depth"):
        e = _save_small(PROCESSED / "stills" / "structure" / "round-one" / f"{RETRIEVAL_SHOT}_{kind}.png",
                        SAMPLES / f"retrieval_{kind}.jpg")
        out.append({**e, "use": f"retrieval example: {kind} map the still is conditioned on",
                    "source": f"data/processed/stills/structure/round-one/{RETRIEVAL_SHOT}_{kind}.png",
                    "credit": f"Ours, computed from the frame above ({'DWPose' if kind == 'pose' else 'Depth-Anything-V2-Small'})",
                    "link": "", "rights": "Derived from the frame above."})
    for e in _load("shotcheck_errors")["metrics"]["mispredictions"] if SHOW_LIVE_ERROR_FRAMES else []:
        film = e["film"]
        f = _save_small(RAW / e["path"], SAMPLES / f"live_{e['frame']}.jpg")
        out.append({**f, "use": "live-action shotcheck misprediction", "source": f"trailerShotScale, {e['path']}",
                    "credit": f"Film trailer, IMDb {film}", "link": f"https://www.imdb.com/title/{film}/",
                    "rights": owned})
    frames = {r["shot"]: r for r in csv.DictReader((PROCESSED / "anime" / "frames_test.csv").open())}
    for post in ANIME_ERRORS:
        r = frames[post]
        e = _save_small(RAW / r["path"], SAMPLES / f"anime_{post}.jpg")
        out.append({**e, "use": "anime shotcheck misprediction", "source": f"Sakugabooru post {post}, {r['path']}",
                    "credit": f"{r['film'].title()}, via Sakugabooru",
                    "link": f"https://www.sakugabooru.com/post/show/{post}", "rights": owned})
    return out


def build(with_samples: bool = True) -> list[Path]:
    SITE.mkdir(exist_ok=True)
    written = [SITE / "results.json"]
    written[0].write_text(json.dumps(results(), indent=1) + "\n")
    if with_samples:
        manifest = {"rule": "Only these files come from datasets. Each is downscaled to at most "
                            f"{SAMPLE_WIDTH} px wide and credited. Delete this folder to take them all down.",
                    "files": samples()}
        (SAMPLES / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        written.append(SAMPLES / "manifest.json")
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-samples", action="store_true", help="only rebuild results.json")
    args = ap.parse_args()
    for p in build(with_samples=not args.no_samples):
        print(p.relative_to(ROOT))
