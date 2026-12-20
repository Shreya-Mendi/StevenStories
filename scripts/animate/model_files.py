"""
Which files each video model needs, and how big they are, from Hugging Face metadata only.

A diffusers repo can hold more than one pipeline needs: Lightricks/LTX-2.5-Diffusers ships two
transformers (the distilled one in transformer/ and the full one in transformer_full/), a prompt
enhancer, a latent upsampler and a stage 2 LoRA, and its transformer/ and connectors/ folders each
hold two shard sets of the same weights (listed by the Hugging Face API on 2026-12-19). A plain
from_pretrained or snapshot_download would fetch all of it (~174 GB). So the download is narrowed to
the folders the pipeline loads, and inside a folder with a `*.safetensors.index.json` to the shards
that index names.

needed_files() never downloads weights. It reads the repo's file list (sizes included) and, when a
folder has a shard index, that small JSON file. On the Mac the LTX-2.5 index files answer 403 until
the gate on its card is accepted, so for that repo the report lists both shard sets as candidates
and the size range they give. On Colab, with the gate accepted, the same call gives the exact list,
and download_needed() fetches exactly those files.

    python -m scripts.animate.model_files      ->  data/outputs/animate_model_files.json
"""

import fnmatch
import json
import time
from collections import defaultdict
from pathlib import PurePosixPath

GB = 1e9
CONFIG_SUFFIXES = (".json", ".txt", ".model", ".jinja", ".tiktoken")


def _folder(path: str) -> str:
    parts = PurePosixPath(path).parts
    return parts[0] if len(parts) > 1 else ""


def repo_files(repo_id: str, api=None) -> tuple[dict[str, int], dict]:
    """{path: size in bytes} for every file in the repo, plus repo facts (sha, license, gated)."""
    from huggingface_hub import HfApi

    api = api or HfApi()
    info = api.model_info(repo_id, files_metadata=True)
    card = info.card_data.to_dict() if hasattr(info.card_data, "to_dict") else dict(info.card_data or {})
    facts = {"sha": info.sha, "gated": info.gated, "license": card.get("license"),
             "license_name": card.get("license_name"),
             "last_modified": str(info.last_modified) if info.last_modified else None}
    return {s.rfilename: int(s.size or 0) for s in info.siblings}, facts


def fetch_json(repo_id: str, path: str, token=None) -> dict | None:
    """A small JSON file from the repo, or None if it cannot be read (403 on a gate not accepted)."""
    import requests
    from huggingface_hub import get_token, hf_hub_url

    token = token if token is not None else get_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    r = requests.get(hf_hub_url(repo_id, path), headers=headers, timeout=60)
    if r.status_code != 200:
        return None
    return r.json()


def needed_files(repo_id: str, folders, *, api=None, read_json=fetch_json, files=None) -> dict:
    """The files a pipeline needs from `folders`, with sizes.

    Returns {"files": [...], "bytes": n, "unresolved": {folder: [candidate shard sets]}}. A folder
    whose shard index could not be read and that holds more than one shard set is "unresolved":
    every candidate set is listed, and "bytes" counts the largest so it is an upper bound.
    """
    if files is None:
        files, _ = repo_files(repo_id, api)
    keep, unresolved, total = [], {}, 0
    for folder in folders:
        inside = {p: s for p, s in files.items() if _folder(p) == folder}
        if not inside:
            raise FileNotFoundError(f"{repo_id} has no folder {folder!r}")
        configs = [p for p in inside if p.endswith(CONFIG_SUFFIXES)]
        weights = [p for p in inside if p.endswith(".safetensors")]
        index = next((p for p in configs if p.endswith(".safetensors.index.json")), None)
        sets = _shard_sets(weights)
        if index is not None:
            data = read_json(repo_id, index)
            if data is not None:
                names = sorted({f"{folder}/{v}" for v in data["weight_map"].values()})
                missing = [n for n in names if n not in inside]
                if missing:
                    raise FileNotFoundError(f"{index} names files the repo does not have: {missing}")
                sets = {"from_index": names}
            elif len(sets) > 1:
                unresolved[folder] = {k: {"files": v, "bytes": sum(inside[f] for f in v)}
                                      for k, v in sets.items()}
        chosen = max(sets.values(), key=lambda v: sum(inside[f] for f in v)) if sets else []
        picked = sorted(configs) + sorted(chosen)
        keep += picked
        total += sum(inside[p] for p in picked)
    return {"files": keep, "bytes": total, "unresolved": unresolved}


def _shard_sets(weights: list[str]) -> dict[str, list[str]]:
    """Group safetensors files into sets: 'model-00001-of-00004' style shards by their count."""
    sets = defaultdict(list)
    for w in weights:
        name = PurePosixPath(w).name
        if "-of-" in name:
            count = name.split("-of-")[-1].split(".")[0]
            sets[f"{name.split('-0')[0]}-of-{count}"].append(w)
        else:
            sets[name].append(w)
    return {k: sorted(v) for k, v in sets.items()}


def folder_sizes(files: dict[str, int]) -> dict[str, float]:
    out = defaultdict(int)
    for p, s in files.items():
        out[_folder(p) or "(root)"] += s
    return {k: round(v / GB, 3) for k, v in sorted(out.items())}


def download_needed(repo_id: str, folders, local_dir: str, *, token=None, extra=()) -> str:
    """Fetch exactly the needed files (plus model_index.json and anything in extra) into local_dir.

    Colab only: this downloads weights.
    """
    from huggingface_hub import snapshot_download

    need = needed_files(repo_id, folders, read_json=lambda r, p: fetch_json(r, p, token))
    if need["unresolved"]:
        raise PermissionError(f"{repo_id}: shard index unreadable for {list(need['unresolved'])}; "
                              "accept the license gate on the model card with this token's account")
    patterns = ["model_index.json", *need["files"], *extra]
    return snapshot_download(repo_id, local_dir=local_dir, allow_patterns=patterns, token=token)


def matches_any(path: str, patterns) -> bool:
    return any(fnmatch.fnmatch(path, p) for p in patterns)


def report(models=None, api=None, read_json=fetch_json) -> dict:
    """Metadata report for every model in the lineup: files, sizes, license, fit notes."""
    from scripts.animate.models import LINEUP, VIDEO_MODELS

    out = {}
    for key in models or LINEUP:
        spec = VIDEO_MODELS[key]
        files, facts = repo_files(spec.repo_id, api)
        need = needed_files(spec.repo_id, spec.folders, files=files, read_json=read_json)
        sizes = folder_sizes(files)
        out[key] = {
            "repo_id": spec.repo_id, **facts,
            "repo_gb": round(sum(files.values()) / GB, 3), "folder_gb": sizes,
            "needed_folders": list(spec.folders), "needed_gb": round(need["bytes"] / GB, 3),
            "needed_files": need["files"],
            "unresolved_shard_sets": {f: {k: round(v["bytes"] / GB, 3) for k, v in sets.items()}
                                      for f, sets in need["unresolved"].items()},
        }
    return out


def main():
    from src.almighty import runlog

    t0 = time.time()
    rep = report()
    path = runlog.save_results(
        "animate_model_files", stage="animate", model="hf_api_metadata", split="none",
        n={"models": len(rep)}, metrics={k: {"needed_gb": v["needed_gb"], "repo_gb": v["repo_gb"]}
                                         for k, v in rep.items()},
        code_files=["scripts/animate/model_files.py", "scripts/animate/models.py"],
        config={"source": "huggingface_hub HfApi.model_info(files_metadata=True) + shard index JSON"},
        seconds=time.time() - t0, extra={"models": rep})
    print(json.dumps({k: {"needed_gb": v["needed_gb"], "repo_gb": v["repo_gb"],
                          "unresolved": v["unresolved_shard_sets"]} for k, v in rep.items()}, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
