"""
Runs inside the music venv (ACE-Step pins its own transformers), so it imports nothing from the project.

  <env_music>/bin/python music_runner.py <music_job.json>

Writes score_seed<n>.wav per seed and music_cues.json next to them.
"""

import json
import sys
import time
from pathlib import Path


def main(job_path: str) -> None:
    from acestep.pipeline_ace_step import ACEStepPipeline

    job = json.loads(Path(job_path).read_text())
    out = Path(job["out_dir"])
    t0 = time.time()
    # One T4 holds the 8.3 GB of bf16 weights. offload keeps only the part in use on the card (the model's own option).
    pipe = ACEStepPipeline(checkpoint_dir=job["weights"], dtype="bfloat16", torch_compile=False,
                           cpu_offload=job.get("offload", False))
    load_s = time.time() - t0
    brief, cues = job["brief"], []
    for seed in job["seeds"]:
        path = out / f"score_seed{seed}.wav"
        t = time.time()
        pipe(format="wav", audio_duration=brief["audio_duration"], prompt=brief["prompt"], lyrics=brief["lyrics"],
             infer_step=job["steps"], guidance_scale=job["guidance_scale"], manual_seeds=[seed], save_path=str(path))
        if not path.exists():       # older pipeline builds treat save_path as a folder and add a timestamped name
            made = sorted(out.glob("output_*.wav"), key=lambda f: f.stat().st_mtime)
            if not made:
                raise RuntimeError(f"ACE-Step wrote no audio for seed {seed}")
            made[-1].replace(path)
        cues.append({"seed": seed, "file": path.name, "seconds_to_make": round(time.time() - t, 1),
                     "audio_duration": brief["audio_duration"], "prompt": brief["prompt"]})
        print(f"music seed {seed}: {cues[-1]['seconds_to_make']} s", flush=True)
    (out / "music_cues.json").write_text(json.dumps({"load_s": round(load_s, 1), "cues": cues}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
