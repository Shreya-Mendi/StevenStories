"""
Runs inside .venv-voice (Chatterbox pins torch 2.6.0), so it imports nothing from the project.

  .venv-voice/bin/python expressive_voice_runner.py <job.json>

The job lists lines (text, reference sample, output path, seed, exaggeration, cfg_weight). The model
loads once; each line is seeded on its own so a line sounds the same however many others are made
with it. Writes <job>.result.json next to the job.
"""

import json
import sys
import time
from pathlib import Path

import torch
import torchaudio
from chatterbox.tts import ChatterboxTTS


def main(job_path: str) -> None:
    job_file = Path(job_path)
    job = json.loads(job_file.read_text())
    device = job.get("device", "auto")
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.time()
    model = ChatterboxTTS.from_pretrained(device=device)
    load_s = time.time() - t0
    done = []
    for item in job["lines"]:
        torch.manual_seed(int(item["seed"]))
        t = time.time()
        wav = model.generate(item["text"], audio_prompt_path=item["sample"], exaggeration=float(item["exaggeration"]),
                             cfg_weight=float(item["cfg_weight"]))
        out = Path(item["out"])
        tmp = out.with_name(out.stem + ".partial.wav")
        torchaudio.save(str(tmp), wav, model.sr)
        tmp.replace(out)
        done.append({"out": out.name, "spoken_s": round(wav.shape[-1] / model.sr, 2), "gen_s": round(time.time() - t, 1)})
        print(f"{out.name}: {done[-1]['spoken_s']} s in {done[-1]['gen_s']} s", flush=True)
    result = job_file.with_name(job_file.stem + ".result.json")
    result.write_text(json.dumps({"device": device, "load_s": round(load_s, 1), "sample_rate": model.sr,
                                  "lines": done}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
