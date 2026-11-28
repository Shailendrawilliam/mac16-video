"""--cool benchmark: wall time vs. temperature/power for several per-block pauses.

  .venv/bin/python scripts/bench_cool.py [ms ...]     (default: 0 15 150 500)

Each run starts after the GPU has cooled below START_C (max 10 min wait), renders turbo720 81f seed 42,
and samples macmon (sudoless) every second. Logs: bench_out/cool/.
"""
import json
import os
import re
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

START_C = 45.0
OUT = Path("bench_out/cool")
IMG = "bench_out/i2v_input.jpg"
PROMPT = "the man looks into the camera, blinks, slowly turns his head and nods, hair moves in the wind"


def sample():
    line = subprocess.run(["macmon", "pipe", "-s", "1", "-i", "300"], capture_output=True, text=True).stdout
    return json.loads(line.splitlines()[0])


def cool_down():
    t = time.time()
    while time.time() - t < 600:
        g = sample()["temp"]["gpu_temp_avg"]
        if g < START_C:
            return g, time.time() - t
        time.sleep(10)
    return g, time.time() - t


def run(ms):
    start_temp, waited = cool_down()
    mon = subprocess.Popen(["macmon", "pipe", "-i", "1000"], stdout=open(OUT / f"cool_{os.environ.get('BENCH_TAG', '')}{ms}.jsonl", "w"))
    env = dict(os.environ, MAC16_COOL_MS=str(ms))
    t = time.time()
    log = subprocess.run(["mac16", "--preset", "turbo720", "--image", IMG, "--seed", "42", "--num-frames", "81",
                          "--output-path", str(OUT / f"cool_{os.environ.get('BENCH_TAG', '')}{ms}.mp4"), PROMPT],
                         env=env, capture_output=True, text=True)
    wall = time.time() - t
    mon.terminate(); mon.wait()
    (OUT / f"cool_{os.environ.get('BENCH_TAG', '')}{ms}.log").write_text(log.stdout + log.stderr)
    s = [json.loads(l) for l in open(OUT / f"cool_{os.environ.get('BENCH_TAG', '')}{ms}.jsonl") if l.strip()]
    gt = [x["temp"]["gpu_temp_avg"] for x in s]
    ct = [x["temp"]["cpu_temp_avg"] for x in s]
    gp = [x["gpu_power"] for x in s]
    gf = [x["gpu_freq_mhz"] for x in s if x["gpu_active_ratio"] > 0.5]
    den = re.search(r"Denoising: ([\d.]+)s", log.stdout + log.stderr)
    return {"ms": ms, "wall_s": round(wall, 1), "denoise_s": float(den.group(1)) if den else None,
            "start_gpu_c": round(start_temp, 1), "cooldown_wait_s": round(waited),
            "gpu_c_mean": round(st.mean(gt), 1), "gpu_c_max": round(max(gt), 1),
            "cpu_c_max": round(max(ct), 1), "gpu_w_mean": round(st.mean(gp), 2),
            "gpu_mhz_busy": round(st.mean(gf)) if gf else None,
            "energy_wh": round(sum(gp) / 3600, 2), "ok": log.returncode == 0}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for ms in [int(a) for a in sys.argv[1:]] or [0, 15, 150, 500]:
        r = run(ms)
        res.append(r)
        print(json.dumps(r), flush=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
