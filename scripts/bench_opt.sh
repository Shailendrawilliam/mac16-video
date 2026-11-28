#!/bin/bash
# Usage: scripts/bench_opt.sh <label> [extra mac16 flags...]   (env vars pass through, e.g. MAC16_VAE=tiny)
# Fixed test (PRESET=turbo720 default; PRESET=a14b etc.): 704x1280, 41 frames, 4 steps, seed 42, cold T5 cache. Log -> bench_out/opt_<label>.log
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate
LABEL=$1; shift
LOG=bench_out/opt_${LABEL}.log
export MAC16_CACHE=$(mktemp -d)   # cold T5 cache so T5 peak is measured
/usr/bin/time -l mac16 --preset ${PRESET:-turbo720} --image bench_out/i2v_input.jpg --seed 42 \
  --output-path bench_out/opt_${LABEL}.mp4 "$@" \
  "the man looks into the camera, blinks, slowly turns his head and nods, hair moves in the wind" 2>&1 | tee "$LOG"
rm -rf "$MAC16_CACHE"
echo "== summary $LABEL =="
grep -E "\[mac16\]|Denoising:|VAE decode:|Total time:|peak memory footprint" "$LOG" | grep -v "it/s"
