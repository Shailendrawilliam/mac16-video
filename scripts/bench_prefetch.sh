#!/bin/bash
# Two-clip pipeline benchmark: sequential vs. T5 prefetch of clip 2 during clip 1's DiT.
# Usage: scripts/bench_prefetch.sh [cooldown_s]   (PRESET=turbo720 default)
# Runs: A (sequential), B (prefetch on CPU), C (prefetch on GPU), A2 (sequential again, thermal drift).
cd "$(dirname "$0")/.."
source .venv/bin/activate
COOL=${1:-120}
OUT=bench_out/prefetch; mkdir -p $OUT
P1="the man looks into the camera, blinks, slowly turns his head and nods, hair moves in the wind"
P2="the man smiles, raises his right hand and waves at the camera, leaves move in the wind"
clip() {  # clip <label> <prompt>
  mac16 --preset ${PRESET:-turbo720} --image bench_out/i2v_input.jpg --seed 42 \
    --output-path $OUT/$1.mp4 "$2" > $OUT/$1.log 2>&1
}
run() {  # run <label> <none|cpu|gpu>
  export MAC16_CACHE=$(mktemp -d)
  local t0=$(python -c 'import time;print(time.time())')
  clip $1_c1 "$P1" &
  local pid=$!
  if [ "$2" != none ]; then
    sleep 20   # let clip 1 finish its own T5/image encode and enter the DiT
    python -m mac16_video.prefetch --device $2 "$P2" > $OUT/$1_prefetch.log 2>&1
  fi
  wait $pid
  clip $1_c2 "$P2"
  local t1=$(python -c 'import time;print(time.time())')
  python - "$1" "$t0" "$t1" <<'EOF'
import re, sys
lab, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
def g(f, k):
    m = re.search(k + r": ([\d.]+)s", open(f).read()); return float(m.group(1)) if m else float("nan")
d = "bench_out/prefetch/"
c1, c2 = d + lab + "_c1.log", d + lab + "_c2.log"
pf = ""
try:
    m = re.search(r"\] (cpu|gpu) ([\d.]+)s", open(d + lab + "_prefetch.log").read()); pf = f" prefetch {m.group(1)} {m.group(2)}s"
except Exception: pass
print(f"{lab}: wall {t1-t0:.1f}s | c1 denoise {g(c1,'Denoising'):.1f} total {g(c1,'Total time'):.1f} | "
      f"c2 T5 {g(c2,'T5 encoding'):.1f} denoise {g(c2,'Denoising'):.1f} total {g(c2,'Total time'):.1f}{pf}")
EOF
  rm -rf "$MAC16_CACHE"
}
run A none;  sleep $COOL
run B cpu;   sleep $COOL
run C gpu;   sleep $COOL
run A2 none
