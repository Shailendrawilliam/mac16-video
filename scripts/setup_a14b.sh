#!/bin/bash
# Build streaming A14B model dirs from the downloaded GGUFs (+ Lightning LoRA merged).
# Usage: scripts/setup_a14b.sh [bits...]   (default: 8 4)  -> wan22-i2v-a14b-q8/, wan22-i2v-a14b-q4/
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate
SRC=wan22-i2v-a14b-src
for BITS in ${@:-8 4}; do
  OUT=wan22-i2v-a14b-q$BITS
  mkdir -p $OUT
  for E in high low; do
    if [ "$(ls $OUT/${E}_noise_model/block_*.safetensors 2>/dev/null | wc -l)" -eq 40 ] && [ -f $OUT/${E}_noise_model/base.safetensors ]; then
      echo "== $OUT ${E}_noise_model already converted"; continue
    fi
    echo "== $OUT ${E}_noise_model (Q$BITS + Lightning LoRA)"
    python scripts/convert_a14b_gguf.py $SRC/${E}_q8_0.gguf $OUT/${E}_noise_model \
      --lora $SRC/lora_${E}.safetensors --bits $BITS --group 64
  done
  python - "$OUT" "$BITS" <<'PY'
import json, sys
from mlx_video.models.wan_2.config import WanModelConfig
d = WanModelConfig.wan22_i2v_14b().to_dict()
d["quantization"] = {"group_size": 64, "bits": int(sys.argv[2])}
json.dump(d, open(f"{sys.argv[1]}/config.json", "w"), indent=2, ensure_ascii=False)
print("config.json written:", {k: d[k] for k in ("model_type", "dim", "num_layers", "in_dim", "dual_model", "boundary", "vae_z_dim")})
PY
  ln -sfn "$(realpath wan22-5b-q8/t5_encoder.safetensors)" $OUT/t5_encoder.safetensors   # same umt5-xxl
  ln -sfn "$(realpath wan13b-bf16/vae.safetensors)" $OUT/vae.safetensors                 # Wan2.1 VAE (fp32)
  echo "ready: $OUT ($(du -shL $OUT | cut -f1))"
done
