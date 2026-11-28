#!/bin/bash
# Resumable downloads for Wan2.2 I2V-A14B (Q8_0 GGUF experts + Lightning 4-step LoRA + taew2_1).
cd "$(dirname "$0")/../wan22-i2v-a14b-src"
HF=https://huggingface.co
get() {  # url out
  for i in 1 2 3 4 5 6 7 8; do
    curl -fL -C - --retry 5 --retry-delay 10 -o "$2" "$1" && { echo "OK $2"; return 0; }
    echo "retry $i for $2"; sleep 15
  done
  echo "FAILED $2"; return 1
}
get $HF/lightx2v/Wan2.2-Lightning/resolve/main/Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors lora_high.safetensors
get $HF/lightx2v/Wan2.2-Lightning/resolve/main/Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors lora_low.safetensors
get https://github.com/madebyollin/taehv/raw/main/taew2_1.pth ../weights/taew2_1.pth
get $HF/QuantStack/Wan2.2-I2V-A14B-GGUF/resolve/main/HighNoise/Wan2.2-I2V-A14B-HighNoise-Q8_0.gguf high_q8_0.gguf
get $HF/QuantStack/Wan2.2-I2V-A14B-GGUF/resolve/main/LowNoise/Wan2.2-I2V-A14B-LowNoise-Q8_0.gguf low_q8_0.gguf
echo ALL_DONE
