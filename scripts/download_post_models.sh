#!/bin/bash
# Post-processing models for --interpolate / --upscale / mac16-post (MLX). Resumable downloads.
#   RIFE 4.25 (mlx-community/RIFE-4.25, MIT, from official Practical-RIFE)          ~23 MB
#   Real-ESRGAN general-x4v3 (mlx-community/Real-ESRGAN-general-x4v3, BSD-3)        ~2.4 MB
set -e
cd "$(dirname "$0")/../weights"
mkdir -p rife-4.25 esrgan-general-x4v3
for f in config.json model.safetensors; do
  curl -L -C - -o rife-4.25/$f https://huggingface.co/mlx-community/RIFE-4.25/resolve/main/$f
  curl -L -C - -o esrgan-general-x4v3/$f https://huggingface.co/mlx-community/Real-ESRGAN-general-x4v3/resolve/main/$f
done
curl -L -C - -o esrgan-general-x4v3/model_wdn.safetensors \
  https://huggingface.co/mlx-community/Real-ESRGAN-general-x4v3/resolve/main/model_wdn.safetensors
ls -la rife-4.25 esrgan-general-x4v3
