#!/bin/bash
# Post-processing models for --interpolate / mac16-post (MLX). Resumable downloads.
#   RIFE 4.25 (mlx-community/RIFE-4.25, MIT, from official Practical-RIFE)          ~23 MB
set -e
cd "$(dirname "$0")/../weights"
mkdir -p rife-4.25
for f in config.json model.safetensors; do
  curl -L -C - -o rife-4.25/$f https://huggingface.co/mlx-community/RIFE-4.25/resolve/main/$f
done
ls -la rife-4.25
