"""mac16-prefetch: encode prompts into the T5 disk cache ahead of time.

Run it on the CPU while the GPU renders the previous clip, so the next clip
gets a T5 cache hit instead of a ~5 s encode:

  mac16-prefetch --device cpu "prompt for clip 2" "prompt for clip 3"

MLX on Apple Silicon exposes only CPU and GPU devices (no ANE backend), so the
CPU is the only engine that can run beside the GPU DiT without a Core ML port.
"""
import argparse
import json
import os
import time
from pathlib import Path

import mlx.core as mx


def _config(model_dir):
    from mlx_video.models.wan_2.config import WanModelConfig
    d = json.loads((Path(model_dir) / "config.json").read_text())
    d.pop("quantization", None)
    for k in ("patch_size", "vae_stride", "window_size", "sample_guide_scale"):
        if isinstance(d.get(k), list):
            d[k] = tuple(d[k])
    return WanModelConfig(**d)


def prefetch(prompts, model_dir, device="cpu"):
    from transformers import AutoTokenizer
    from mac16_video.stages import encode_text as et
    cfg = _config(model_dir)
    enc = et.load_streaming_t5(Path(model_dir) / "t5_encoder.safetensors", cfg)
    tok = AutoTokenizer.from_pretrained("google/umt5-xxl")
    mx.set_default_device(mx.cpu if device == "cpu" else mx.gpu)
    for p in prompts:
        t = time.time()
        et.encode_text(enc, tok, p, cfg.text_len)
        print(f"[mac16-prefetch] {device} {time.time() - t:.1f}s: {p[:60]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("prompts", nargs="+")
    ap.add_argument("--model-dir", default=os.environ.get("MAC16_TURBO_MODEL", "./wan22-5b-turbo-q8"))
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    a = ap.parse_args()
    prefetch(a.prompts, a.model_dir, a.device)


if __name__ == "__main__":
    main()
