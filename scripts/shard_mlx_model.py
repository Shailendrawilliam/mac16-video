"""Split an MLX Wan model.safetensors into the streaming layout (base + one file per block).
Usage: python scripts/shard_mlx_model.py <model.safetensors> <out_dir>
Used to test dit_stream against the regular loader on the 5B model."""
import re
import sys
from pathlib import Path

import mlx.core as mx

src, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
w = mx.load(src)  # lazy
blocks, base = {}, {}
for k in w:
    m = re.match(r"blocks\.(\d+)\.(.+)", k)
    if m:
        blocks.setdefault(int(m.group(1)), {})[m.group(2)] = k
    else:
        base[k] = w[k]
mx.save_safetensors(str(out / "base.safetensors"), base)
for i, keys in sorted(blocks.items()):
    mx.save_safetensors(str(out / f"block_{i:02d}.safetensors"), {s: w[k] for s, k in keys.items()})
print(f"{len(blocks)} blocks + base -> {out}")
