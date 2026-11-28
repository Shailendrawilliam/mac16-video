"""Time + memory of one real A14B block forward at a given clip size (estimates a full step = x40).
Usage: python scripts/a14b_block_bench.py <shard_dir> <bits> <frames> [width height]"""
import sys, time
from pathlib import Path
import mlx.core as mx
from mlx_video.models.wan_2.config import WanModelConfig
from mlx_video.models.wan_2.rope import rope_params, rope_precompute_cos_sin
from mac16_video.stages.dit_stream import StreamingWanModel
from mac16_video.core.memory import peak_gb, reset_peak, active_gb
d, bits, F = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
W, H = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (480, 832)
cfg = WanModelConfig.wan22_i2v_14b()
mx.set_cache_limit(int(0.5e9))
import os
if os.environ.get("CHUNKS"):
    from mac16_video.stages import dit_lowmem; print(dit_lowmem.apply(compact_e=False, ffn_chunks=int(os.environ["CHUNKS"]), block_eval=True))
m = StreamingWanModel.__new__(StreamingWanModel)  # only need load_block
m.full_config, m.n_layers, m.sdir, m.quant = cfg, 40, d, {"bits": bits, "group_size": 64}
T, h, w = (F - 1) // 4 + 1, H // 16, W // 16
L = T * h * w
x = mx.random.normal((1, L, cfg.dim)).astype(mx.float32)
e = mx.random.normal((1, 1, 6, cfg.dim)) * 0.1
ctx = mx.random.normal((1, 512, cfg.dim)).astype(mx.bfloat16)
freqs = mx.concatenate([rope_params(1024, 128 - 4 * (128 // 6)), rope_params(1024, 2 * (128 // 6)), rope_params(1024, 2 * (128 // 6))], axis=1)
rcs = rope_precompute_cos_sin([(T, h, w)], freqs, dtype=mx.bfloat16)
mx.eval(x, e, ctx, rcs)
for i in range(2):
    blk = m.load_block(i)
    kv = blk.cross_attn.prepare_kv(ctx); mx.eval(kv)
    base = active_gb(); reset_peak(); t = time.time()
    y = blk(x, e=e, seq_lens=[L], grid_sizes=[(T, h, w)], freqs=freqs, context=ctx, cross_kv_cache=kv, rope_cos_sin=rcs)
    dt = time.time() - t
    print(f"RESULT block{i} Q{bits} {W}x{H} {F}f L={L}: {dt:.2f}s/block -> ~{dt*40:.0f}s/step, block-forward peak {peak_gb():.2f} GB (resident before {base:.2f} GB)")
    del blk, kv, y
