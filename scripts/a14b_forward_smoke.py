"""One full streamed forward of a converted A14B expert. Usage: python scripts/a14b_forward_smoke.py <model_dir> <expert> <frames>"""
import json, sys, time
from pathlib import Path
import mlx.core as mx, numpy as np
from mlx_video.models.wan_2.config import WanModelConfig
from mac16_video.stages.dit_stream import StreamingWanModel
from mac16_video.core.memory import peak_gb, reset_peak, active_gb
mdir, expert, F = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
cd = json.loads((mdir / "config.json").read_text()) if (mdir / "config.json").exists() else None
cfg = WanModelConfig.wan22_i2v_14b(); q = {"bits": 8 if mdir.name.endswith("q8") else 4, "group_size": 64}
mx.set_cache_limit(int(0.5e9))
m = StreamingWanModel(cfg, mdir / f"{expert}_noise_model", q)
print(f"base resident {active_gb():.2f} GB")
T, H, W = (F - 1) // 4 + 1, 832 // 8, 480 // 8
L = T * (H // 2) * (W // 2)
mx.random.seed(0)
x, y = mx.random.normal((16, T, H, W)), mx.random.normal((20, T, H, W)) * 0.5
ctx = m.embed_text([mx.random.normal((30, 4096)) * 0.1]); kv = m.prepare_cross_kv(ctx)
rcs = m.prepare_rope([(T, H // 2, W // 2)]); mx.eval(x, y, ctx, kv, rcs)
print(f"ready (ctx + 40 cross-kv + rope): {active_gb():.2f} GB")
reset_peak(); t = time.time()
out = m([x], t=mx.array([937.0]), context=ctx, seq_len=L, cross_kv_caches=kv, y=[y], rope_cos_sin=rcs)[0]
mx.eval(out); dt = time.time() - t
o = np.array(out)
print(f"RESULT {mdir.name}/{expert} {F}f L={L}: forward {dt:.1f}s, peak {peak_gb():.2f} GB, out {o.shape} finite={np.isfinite(o).all()} std={o.std():.3f}")
