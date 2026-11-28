"""One DiT forward at a real shape; prints peak + time + diff vs reference.
Usage: python scripts/dit_membench.py <model_dir> <frames> <variant> [ref.npy]
variant: orig | compact | compact+chunk4 | compact+eval | compact+chunk4+eval"""
import json, sys, time
from pathlib import Path
import mlx.core as mx, numpy as np
from mlx_video.models.wan_2.config import WanModelConfig
from mlx_video.models.wan_2.utils import load_wan_model
from mac16_video.stages import dit_lowmem
from mac16_video.core.memory import peak_gb, reset_peak, active_gb

mdir, frames, variant = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
ref = sys.argv[4] if len(sys.argv) > 4 else None
if variant != "orig":
    print(dit_lowmem.apply(compact_e="compact" in variant or "stream" in variant,
                           ffn_chunks=4 if "chunk4" in variant else 0,
                           block_eval="eval" in variant))
cd = json.loads((mdir / "config.json").read_text()); q = cd.pop("quantization", None)
for k in ("patch_size", "vae_stride", "window_size", "sample_guide_scale"):
    if isinstance(cd.get(k), list): cd[k] = tuple(cd[k])
cfg = WanModelConfig(**{k: v for k, v in cd.items() if k in WanModelConfig.__dataclass_fields__})
mx.set_cache_limit(int(0.5e9))
if "stream" in variant:
    from mac16_video.stages.dit_stream import StreamingWanModel
    model = StreamingWanModel(cfg, Path("bench_out/turbo-q4-shards"), q)
else:
    model = load_wan_model(mdir / "model.safetensors", cfg, q)
mx.eval(model.parameters())
T, H, W = (frames - 1) // 4 + 1, 1280 // 16, 704 // 16
L = T * (H // 2) * (W // 2)
mx.random.seed(0)
lat = mx.random.normal((48, T, H, W))
ctx = model.embed_text([mx.random.normal((40, 4096)) * 0.1]) if hasattr(model, "embed_text") else None
kv = model.prepare_cross_kv(ctx)
t = mx.full((1, L), 750.0); t[:, : (H // 2) * (W // 2)] = 0.0
mx.eval(lat, ctx, kv, t)
w = active_gb(); reset_peak(); t0 = time.time()
out = model([lat], t=t, context=ctx, seq_len=L, cross_kv_caches=kv)[0]
mx.eval(out)
dt = time.time() - t0
print(f"RESULT {variant}: frames={frames} L={L} weights={w:.2f}GB forward_peak={peak_gb():.2f}GB "
      f"activations={peak_gb()-w:.2f}GB time={dt:.1f}s")
o = np.array(out)
if ref:
    r = np.load(ref)
    print(f"DIFF vs ref: max_abs={np.abs(o-r).max():.3e} rel_rms={np.sqrt(((o-r)**2).mean()/(r**2).mean()):.3e}")
else:
    np.save(f"bench_out/dit_ref_{frames}.npy", o)
