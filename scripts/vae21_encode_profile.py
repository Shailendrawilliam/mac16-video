"""Per-layer peak memory of one 4-frame Wan2.1 encoder chunk at 480x832 (after the first 1-frame chunk)."""
import sys
from types import SimpleNamespace
import mlx.core as mx
from mlx_video.models.wan_2 import vae as V
from mlx_video.models.wan_2.utils import load_vae_encoder
from mac16_video.stages import encode_vae21
from mac16_video.core.memory import peak_gb, reset_peak, active_gb
mx.set_cache_limit(int(0.5e9))
enc = load_vae_encoder(sys.argv[1], SimpleNamespace(vae_z_dim=16))
encode_vae21.apply()
H, W = 832, 480
for name in ("ResidualBlock", "Resample", "AttentionBlock"):
    cls = getattr(V, name, None)
    if cls is None: continue
    orig = cls.__call__ if name != "ResidualBlock" else encode_vae21._rb
    def wrap(self, *a, _o=orig, _n=name, **k):
        reset_peak(); before = active_gb()
        out = _o(self, *a, **k); mx.eval(out)
        x = a[0]
        print(f"  {_n:15s} in {tuple(x.shape)} {x.dtype} -> peak {peak_gb():.2f} GB (active before {before:.2f})")
        return out
    setattr(cls, "__call__", wrap)
# patch so encode_lowmem's swap uses our wrappers
encode_vae21._ORIG_RS = V.Resample.__call__
_rbw = V.ResidualBlock.__call__
encode_vae21._rb = _rbw
v = mx.concatenate([mx.random.uniform(-1, 1, (3, 1, H, W)), mx.zeros((3, 4, H, W))], axis=1)[None]
reset_peak(); z = enc.encode(v); mx.eval(z); print("total peak", f"{peak_gb():.2f}")
