"""Exactness of encode_vae21 vs upstream at a small size. Usage: python scripts/vae21_encode_check.py <vae>"""
import sys
from types import SimpleNamespace
import mlx.core as mx, numpy as np
from mlx_video.models.wan_2.utils import load_vae_encoder
from mac16_video.stages import encode_vae21
from mac16_video.stages import encode_vae21 as _e; _e.FRAME_SPLIT_PIXELS = int(sys.argv[2]) if len(sys.argv) > 2 else 256 * 144
enc = load_vae_encoder(sys.argv[1], SimpleNamespace(vae_z_dim=16))
mx.random.seed(1)
v = mx.concatenate([mx.random.uniform(-1, 1, (3, 1, 512, 288)), mx.random.uniform(-1, 1, (3, 20, 512, 288)) * 0.3], axis=1)[None]
if "--strips-both" in sys.argv:
    from mac16_video.stages.decode_vae import enable_lowmem_convs; enable_lowmem_convs()
a = np.array(enc.encode(v)); encode_vae21.apply(); b = np.array(enc.encode(v))
print(f"rel_rms {np.sqrt(((a-b)**2).mean()/(a**2).mean()):.2e}  latent std {a.std():.2f}")
print(f"CHECK shape {a.shape} max_abs_diff {np.abs(a-b).max():.3e}")
