"""Memory/time of the I2V-A14B conditioning encode (image + zero frames through Wan2.1 VAE encoder).
Usage: python scripts/vae21_encode_bench.py <vae.safetensors> <width> <height> <frames>"""
import sys, time
from types import SimpleNamespace
import mlx.core as mx
from mlx_video.models.wan_2.utils import load_vae_encoder
from mac16_video.core.memory import peak_gb, reset_peak, active_gb
vae_path, W, H, F = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
mx.set_cache_limit(int(0.5e9))
reset_peak()
if "--lowmem" in sys.argv:
    from mac16_video.stages import encode_vae21; encode_vae21.apply()
enc = load_vae_encoder(vae_path, SimpleNamespace(vae_z_dim=16))
print(f"encoder loaded: active {active_gb():.2f} GB")
video = mx.concatenate([mx.random.uniform(-1, 1, (3, 1, H, W)), mx.zeros((3, F - 1, H, W))], axis=1)
t = time.time()
z = enc.encode(video[None]); mx.eval(z)
print(f"RESULT encode {W}x{H} {F}f -> {tuple(z.shape)}  peak {peak_gb():.2f} GB  {time.time()-t:.1f}s")
