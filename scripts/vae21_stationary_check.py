"""Does the I2V encode (image + zero frames) become exactly constant after K latent frames?"""
import sys
from types import SimpleNamespace
import mlx.core as mx, numpy as np
from mlx_video.models.wan_2.utils import load_vae_encoder
from mac16_video.stages import encode_vae21
encode_vae21.apply()
enc = load_vae_encoder(sys.argv[1], SimpleNamespace(vae_z_dim=16))
for H, W in ((256, 192), (416, 240)):
    mx.random.seed(2)
    v = mx.concatenate([mx.random.uniform(-1, 1, (3, 1, H, W)), mx.zeros((3, 80, H, W))], axis=1)[None]
    z = np.array(enc.encode(v))[0]  # [16, 21, h, w]
    d = [float(np.abs(z[:, k] - z[:, k - 1]).max()) for k in range(1, z.shape[1])]
    print(f"{W}x{H}: max|z[k]-z[k-1]| for k=1..20:", " ".join(f"{x:.1e}" for x in d))
