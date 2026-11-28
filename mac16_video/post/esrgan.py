"""Real-ESRGAN realesr-general-x4v3 (SRVGGNetCompact, x4) in MLX (NHWC).

Architecture: xinntao/Real-ESRGAN SRVGGNetCompact (BSD-3): conv(3->64) + PReLU, 32 x [conv(64->64) + PReLU],
conv(64->48), pixel shuffle x4, plus the nearest-upsampled input as residual.
Weights: mlx-community/Real-ESRGAN-general-x4v3 (official release converted to MLX fp16, BSD-3),
in weights/esrgan-general-x4v3/model.safetensors (+ model_wdn.safetensors, "without denoise").
Denoise strength (MAC16_UPSCALE_DENOISE, default 0.2; upstream uses 0.5): weights = s * x4v3 + (1 - s) * wdn.
1.0 smooths skin to a waxy look; lower keeps more texture and noise.
"""
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "esrgan-general-x4v3" / "model.safetensors"
WEIGHTS_WDN = WEIGHTS.with_name("model_wdn.safetensors")


class _PReLU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = mx.full((c,), 0.25)

    def __call__(self, x):
        return mx.maximum(x, 0) + self.weight * mx.minimum(x, 0)


class SRVGGNetCompact(nn.Module):
    def __init__(self, num_feat=64, num_conv=32, scale=4):
        super().__init__()
        self.scale = scale
        body = [nn.Conv2d(3, num_feat, 3, padding=1), _PReLU(num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, padding=1), _PReLU(num_feat)]
        body.append(nn.Conv2d(num_feat, 3 * scale * scale, 3, padding=1))
        self.body = body

    def __call__(self, x):
        y = x
        for layer in self.body:
            y = layer(y)
        n, h, w, _ = y.shape
        r = self.scale
        y = y.reshape(n, h, w, 3, r, r).transpose(0, 1, 4, 2, 5, 3).reshape(n, h * r, w * r, 3)
        base = mx.repeat(mx.repeat(x, r, axis=1), r, axis=2)  # nearest x4
        return y + base


_MODELS = {}


def load(denoise=None):
    import os
    s = float(os.environ.get("MAC16_UPSCALE_DENOISE", "0.2")) if denoise is None else denoise
    if s not in _MODELS:
        for f in (WEIGHTS, WEIGHTS_WDN):
            if not f.exists():
                raise SystemExit(f"[mac16] missing {f}: run scripts/download_post_models.sh")
        a = mx.load(str(WEIGHTS))
        if s < 1:
            b = mx.load(str(WEIGHTS_WDN))
            a = {k: (s * a[k].astype(mx.float32) + (1 - s) * b[k].astype(mx.float32)).astype(mx.float16) for k in a}
        m = SRVGGNetCompact()
        m.load_weights(list(a.items()))  # strict
        m.set_dtype(mx.float16)
        m.eval()
        _MODELS[s] = m
    return _MODELS[s]


def upscale(frames, size, denoise=None):
    """frames: [T,H,W,3] uint8 -> [T, h2, w2, 3] uint8 at size=(w2, h2): x4 ESRGAN, then area downscale."""
    import cv2
    model = load(denoise)
    w2, h2 = size
    out = []
    for f in frames:
        x = mx.array(f[None]).astype(mx.float16) / 255
        y = mx.clip(model(x), 0, 1)
        y = (y.astype(mx.float32) * 255 + 0.5).astype(mx.uint8)
        mx.eval(y)
        big = np.array(y[0])
        out.append(cv2.resize(big, (w2, h2), interpolation=cv2.INTER_AREA))
    return np.stack(out)
