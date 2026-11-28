"""Tiny VAE decode for Wan2.2 5B (TAEHV taew2_2). ~0.5 GB instead of ~5 GB, many times faster.
Runs in PyTorch on the Mac GPU (MPS); input/output match decode_causal22 so it is a drop-in."""
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

from .wan22_stats import MEAN, STD

WEIGHTS = {"tiny": "taew2_2.pth", "tiny_super": "taew2_2_super.pth", "tiny21": "taew2_1.pth"}
_CACHE = {}


def _model(kind):
    import torch
    from .taehv import TAEHV
    if kind not in _CACHE:
        wdir = Path(os.environ.get("MAC16_TAE_DIR", Path(__file__).resolve().parents[2] / "weights"))
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        dt = torch.float16 if dev == "mps" else torch.float32
        _CACHE[kind] = (TAEHV(str(wdir / WEIGHTS[kind])).to(dev, dt).eval(), dev, dt)
    return _CACHE[kind]


def decode_tiny(z, kind="tiny"):
    """z: denormalized latents [B, T, H, W, 48] (mx) -> float32 video [B, 1+4*(T-1), 16H, 16W, 3] in [-1, 1]."""
    import torch
    model, dev, dt = _model(kind)
    zn = (np.array(z.astype(mx.float32)) - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    x = torch.from_numpy(zn).permute(0, 1, 4, 2, 3).to(dev, dt)  # NTCHW
    with torch.no_grad():
        out = model.decode_video(x, parallel=False, show_progress_bar=False)  # NTCHW in [0, 1]
    out = out.float().clamp(0, 1).mul(2).sub(1).permute(0, 1, 3, 4, 2).cpu().numpy()
    if dev == "mps":
        torch.mps.empty_cache()
    return mx.array(out)


def decode_tiny21(z):
    """Wan2.1 VAE latents (normalized, as passed to WanVAE.decode) [B, 16, T, H, W]
    -> float32 video [B, 3, 1+4*(T-1), 8H, 8W] in [-1, 1], same layout as WanVAE.decode."""
    import torch
    model, dev, dt = _model("tiny21")
    x = torch.from_numpy(np.array(z.astype(mx.float32))).permute(0, 2, 1, 3, 4).to(dev, dt)  # NTCHW
    with torch.no_grad():
        out = model.decode_video(x, parallel=False, show_progress_bar=False)
    out = out.float().clamp(0, 1).mul(2).sub(1).permute(0, 2, 1, 3, 4).cpu().numpy()
    if dev == "mps":
        torch.mps.empty_cache()
    return mx.array(out)
