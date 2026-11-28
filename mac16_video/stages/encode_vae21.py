"""Low-memory Wan2.1 VAE encode (I2V-A14B conditioning: image + zero frames, 81 frames).

mlx-video's WanVAE.encode loops over 1 + 4-frame chunks but never evaluates, so the whole
21-chunk graph is alive at once (25.6 GB at 480x832/81f). Here each chunk's output and the temporal
feature cache are evaluated before the next chunk, with the row-strip convs from decode_vae.
Same ops in the same order: mathematically identical.
"""
import mlx.core as mx
from mlx_video.models.wan_2 import vae as wan_vae

from .decode_vae import _resblock, enable_lowmem_convs

_ORIG = wan_vae.WanVAE.encode
_ORIG_RB = wan_vae.ResidualBlock.__call__
_ORIG_RS = wan_vae.Resample.__call__


FRAME_SPLIT_PIXELS = 416 * 240  # residual blocks at/above this size run one frame at a time


def _rb(self, x, feat_cache=None, feat_idx=None):
    if feat_cache is None:
        return _ORIG_RB(self, x)
    if x.shape[2] == 1 or x.shape[3] * x.shape[4] < FRAME_SPLIT_PIXELS:
        return _resblock(self, x, feat_cache, feat_idx)  # per-op eval, same math
    # Causal convs: feeding frames one by one through the same temporal cache is identical to
    # feeding them together (the decoder relies on the same property). 4x less memory at full res.
    i0, outs = feat_idx[0], []
    for t in range(x.shape[2]):
        feat_idx[0] = i0
        outs.append(_resblock(self, x[:, :, t:t + 1], feat_cache, feat_idx))
    out = mx.concatenate(outs, axis=2)
    mx.eval(out)
    return out


def _rs(self, x, feat_cache=None, feat_idx=None):
    out = _ORIG_RS(self, x, feat_cache=feat_cache, feat_idx=feat_idx)
    mx.eval(out)
    return out


def encode_lowmem(self, x):
    enable_lowmem_convs()
    feat_cache = [None] * self._count_encoder_cache_slots()
    n = 1 + (x.shape[2] - 1) // 4
    outs = []
    wan_vae.ResidualBlock.__call__, wan_vae.Resample.__call__ = _rb, _rs
    try:
        for i in range(n):
            chunk = x[:, :, :1] if i == 0 else x[:, :, 1 + 4 * (i - 1): 1 + 4 * i]
            o = self.encoder(chunk, feat_cache=feat_cache, feat_idx=[0])
            mx.eval(o, *[c for c in feat_cache if c is not None])
            outs.append(o)
            mx.clear_cache()
    finally:
        wan_vae.ResidualBlock.__call__, wan_vae.Resample.__call__ = _ORIG_RB, _ORIG_RS
    mu, _ = mx.split(self.conv1(mx.concatenate(outs, axis=2)), 2, axis=1)
    mean = self.mean.reshape(1, -1, 1, 1, 1)
    inv_std = self.inv_std.reshape(1, -1, 1, 1, 1)
    return (mu - mean) * inv_std


def apply():
    wan_vae.WanVAE.encode = encode_lowmem


def restore():
    wan_vae.WanVAE.encode = _ORIG
