"""RIFE 4.25 frame interpolation in MLX (NHWC).

Architecture: Practical-RIFE IFNet_HDv3 v4.25 (MIT, (c) hzwer): five coarse-to-fine IFBlocks
(c = 192/128/96/64/32 at scales 16/8/4/2/1), a 4-channel feature head, backward warping with
bilinear grid sampling (border padding, align_corners=True), bilinear resizes with align_corners=False.
Weights: mlx-community/RIFE-4.25 (official 4.25 flownet.pkl converted to MLX, fp32, MIT),
in weights/rife-4.25/model.safetensors.
"""
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "rife-4.25" / "model.safetensors"


def _lrelu(x):
    return nn.leaky_relu(x, 0.2)


def _resize_axis(x, axis, out):
    """Bilinear resize of one axis, align_corners=False, edge clamp (torch F.interpolate semantics)."""
    n = x.shape[axis]
    if n == out:
        return x
    src = (mx.arange(out, dtype=mx.float32) + 0.5) * (n / out) - 0.5
    i0 = mx.floor(src)
    w1 = src - i0
    i0c = mx.clip(i0, 0, n - 1).astype(mx.int32)
    i1c = mx.clip(i0 + 1, 0, n - 1).astype(mx.int32)
    shape = [1] * x.ndim
    shape[axis] = out
    w1 = w1.reshape(shape)
    return mx.take(x, i0c, axis=axis) * (1 - w1) + mx.take(x, i1c, axis=axis) * w1


def resize(x, scale):
    _, h, w, _ = x.shape
    return _resize_axis(_resize_axis(x, 1, int(round(h * scale))), 2, int(round(w * scale)))


def warp(img, flow):
    """Backward warp img [N,H,W,C] by pixel flow [N,H,W,2] (x, y); bilinear, border clamp."""
    n, h, w, c = img.shape
    xs = mx.arange(w, dtype=mx.float32)[None, None, :] + flow[..., 0]
    ys = mx.arange(h, dtype=mx.float32)[None, :, None] + flow[..., 1]
    x0, y0 = mx.floor(xs), mx.floor(ys)
    wx, wy = (xs - x0)[..., None], (ys - y0)[..., None]
    flat = img.reshape(n, h * w, c)

    def at(yy, xx):
        yy = mx.clip(yy, 0, h - 1).astype(mx.int32)
        xx = mx.clip(xx, 0, w - 1).astype(mx.int32)
        idx = (yy * w + xx).reshape(n, h * w, 1)
        return mx.take_along_axis(flat, mx.broadcast_to(idx, (n, h * w, c)), axis=1).reshape(n, h, w, c)

    top = at(y0, x0) * (1 - wx) + at(y0, x0 + 1) * wx
    bot = at(y0 + 1, x0) * (1 - wx) + at(y0 + 1, x0 + 1) * wx
    return top * (1 - wy) + bot * wy


def _pixel_shuffle(x, r):
    n, h, w, cr = x.shape
    c = cr // (r * r)
    x = x.reshape(n, h, w, c, r, r).transpose(0, 1, 4, 2, 5, 3)
    return x.reshape(n, h * r, w * r, c)


class _Conv(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(i, o, 3, stride=stride, padding=1)

    def __call__(self, x):
        return _lrelu(self.conv(x))


class _ResConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)
        self.beta = mx.ones((1, 1, 1, c))

    def __call__(self, x):
        return _lrelu(self.conv(x) * self.beta + x)


class _Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, stride=2, padding=1)
        self.cnn1 = nn.Conv2d(16, 16, 3, padding=1)
        self.cnn2 = nn.Conv2d(16, 16, 3, padding=1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, stride=2, padding=1)

    def __call__(self, x):
        return self.cnn3(_lrelu(self.cnn2(_lrelu(self.cnn1(_lrelu(self.cnn0(x)))))))


class _IFBlock(nn.Module):
    def __init__(self, cin, c):
        super().__init__()
        self.conv0 = [_Conv(cin, c // 2, 2), _Conv(c // 2, c, 2)]
        self.convblock = [_ResConv(c) for _ in range(8)]
        self.lastconv = nn.ConvTranspose2d(c, 52, 4, stride=2, padding=1)

    def __call__(self, x, flow, scale):
        x = resize(x, 1 / scale)
        if flow is not None:
            x = mx.concatenate([x, resize(flow, 1 / scale) / scale], axis=-1)
        f = self.conv0[1](self.conv0[0](x))
        for b in self.convblock:
            f = b(f)
        t = resize(_pixel_shuffle(self.lastconv(f), 2), scale)
        return t[..., :4] * scale, t[..., 4:5], t[..., 5:]


class IFNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.block0 = _IFBlock(15, 192)
        self.block1 = _IFBlock(28, 128)
        self.block2 = _IFBlock(28, 96)
        self.block3 = _IFBlock(28, 64)
        self.block4 = _IFBlock(28, 32)
        self.encode = _Head()

    def __call__(self, img0, img1, t=0.5, scales=(16, 8, 4, 2, 1)):
        """img0, img1: [N,H,W,3] float in [0,1], H and W multiples of 64. Returns the frame at time t."""
        n, h, w, _ = img0.shape
        ts = mx.full((n, h, w, 1), t, dtype=img0.dtype)
        f0, f1 = self.encode(img0), self.encode(img1)
        blocks = [self.block0, self.block1, self.block2, self.block3, self.block4]
        flow = mask = feat = None
        w0, w1 = img0, img1
        for blk, s in zip(blocks, scales):
            if flow is None:
                flow, mask, feat = blk(mx.concatenate([img0, img1, f0, f1, ts], axis=-1), None, s)
            else:
                x = mx.concatenate([w0, w1, warp(f0, flow[..., :2]), warp(f1, flow[..., 2:4]), ts, mask, feat], axis=-1)
                d, mask, feat = blk(x, flow, s)
                flow = flow + d
            w0, w1 = warp(img0, flow[..., :2]), warp(img1, flow[..., 2:4])
        m = mx.sigmoid(mask)
        return w0 * m + w1 * (1 - m)


_MODEL = None


def load():
    global _MODEL
    if _MODEL is None:
        if not WEIGHTS.exists():
            raise SystemExit(f"[mac16] missing {WEIGHTS}: run scripts/download_post_models.sh")
        m = IFNet()
        m.load_weights(str(WEIGHTS))  # strict: every key and shape must match
        m.eval()
        _MODEL = m
    return _MODEL


def _pad64(x):
    _, h, w, _ = x.shape
    ph, pw = (-h) % 64, (-w) % 64
    if ph or pw:
        x = mx.pad(x, [(0, 0), (0, ph), (0, pw), (0, 0)], mode="edge")
    return x


def interpolate(frames, factor=2):
    """frames: [T,H,W,3] uint8 -> [(T-1)*factor+1, H, W, 3] uint8 (factor-1 RIFE frames between each pair)."""
    model = load()
    t_, h, w, _ = frames.shape
    out = [frames[0]]
    prev = _pad64(mx.array(frames[0:1]).astype(mx.float32) / 255)
    for i in range(1, t_):
        cur = _pad64(mx.array(frames[i:i + 1]).astype(mx.float32) / 255)
        for k in range(1, factor):
            mid = model(prev, cur, k / factor)[:, :h, :w]
            mid = (mx.clip(mid, 0, 1) * 255 + 0.5).astype(mx.uint8)
            mx.eval(mid)
            out.append(np.array(mid[0]))
        out.append(frames[i])
        prev = cur
    return np.stack(out)
