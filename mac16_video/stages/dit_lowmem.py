"""Low-memory Wan2.2 DiT forward (MLX). Same math as mlx-video, fewer giant temporaries.

TI2V-5B gives every token its own timestep, so mlx-video builds a float32 modulation tensor
[1, L, 6, dim] (1.36 GB at 704x1280/81f) once per forward plus another copy inside each block.
It only holds a few distinct values (first-frame tokens t=0, the rest t=step), so:

  compact_e   run the time embedding on the distinct timesteps only and apply modulation per
              contiguous token run (broadcast [1, 1, dim]). Elementwise math is identical.
  ffn_chunks  run each block's FFN over N token chunks (fc1 output is [L, 14336]).
  block_eval  mx.eval the residual after every block so the lazy graph stays one block deep.
  cool_ms     (MAC16_COOL_MS / --cool) eval + sleep this many ms after every block to cut GPU duty cycle.

apply() is idempotent; options come from args or MAC16_DIT_* env vars.
"""
import os
import time

import mlx.core as mx
import numpy as np

_RUNS = None  # list of token-run lengths for the current forward (compact_e)
_OPTS = {}
_APPLIED = False


def _runs_of(t):
    """t [1, L] -> (values [R], lengths [R]) of contiguous equal runs."""
    a = np.array(t[0])
    cut = np.flatnonzero(a[1:] != a[:-1]) + 1
    starts = np.concatenate([[0], cut])
    lens = np.diff(np.concatenate([starts, [a.size]]))
    return a[starts], lens.tolist()


def _seg(h, fn):
    """Apply fn(h_segment, run_index) per token run and concatenate along L."""
    if len(_RUNS) == 1:
        return fn(h, 0)
    out, off = [], 0
    for r, n in enumerate(_RUNS):
        out.append(fn(h[:, off:off + n], r))
        off += n
    return mx.concatenate(out, axis=1)


def _ffn(ffn, x):
    n = _OPTS.get("ffn_chunks", 0)
    if n <= 1:
        return ffn(x)
    L = x.shape[1]
    step = -(-L // n)
    outs = []
    for i in range(0, L, step):
        y = ffn(x[:, i:i + step])
        if _OPTS.get("block_eval"):
            mx.eval(y)
        outs.append(y)
    return mx.concatenate(outs, axis=1)


def _block_call(orig):
    def call(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens=None,
             cross_kv_cache=None, rope_cos_sin=None, attn_mask=None):
        if _RUNS is None and _OPTS.get("ffn_chunks", 0) <= 1:
            x = orig(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens,
                     cross_kv_cache, rope_cos_sin, attn_mask)
        else:
            if _RUNS is None:  # per-token or broadcast e, original semantics
                mod = self.modulation + e
                m = lambda h, i, r: mod[:, :, i, :]
            else:  # compact e: [B, R, 6, dim]
                mod = self.modulation + e
                m = lambda h, i, r: mod[:, r:r + 1, i, :]
            seg = _seg if _RUNS is not None else (lambda h, fn: fn(h, 0))

            x_mod = seg(self.norm1(x), lambda h, r: h * (1 + m(h, 1, r)) + m(h, 0, r))
            y = self.self_attn(x_mod, seq_lens, grid_sizes, freqs,
                               rope_cos_sin=rope_cos_sin, attn_mask=attn_mask)
            del x_mod
            x = _seg2(x, y, lambda r: m(None, 2, r), seg)
            del y
            x_cross = self.norm3(x) if self.norm3 is not None else x
            x = x + self.cross_attn(x_cross, context, context_lens, kv_cache=cross_kv_cache)
            del x_cross
            x_mod = seg(self.norm2(x), lambda h, r: h * (1 + m(h, 4, r)) + m(h, 3, r))
            y = _ffn(self.ffn, x_mod)
            del x_mod
            x = _seg2(x, y, lambda r: m(None, 5, r), seg)
        if _OPTS.get("block_eval") or _OPTS.get("cool_ms"):
            mx.eval(x)
        if _OPTS.get("cool_ms"):
            time.sleep(_OPTS["cool_ms"] / 1000)
        return x
    return call


def _seg2(x, y, gate, seg):
    """x + y * gate, per token run (x and y share the L axis)."""
    if _RUNS is None or len(_RUNS) == 1:
        return x + y * gate(0)
    out, off = [], 0
    for r, n in enumerate(_RUNS):
        out.append(x[:, off:off + n] + y[:, off:off + n] * gate(r))
        off += n
    return mx.concatenate(out, axis=1)


def _head_call(orig):
    def call(self, x, e):
        if _RUNS is None:
            return orig(self, x, e)
        if e.ndim == 2:
            e = e[:, None, :]
        mod = self.modulation[:, None, :, :] + e[:, :, None, :]  # [B, R, 2, dim]
        x_mod = _seg(self.norm(x), lambda h, r: h * (1 + mod[:, r:r + 1, 1]) + mod[:, r:r + 1, 0])
        return self.head(x_mod)
    return call


def _model_call(orig):
    def call(self, *a, **k):
        global _RUNS
        t = k["t"] if "t" in k else a[1]
        if not _OPTS.get("compact_e") or t.ndim != 2 or t.shape[0] != 1:
            return orig(self, *a, **k)
        vals, lens = _runs_of(t)
        if len(lens) > 16:  # not a few runs: keep the original path
            return orig(self, *a, **k)
        tc = mx.array(vals, dtype=t.dtype)[None]  # [1, R]
        if "t" in k:
            k = dict(k, t=tc)
        else:
            a = (a[0], tc) + tuple(a[2:])
        _RUNS = lens
        try:
            return orig(self, *a, **k)
        finally:
            _RUNS = None
    return call


def apply(compact_e=None, ffn_chunks=None, block_eval=None, cool_ms=None):
    global _APPLIED
    env = os.environ.get
    _OPTS["compact_e"] = compact_e if compact_e is not None else env("MAC16_DIT_COMPACT", "1") == "1"
    _OPTS["ffn_chunks"] = ffn_chunks if ffn_chunks is not None else int(env("MAC16_DIT_FFN_CHUNKS", "0"))
    _OPTS["block_eval"] = block_eval if block_eval is not None else env("MAC16_DIT_BLOCK_EVAL", "0") == "1"
    _OPTS["cool_ms"] = cool_ms if cool_ms is not None else float(env("MAC16_COOL_MS", "0"))
    if not _APPLIED:
        from mlx_video.models.wan_2 import wan_2, transformer
        wan_2.WanModel.__call__ = _model_call(wan_2.WanModel.__call__)
        wan_2.Head.__call__ = _head_call(wan_2.Head.__call__)
        transformer.WanAttentionBlock.__call__ = _block_call(transformer.WanAttentionBlock.__call__)
        _APPLIED = True
    return dict(_OPTS)
