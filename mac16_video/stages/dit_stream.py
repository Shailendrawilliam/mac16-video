"""Block-streaming Wan DiT for 16 GB Macs (Wan2.2 A14B: 2 experts x 40 blocks x ~0.2 GB at Q4).

Layout (made by scripts/convert_a14b_gguf.py or scripts/shard_mlx_model.py):
    <model_dir>/<name>/base.safetensors        embeddings, time projection, head (resident)
    <model_dir>/<name>/block_NN.safetensors    one transformer block each (streamed)

generate.py asks for <model_dir>/<name>.safetensors; if the <name>/ directory exists we return a
StreamingWanModel instead. Its blocks are built on demand: weights load lazily from the block file,
the block output is evaluated immediately, and the block is dropped before the next one loads, so
only one block's weights are ever resident. Both experts can be "loaded" at once for free.
"""
import os
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_video.models.wan_2.convert import _quantize_predicate
from mlx_video.models.wan_2.transformer import WanAttentionBlock
from mlx_video.models.wan_2.wan_2 import WanModel

from mac16_video.core.norandom import NoRandomInit as _NoRandomInit


RELEASE = os.environ.get("MAC16_STREAM_RELEASE", "1") == "1"
LAZY = os.environ.get("MAC16_STREAM_LAZY", "1") == "1"  # experts resident only while running
_LIVE = []  # streaming experts of the current run (modules are dicts: not hashable)


def shard_dir(model_path):
    p = Path(model_path)
    d = p.with_suffix("") if p.suffix == ".safetensors" else p
    return d if (d / "base.safetensors").exists() else None


class _EvalBlock(WanAttentionBlock):
    """Evaluates its output so the lazy graph never spans (and pins) more than one block."""

    def __call__(self, *a, **k):
        out = super().__call__(*a, **k)
        mx.eval(out)
        return out


class _Blocks:
    def __init__(self, owner):
        self._o = owner

    def __len__(self):
        return self._o.n_layers

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        return self._o.load_block(i)

    def __iter__(self):
        for i in range(len(self)):
            yield self._o.load_block(i)


class StreamingWanModel(WanModel):
    def __init__(self, config, sdir, quantization=None):
        with _NoRandomInit():
            super().__init__(replace(config, num_layers=0))
        self.pop("blocks", None)  # nn.Module is a dict; drop the empty block list
        self.full_config = config
        self.n_layers = config.num_layers
        self.sdir = Path(sdir)
        self.quant = quantization
        base = mx.load(str(self.sdir / "base.safetensors"))
        from mlx.utils import tree_flatten
        missing = {k for k, _ in tree_flatten(self.parameters())} - set(base) - {"freqs"}
        if missing:  # freqs (RoPE table) is computed in __init__; GGUF files don't carry it
            raise ValueError(f"base.safetensors is missing {sorted(missing)}")
        self.load_weights(list(base.items()), strict=False)
        extra = set(base) - {k for k, _ in tree_flatten(self.parameters())}
        if extra:
            raise ValueError(f"base.safetensors has unexpected keys {sorted(extra)}")
        mx.eval(self.parameters())
        self.blocks = _Blocks(self)  # plain attribute: invisible to parameters()/update()
        # object.__setattr__: a list attribute on nn.Module would be treated as parameters
        object.__setattr__(self, "_kv_lists", [])
        object.__setattr__(self, "_called", False)
        object.__setattr__(self, "_base_loaded", True)
        _LIVE.append(self)

    def load_block(self, i):
        c = self.full_config
        with _NoRandomInit():  # nn.quantize also random-inits each QuantizedLinear
            b = _EvalBlock(c.dim, c.ffn_dim, c.num_heads, c.window_size, c.qk_norm,
                           c.cross_attn_norm, c.eps)
            if self.quant:
                nn.quantize(b, group_size=self.quant["group_size"], bits=self.quant["bits"],
                            class_predicate=lambda p, m: _quantize_predicate("." + p, m))
        b.load_weights(list(mx.load(str(self.sdir / f"block_{i:02d}.safetensors")).items()),
                       strict=True)
        return b

    # --- residency: an expert holds memory only while it is the one running ---------------
    def _offload_base(self):
        """Drop resident weights (keeps dtypes and the computed RoPE table)."""
        from mlx.utils import tree_flatten, tree_unflatten
        flat = [(k, v if k == "freqs" else mx.zeros((0,), dtype=v.dtype))
                for k, v in tree_flatten(self.parameters())]
        self.update(tree_unflatten(flat))
        object.__setattr__(self, "_base_loaded", False)
        mx.clear_cache()

    def _ensure_base(self):
        if not self._base_loaded:
            base = mx.load(str(self.sdir / "base.safetensors"))
            self.load_weights(list(base.items()), strict=False)
            mx.eval(self.parameters())
            object.__setattr__(self, "_base_loaded", True)

    def embed_text(self, context):
        self._ensure_base()
        out = super().embed_text(context)
        mx.eval(out)
        if LAZY and not self._called:
            self._offload_base()  # reloaded (0.5 GB read) when this expert's first step runs
        return out

    def prepare_cross_kv(self, context):
        kv = _LazyKV(self, context) if LAZY else _LazyKV(self, context).fill()
        self._kv_lists.append(kv)
        return kv

    def __call__(self, *a, **k):
        # Wan2.2 timesteps only decrease, so once another expert runs this one is never used again:
        # free the previous expert's resident weights and cross-attn K/V (~0.9 GB at A14B).
        if RELEASE:
            for other in list(_LIVE):
                if other is not self and other._called:
                    other.release()
        object.__setattr__(self, "_called", True)
        self._ensure_base()
        return super().__call__(*a, **k)

    def release(self):
        for kv in self._kv_lists:
            kv.drop()  # generate.py holds these lists; emptying in place drops the arrays
        self._kv_lists.clear()
        self._offload_base()
        _LIVE[:] = [m for m in _LIVE if m is not self]
        print(f"[mac16] released {self.sdir.name} (expert finished)")


class _LazyKV(list):
    """Cross-attention K/V per block, computed on first access (i.e. when this expert first runs).
    Empty until then, so mx.eval() on it in generate.py is a no-op."""

    def __init__(self, model, context):
        super().__init__()
        self._m, self._ctx, self._dropped = model, context, False

    def fill(self):
        if not list.__len__(self) and not self._dropped:
            for blk in self._m.blocks:
                k = blk.cross_attn.prepare_kv(self._ctx)
                mx.eval(k)
                self.append(k)
        return self

    def __getitem__(self, i):
        return list.__getitem__(self.fill(), i)

    def drop(self):
        self.clear()
        self._dropped, self._ctx = True, None


def load_streaming(model_path, config, quantization=None, loras=None):
    d = shard_dir(model_path)
    if loras:
        raise SystemExit("[mac16] streaming models take LoRAs at conversion time "
                         "(scripts/convert_a14b_gguf.py --lora), not via --lora")
    m = StreamingWanModel(config, d, quantization)
    print(f"[mac16] streaming DiT from {d.name}/ ({m.n_layers} blocks, base resident)")
    return m
