"""Convert a Wan2.2 A14B expert GGUF (QuantStack/city96 layout) to the mac16 streaming layout.

Usage:
  python scripts/convert_a14b_gguf.py <expert.gguf> <out_dir> [--lora lora.safetensors] [--bits 4] [--group 64]

One tensor at a time (numpy memmap, never the whole model): GGUF -> fp32 -> (+ LoRA delta, fp32)
-> MLX quantized (block linears) or bf16 (everything else) -> base.safetensors + block_NN.safetensors.
Supported GGUF types: F32, F16, BF16, Q8_0 (K-quants: use the Q8_0 files).
"""
import argparse
import re
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_video.models.wan_2.convert import sanitize_wan_transformer_weights

QUANT_SUFFIX = (".self_attn.q.weight", ".self_attn.k.weight", ".self_attn.v.weight", ".self_attn.o.weight",
                ".cross_attn.q.weight", ".cross_attn.k.weight", ".cross_attn.v.weight", ".cross_attn.o.weight",
                ".ffn.fc1.weight", ".ffn.fc2.weight")


def read_gguf(path):
    """-> (memmap uint8, [(name, numpy_shape, type, abs_offset)])"""
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    rs = lambda: f.read(rd("<Q")).decode("utf-8")
    scalar = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def val(t):
        if t == 8:
            return rs()
        if t == 9:
            et, n = rd("<I"), rd("<Q")
            return [val(et) for _ in range(n)]
        return rd(scalar[t])

    assert f.read(4) == b"GGUF", "not a GGUF file"
    rd("<I")
    nt, nkv = rd("<Q"), rd("<Q")
    meta = {}
    for _ in range(nkv):
        k = rs()
        meta[k] = val(rd("<I"))
    infos = []
    for _ in range(nt):
        name = rs()
        dims = [rd("<Q") for _ in range(rd("<I"))]
        infos.append((name, tuple(reversed(dims)), rd("<I"), rd("<Q")))
    align = int(meta.get("general.alignment", 32))
    start = -(-f.tell() // align) * align
    return np.memmap(path, dtype=np.uint8, mode="r"), [(n, s, t, start + o) for n, s, t, o in infos]


def tensor(mm, shape, t, off):
    n = int(np.prod(shape))
    if t == 0:
        a = mm[off:off + 4 * n].view(np.float32)
    elif t == 1:
        a = mm[off:off + 2 * n].view(np.float16).astype(np.float32)
    elif t == 30:
        a = (mm[off:off + 2 * n].view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif t == 8:  # Q8_0: blocks of (f16 scale, 32 x int8)
        b = mm[off:off + n // 32 * 34].reshape(-1, 34)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        a = b[:, 2:].view(np.int8).astype(np.float32) * d
    else:
        raise SystemExit(f"GGUF tensor type {t} not supported; use the Q8_0 / F16 files")
    return mx.array(np.ascontiguousarray(a).reshape(shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("out")
    ap.add_argument("--lora")
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--max-block", type=int, default=None, help="testing: stop after this block")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mm, infos = read_gguf(a.gguf)
    lora = mx.load(a.lora) if a.lora else {}
    used_lora = 0
    t0 = time.time()

    groups = {}
    for info in infos:
        m = re.match(r"blocks\.(\d+)\.", info[0])
        groups.setdefault(int(m.group(1)) if m else -1, []).append(info)

    order = sorted(groups)
    if a.max_block is not None:
        order = [g for g in order if 0 <= g <= a.max_block]
    for gi in order:
        res = {}
        for name, shape, t, off in groups[gi]:
            w = tensor(mm, shape, t, off)
            base = name[: -len(".weight")] if name.endswith(".weight") else None
            up = lora.get(f"diffusion_model.{base}.lora_up.weight") if base else None
            if up is not None:
                down = lora[f"diffusion_model.{base}.lora_down.weight"].astype(mx.float32)
                alpha = lora.get(f"diffusion_model.{base}.alpha")
                scale = (float(alpha.item()) / down.shape[0] if alpha is not None else 1.0) * a.lora_strength
                w = w + scale * (up.astype(mx.float32) @ down)
                used_lora += 1
            for k, v in sanitize_wan_transformer_weights({name: w}).items():
                if k.endswith(QUANT_SUFFIX):
                    qw, s, b = mx.quantize(v.astype(mx.bfloat16), group_size=a.group, bits=a.bits)
                    res[k], res[k[:-len("weight")] + "scales"], res[k[:-len("weight")] + "biases"] = qw, s, b
                elif k.endswith("modulation"):
                    res[k] = v.astype(mx.float32)
                else:
                    res[k] = v.astype(mx.bfloat16)
            mx.eval(list(res.values()))
        if gi < 0:
            mx.save_safetensors(str(out / "base.safetensors"), res)
        else:
            pre = f"blocks.{gi}."
            mx.save_safetensors(str(out / f"block_{gi:02d}.safetensors"),
                                {k[len(pre):]: v for k, v in res.items()})
        del res
        mx.clear_cache()
        print(f"  {'base' if gi < 0 else f'block {gi:02d}'} done ({time.time() - t0:.0f}s)", flush=True)

    n_lora = sum(1 for k in lora if k.endswith("lora_up.weight"))
    if a.lora and a.max_block is None and used_lora != n_lora:
        raise SystemExit(f"LoRA mismatch: merged {used_lora} of {n_lora} layers")
    size = sum(p.stat().st_size for p in out.glob("*.safetensors")) / 1e9
    print(f"done: {len(groups) - 1} blocks, LoRA layers merged {used_lora}, {size:.2f} GB -> {out}")


if __name__ == "__main__":
    main()
