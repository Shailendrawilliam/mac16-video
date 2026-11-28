"""Re-quantize an MLX Q8 Wan model dir to Q4 (or other bits) without the fp16 source.
Usage: python scripts/requant_q4.py <src_dir> <dst_dir> [bits=4] [group_size=64]
Each quantized Linear: dequantize Q8 -> bf16 -> mx.quantize(bits). Other tensors copied as-is.
VAE / T5 files are symlinked; config.json gets the new quantization block."""
import json, os, sys
from pathlib import Path
import mlx.core as mx

src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
bits = int(sys.argv[3]) if len(sys.argv) > 3 else 4
gs = int(sys.argv[4]) if len(sys.argv) > 4 else 64
cfg = json.loads((src / "config.json").read_text())
q = cfg["quantization"]
dst.mkdir(parents=True, exist_ok=True)

w = mx.load(str(src / "model.safetensors"))
out, n = {}, 0
for k in list(w):
    if not k.endswith(".scales"):
        continue
    base = k[: -len(".scales")]
    W = mx.dequantize(w.pop(base + ".weight"), w.pop(k), w.pop(base + ".biases"),
                      group_size=q["group_size"], bits=q["bits"]).astype(mx.bfloat16)
    qw, s, b = mx.quantize(W, group_size=gs, bits=bits)
    mx.eval(qw, s, b)
    out[base + ".weight"], out[base + ".scales"], out[base + ".biases"] = qw, s, b
    n += 1
out.update(w)  # untouched tensors (norms, biases, embeddings left unquantized)
mx.save_safetensors(str(dst / "model.safetensors"), out)
cfg["quantization"] = {"group_size": gs, "bits": bits}
(dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
for f in src.iterdir():
    if f.name not in ("model.safetensors", "config.json") and not (dst / f.name).exists():
        os.symlink(os.path.realpath(f), dst / f.name)
print(f"requantized {n} layers -> {dst} ({bits}-bit, group {gs}), "
      f"{(dst / 'model.safetensors').stat().st_size / 1e9:.2f} GB")
