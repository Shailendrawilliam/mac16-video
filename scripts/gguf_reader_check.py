"""Cross-check convert_a14b_gguf's GGUF reader/Q8_0 decode against MLX's native GGUF loader,
using only tensors fully present in a (possibly partial) download.
Usage: python scripts/gguf_reader_check.py <file.gguf> <tmp_dir>"""
import struct, sys, importlib.util
from pathlib import Path
import mlx.core as mx, numpy as np
spec = importlib.util.spec_from_file_location("conv", Path(__file__).with_name("convert_a14b_gguf.py"))
conv = importlib.util.module_from_spec(spec); spec.loader.exec_module(conv)
src, tmp = sys.argv[1], Path(sys.argv[2]); tmp.mkdir(parents=True, exist_ok=True)
mm, infos = conv.read_gguf(src)
size = len(mm)
nbytes = lambda s, t: int(np.prod(s)) * {0: 4, 1: 2, 30: 2}.get(t, 0) or int(np.prod(s)) // 32 * 34
ok = sorted([i for i in infos if i[3] + nbytes(i[1], i[2]) <= size], key=lambda i: i[3])[:40]
data0 = min(i[3] for i in ok)
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
hdr = b"GGUF" + struct.pack("<IQQ", 3, len(ok), 0)
for name, shape, t, off in ok:
    hdr += s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in reversed(shape)) + struct.pack("<IQ", t, off - data0)
hdr += b"\0" * (-len(hdr) % 32)
end = max(i[3] + nbytes(i[1], i[2]) for i in ok)
mini = tmp / "mini.gguf"; mini.write_bytes(hdr + bytes(mm[data0:end]))
ref = mx.load(str(mini))
worst = 0.0; types = set()
for name, shape, t, off in ok:
    mine = conv.tensor(mm, shape, t, off)
    if name in ref and isinstance(ref[name], mx.array) and f"{name[:-7]}.scales" not in ref:
        r = ref[name].astype(mx.float32).reshape(shape)
    else:  # MLX keeps Q8_0 quantized: weight/scales/biases with group 32
        base = name[:-len(".weight")]
        r = mx.dequantize(ref[name], ref[base + ".scales"], ref[base + ".biases"], group_size=32, bits=8).reshape(shape)
    d = float(mx.abs(mine - r).max()); worst = max(worst, d); types.add(t)
print(f"CHECK {len(ok)} tensors (GGUF types {sorted(types)}) max_abs_diff vs MLX loader = {worst:.3e}")
print("sample:", ok[0][0], ok[0][1], "std", float(conv.tensor(mm, *ok[0][1:]).astype(mx.float32).reshape(-1).std() if False else np.std(np.array(conv.tensor(mm, *ok[0][1:])))))
