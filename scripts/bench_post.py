"""Quality/speed benchmarks for --interpolate (RIFE) and --upscale (Real-ESRGAN).

  .venv/bin/python scripts/bench_post.py interp <native_81f.mp4>
      Drop every odd frame of a native 81f render, rebuild them, compare with the real frames.
      Methods: RIFE 4.25, linear blend of neighbours, duplicate previous frame.
  .venv/bin/python scripts/bench_post.py upscale <native_704x1280.mp4>
      Downscale to 480x832, upscale back to 704x1280, compare with the originals.
      Methods: Real-ESRGAN general-x4v3, Lanczos, bicubic.
Metrics: PSNR (dB), SSIM (Gaussian 11x11, sigma 1.5, on luma), Laplacian-variance sharpness ratio vs reference.
"""
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, ".")
from mac16_video.post.cli import read_video  # noqa: E402


def luma(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float64)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def ssim(a, b):
    x, y = luma(a), luma(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx_, my = g(x), g(y)
    sx, sy, sxy = g(x * x) - mx_ ** 2, g(y * y) - my ** 2, g(x * y) - mx_ * my
    m = ((2 * mx_ * my + c1) * (2 * sxy + c2)) / ((mx_ ** 2 + my ** 2 + c1) * (sx + sy + c2))
    return float(m[5:-5, 5:-5].mean())


def sharp(a):
    return float(cv2.Laplacian(luma(a), cv2.CV_64F).var())


def report(name, preds, refs, secs=None):
    p = np.mean([psnr(a, b) for a, b in zip(preds, refs)])
    s = np.mean([ssim(a, b) for a, b in zip(preds, refs)])
    sh = np.mean([sharp(a) for a in preds]) / np.mean([sharp(b) for b in refs])
    t = f" | {secs:.1f}s ({secs / len(preds) * 1000:.0f} ms/frame)" if secs else ""
    print(f"  {name:28s} PSNR {p:5.2f} dB | SSIM {s:.4f} | sharpness {sh:.2f}x ref{t}")


def interp(path):
    from mac16_video.post import rife
    frames, fps = read_video(path)
    if len(frames) % 2 == 0:
        frames = frames[:-1]
    keep, real = frames[0::2], frames[1::2]
    print(f"{path}: {len(frames)} frames -> keep {len(keep)}, rebuild {len(real)}")
    rife.interpolate(keep[:2])  # warm-up (weights load, kernels)
    t = time.time()
    out = rife.interpolate(keep, 2)
    secs = time.time() - t
    report("RIFE 4.25", out[1::2], real, secs)
    blend = [((keep[i].astype(np.uint16) + keep[i + 1]) // 2).astype(np.uint8) for i in range(len(real))]
    report("linear blend", blend, real)
    report("duplicate previous", keep[:-1], real)
    return out


def upscale(path):
    from mac16_video.post import esrgan
    frames, _ = read_video(path)
    h, w = frames.shape[1:3]
    small = np.stack([cv2.resize(f, (480, 832), interpolation=cv2.INTER_AREA) for f in frames])
    print(f"{path}: {len(frames)} frames {w}x{h} -> 480x832 -> {w}x{h}")
    esrgan.upscale(small[:1], (w, h))  # warm-up
    t = time.time()
    up = esrgan.upscale(small, (w, h))
    secs = time.time() - t
    report("Real-ESRGAN general-x4v3", up, frames, secs)
    report("Lanczos", [cv2.resize(f, (w, h), interpolation=cv2.INTER_LANCZOS4) for f in small], frames)
    report("bicubic", [cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC) for f in small], frames)
    def lanczos_unsharp(f):  # Dodger's compositor: lanczos + ffmpeg unsharp=5:5:0.6
        l = cv2.resize(f, (w, h), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
        return np.clip(l + 0.6 * (l - cv2.blur(l, (5, 5))), 0, 255).astype(np.uint8)
    report("Lanczos + unsharp 5:5:0.6", [lanczos_unsharp(f) for f in small], frames)
    return up


if __name__ == "__main__":
    {"interp": interp, "upscale": upscale}[sys.argv[1]](sys.argv[2])
