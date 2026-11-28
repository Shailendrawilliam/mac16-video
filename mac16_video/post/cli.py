"""mac16-post: RIFE interpolation / Real-ESRGAN upscaling of an existing clip.

  mac16-post in.mp4 out.mp4 --interpolate            # 41f -> 81f (same fps: 2x slower motion)
  mac16-post in.mp4 out.mp4 --interpolate --fps 48   # 41f -> 81f, same duration
  mac16-post in.mp4 out.mp4 --upscale 704x1280
  MAC16_UPSCALER=lanczos mac16-post in.mp4 out.mp4 --upscale 704x1280   # near-free Lanczos + unsharp

Reads the MP4 (already compressed once); for best quality use the --interpolate / --upscale flags of
mac16, which process the raw decoded frames before the first encode.
"""
import argparse
import time

import cv2
import numpy as np


def parse_size(s):
    try:
        w, h = (int(v) for v in s.lower().split("x"))
    except ValueError:
        raise SystemExit(f"--upscale expects WxH, e.g. 704x1280 (got '{s}')")
    if w % 2 or h % 2:
        raise SystemExit("--upscale width and height must be even (H.264)")
    return w, h


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise SystemExit(f"[mac16-post] no frames read from {path}")
    return np.stack(frames), fps


def write_video(frames, path, fps):
    """Like mlx-video's save_video (libx264, imageio quality 8), but macro_block_size=1: imageio otherwise
    resizes to multiples of 16 (1080x1920 -> 1088x1920, slightly stretched). H.264 only needs even sizes."""
    import imageio
    w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, macro_block_size=1)
    for f in frames:
        w.append_data(f)
    w.close()


def lanczos_unsharp(frames, size):
    """Lanczos resize + unsharp mask (5x5 box, amount 0.6): Dodger's compositor upscale, ~ms per frame."""
    out = []
    for f in frames:
        l = cv2.resize(f, size, interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
        out.append(np.clip(l + 0.6 * (l - cv2.blur(l, (5, 5))), 0, 255).astype(np.uint8))
    return np.stack(out)


def process(frames, interpolate=False, size=None, log=print):
    if interpolate:
        from mac16_video.post import rife
        t, n0 = time.time(), len(frames)
        frames = rife.interpolate(frames, 2)
        log(f"[mac16] RIFE 4.25: {n0} -> {len(frames)} frames in {time.time() - t:.1f}s")
    if size:
        import os
        t, (h0, w0) = time.time(), frames.shape[1:3]
        if os.environ.get("MAC16_UPSCALER", "esrgan") == "lanczos":
            frames = lanczos_unsharp(frames, size)
            name = "Lanczos + unsharp 5:5:0.6"
        else:
            from mac16_video.post import esrgan
            frames = esrgan.upscale(frames, size)
            name = "Real-ESRGAN general-x4v3"
        log(f"[mac16] {name}: {w0}x{h0} -> {size[0]}x{size[1]} in {time.time() - t:.1f}s")
    return frames


def main():
    ap = argparse.ArgumentParser(description="RIFE interpolation / Real-ESRGAN upscaling of a clip")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--interpolate", action="store_true", help="2x frames with RIFE 4.25")
    ap.add_argument("--upscale", metavar="WxH", help="Real-ESRGAN x4 then area downscale to WxH")
    ap.add_argument("--fps", type=float, help="output fps (default: input fps)")
    a = ap.parse_args()
    if not a.interpolate and not a.upscale:
        raise SystemExit("nothing to do: pass --interpolate and/or --upscale")
    frames, fps = read_video(a.input)
    frames = process(frames, a.interpolate, parse_size(a.upscale) if a.upscale else None)
    write_video(frames, a.output, fps=a.fps or fps)
    print(f"[mac16-post] {len(frames)} frames {frames.shape[2]}x{frames.shape[1]} @ {a.fps or fps:g} fps -> {a.output}")


if __name__ == "__main__":
    main()
