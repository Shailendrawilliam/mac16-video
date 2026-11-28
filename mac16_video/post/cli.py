"""mac16-post: RIFE interpolation of an existing clip.

  mac16-post in.mp4 out.mp4 --interpolate            # 41f -> 81f (same fps: 2x slower motion)
  mac16-post in.mp4 out.mp4 --interpolate --fps 48   # 41f -> 81f, same duration

Reads the MP4 (already compressed once); for best quality use the --interpolate flag of
mac16, which processes the raw decoded frames before the first encode.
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


def process(frames, interpolate=False, size=None, log=print):
    if interpolate:
        from mac16_video.post import rife
        t, n0 = time.time(), len(frames)
        frames = rife.interpolate(frames, 2)
        log(f"[mac16] RIFE 4.25: {n0} -> {len(frames)} frames in {time.time() - t:.1f}s")
    return frames


def main():
    ap = argparse.ArgumentParser(description="RIFE interpolation of a clip")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--interpolate", action="store_true", help="2x frames with RIFE 4.25")
    ap.add_argument("--fps", type=float, help="output fps (default: input fps)")
    a = ap.parse_args()
    if not a.interpolate:
        raise SystemExit("nothing to do: pass --interpolate")
    frames, fps = read_video(a.input)
    frames = process(frames, a.interpolate)
    from mlx_video.models.wan_2.postprocess import save_video
    save_video(frames, a.output, fps=a.fps or fps)
    print(f"[mac16-post] {len(frames)} frames {frames.shape[2]}x{frames.shape[1]} @ {a.fps or fps:g} fps -> {a.output}")


if __name__ == "__main__":
    main()
