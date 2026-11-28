"""Render: each shot = chain of short Turbo-720 chunks.

Tricks that make a 16 GB Mac behave like a bigger machine:
  1. Chunk chaining   - chunk k+1 starts from a frame of chunk k (I2V), so length is unlimited
                        while memory stays at one 41-frame chunk (~13 GB).
  2. Sharpest handoff - the hand-off frame is the sharpest of the last few frames (not the
                        blurry very-last one); the chunk is cut there, so no stutter.
  3. Colour anchor    - the hand-off frame is colour-matched to the shot's keyframe before
                        it is fed back, which stops the slow colour/exposure drift of chaining.
  4. Cuts reset drift - every new shot starts from a fresh, clean keyframe.
  5. Resume           - finished chunks are kept; a crash or overnight stop re-runs only the rest.
  6. Tiny VAE         - TAEHV taew2_2_super decode (~0.5 GB, seconds) instead of the 5 GB full VAE.
  7. Cool-down        - fanless Air: if a chunk runs >25% slower than the best one (throttling)
                        or macOS reports a CPU speed limit, wait before the next chunk.
  8. Chunk QA         - 3 frames of every chunk are checked against the character sheet by Gemini
                        (extra tail, limbs, face/outfit change, stretched body); bad chunks re-render
                        with a new seed.
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import imageio.v2 as iio
import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
CHUNK_FRAMES = int(os.environ.get("MAC16_CHUNK_FRAMES", "41"))  # 4n+1, Turbo trained at 41-121
HANDOFF_WINDOW = 6
QA_TRIES = int(os.environ.get("MAC16_CHUNK_QA_TRIES", "2"))  # renders per chunk incl. retries
COOL_RATIO = float(os.environ.get("MAC16_COOL_RATIO", "1.25"))
COLOR_LOCK = float(os.environ.get("MAC16_COLOR_LOCK", "0.5"))  # 0=off, 1=full match to keyframe


def _sharpness(frame):
    g = frame.astype(np.float32).mean(axis=2)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def _color_match(src, ref):
    """Per-channel mean/std transfer (fast, no extra deps)."""
    s = src.astype(np.float32); r = ref.astype(np.float32)
    if r.shape != s.shape:  # compare stats only, size can differ
        pass
    out = (s - s.mean((0, 1))) / (s.std((0, 1)) + 1e-6) * r.std((0, 1)) + r.mean((0, 1))
    return np.clip(out, 0, 255).astype(np.uint8)


def _generate(image, prompt, out, seed, landscape):
    if os.environ.get("MAC16_FAKE") == "1":  # pipeline test without the model
        w, h = (1280, 704) if landscape else (704, 1280)
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-loop", "1", "-i", str(image),
                        "-vf", f"scale={w}:{h},zoompan=z='1+0.003*on':d={CHUNK_FRAMES}:s={w}x{h}:fps=24",
                        "-frames:v", str(CHUNK_FRAMES), "-pix_fmt", "yuv420p", str(out)], check=True)
        return
    cmd = [sys.executable, "-m", "mac16_video.cli", "--preset", "turbo720", "--image", str(image), "--seed", str(seed),
           "--num-frames", str(CHUNK_FRAMES), "--output-path", str(out), prompt]
    if landscape:
        cmd[5:5] = ["--width", "1280", "--height", "704"]
    env = dict(os.environ)
    env.setdefault("MAC16_VAE", "tiny_super")  # MAC16_VAE=causal for the full (slow) VAE
    subprocess.run(cmd, check=True, env=env)


def _cpu_limited():
    try:
        out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            if "CPU_Speed_Limit" in line:
                return int(line.split("=")[-1]) < 100
    except Exception:
        pass
    return False


class Cooler:
    """Self-calibrating thermal guard: no sensors needed, it watches its own speed."""
    def __init__(self):
        self.best = None

    def after(self, secs):
        self.best = secs if self.best is None else min(self.best, secs)
        slow = secs / self.best
        if slow > COOL_RATIO or _cpu_limited():
            wait = int(min(180, max(45, (slow - 1) * self.best)))
            print(f"[film] Mac is hot ({slow:.2f}x slower) - cooling {wait}s")
            time.sleep(wait)


QA_PROMPT = ("You check one short AI video clip for continuity errors. Character(s): {chars}. The first "
             "image(s) are the official character sheet; the last 3 images are frames from the start, middle "
             "and end of the clip. Fail it for: extra or missing tail/limbs/fingers, a second copy of a body "
             "part, body stretching or growing, melted/merged body parts, face or outfit not matching the "
             "sheet, sudden jumps between the 3 frames. Small blur is OK. "
             'Return JSON: {{"ok": true/false, "problems": ["short problem", ...]}}')


def _chunk_ok(chunk, sheets, chars, workdir):
    if os.environ.get("MAC16_QA", "1") != "1" or not sheets or os.environ.get("MAC16_FAKE") == "1":
        return True, []
    from . import gemini
    frames = [f for f in iio.get_reader(str(chunk))]
    paths = []
    for tag, i in (("a", 0), ("b", len(frames) // 2), ("c", len(frames) - 1)):
        p = Path(workdir) / f"_qa_{tag}.jpg"; iio.imwrite(str(p), frames[i][::2, ::2]); paths.append(p)
    try:
        r = gemini.vision_json(QA_PROMPT.format(chars=chars), list(sheets) + paths)
        return bool(r.get("ok")), r.get("problems", [])
    except Exception as e:
        print(f"[film] chunk QA skipped: {e}")
        return True, []


def _handoff(chunk_path, key_img, out_png):
    """Pick sharpest of the last frames, colour-anchor it, save; return how many frames to keep."""
    frames = [f for f in iio.get_reader(str(chunk_path))]
    n = len(frames)
    start = max(1, n - HANDOFF_WINDOW)
    best = max(range(start, n), key=lambda i: _sharpness(frames[i]))
    iio.imwrite(str(out_png), _color_match(frames[best], key_img))
    return best + 1


def render(film_path="film.json", workdir="film_out", seed=42, fps=24):
    film = json.loads(Path(film_path).read_text())
    wd = Path(workdir); (wd / "chunks").mkdir(parents=True, exist_ok=True)
    landscape = film.get("aspect") == "16:9"
    plan = []  # (chunk_path, frames_to_keep, skip_first, key_img)
    looks = {c["id"]: c["look"] for c in film.get("characters", [])}
    cooler = Cooler()
    for si, s in enumerate(film["shots"]):
        key = wd / "keys" / f"{s['id']}.png"
        if not key.exists():
            raise SystemExit(f"missing keyframe {key} - run: mac16-film keys")
        key_img = iio.imread(str(key))[..., :3]
        need = max(1, math.ceil((float(s.get("duration", 3)) * fps - 1) / (CHUNK_FRAMES - 1)))
        prompt = f"{s['motion']}. {film.get('style', '')}. Faces and outfits unchanged, smooth natural motion."
        ids = [c for c in s.get("characters", []) if c in looks]
        sheets = [wd / "chars" / f"{c}.png" for c in ids if (wd / "chars" / f"{c}.png").exists()]
        chars = "; ".join(f"{c}: {looks[c]}" for c in ids)
        src = key
        left = max(1, round(float(s.get("duration", 3)) * fps))  # exact shot length in frames
        ci = 0
        while left > 0 and ci < need + 3:  # keep going until the shot is full (hand-off cuts a few frames)
            out = wd / "chunks" / f"{s['id']}_{ci:02d}.mp4"
            meta = out.with_suffix(".json")
            if not meta.exists():
                for t in range(QA_TRIES):
                    print(f"[film] shot {s['id']} chunk {ci+1}/~{need}" + (f" (retry {t})" if t else ""))
                    t0 = time.time()
                    _generate(src, prompt, out, seed + si * 100 + ci + 1000 * t, landscape)
                    cooler.after(time.time() - t0)
                    ok, probs = _chunk_ok(out, sheets, chars, wd / "chunks")
                    print(f"[film] chunk QA: {'OK' if ok else 'FAIL ' + '; '.join(probs)}")
                    if ok:
                        break
                    if t == QA_TRIES - 1:
                        out.with_suffix(".qa_failed").write_text("\n".join(probs))
                hand = wd / "chunks" / f"{s['id']}_{ci:02d}_handoff.png"
                keep = _handoff(out, key_img, hand)
                meta.write_text(json.dumps({"keep": keep, "handoff": str(hand)}))
            m = json.loads(meta.read_text())
            usable = m["keep"] - (1 if ci > 0 else 0)  # chained chunk repeats the hand-off frame
            take = min(usable, left); left -= take
            plan.append((out, take + (1 if ci > 0 else 0), ci > 0, key_img))
            src = Path(m["handoff"])
            ci += 1

    final = wd / f"{Path(film_path).stem}.mp4"
    writer = iio.get_writer(str(final), fps=fps, codec="libx264", quality=8, macro_block_size=8)
    total = 0
    for path, keep, skip_first, key_img in plan:  # stream frame-by-frame: low memory
        for i, fr in enumerate(iio.get_reader(str(path))):
            if i >= keep:
                break
            if skip_first and i == 0:
                continue
            if COLOR_LOCK > 0:  # pull every frame's colour part-way back to its shot keyframe
                fr = (fr * (1 - COLOR_LOCK) + _color_match(fr, key_img) * COLOR_LOCK).astype(np.uint8)
            writer.append_data(fr); total += 1
    writer.close()
    print(f"[film] {total} frames ({total/fps:.1f}s) -> {final}")
    return final
