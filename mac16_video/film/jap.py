"""Naam-jap video maker: short chant loop + short clip(s)  ->  long video with an exact 1..N counter.

  python -m mac16_video.film.jap --audio jap.wav --clips c1.mp4 c2.mp4 --count 1100 --out radha_1100.mp4
  python -m mac16_video.film.jap --tts "राधा राधा राधा राधा राधा राधा राधा राधा राधा राधा" ...   (Gemini TTS makes jap.wav)

How the count stays exact: every chant in the loop is detected from the audio itself (energy onsets),
the loop is repeated until the N-th chant, and the counter changes on each detected chant.
"""
import argparse
import base64
import json
import math
import subprocess
import wave
from pathlib import Path

import imageio.v2 as iio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SR = 24000


def _load_mono(path):
    raw = subprocess.run([FFMPEG, "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def onsets(x, min_gap=0.35):
    """Start time (s) of each chant: smoothed energy crossing a threshold after a pause."""
    hop = SR // 100  # 10 ms
    env = np.sqrt(np.convolve(x ** 2, np.ones(hop) / hop, "same"))[::hop]
    env = np.convolve(env, np.ones(5) / 5, "same")
    thr = max(env.max() * 0.25, np.percentile(env, 60) * 1.5)
    on, last = [], -1e9
    above = env > thr
    for i in range(1, len(env)):
        if above[i] and not above[i - 1] and (i - last) * 0.01 >= min_gap:
            on.append(i * 0.01); last = i
    return on


def gemini_tts(text, out, voice="Kore", style="Say slowly, devotionally and clearly, like a calm bhajan chant: "):
    from . import gemini
    names = [n for n in gemini._list_models() if "tts" in n]
    if not names:
        raise SystemExit("No Gemini TTS model available on this key")
    model = sorted(names)[-1]
    body = {"contents": [{"parts": [{"text": style + text}]}],
            "generationConfig": {"responseModalities": ["AUDIO"],
                                 "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}}}
    resp = gemini._call(model, body, timeout=300)
    part = resp["candidates"][0]["content"]["parts"][0]
    pcm = base64.b64decode((part.get("inlineData") or part.get("inline_data"))["data"])
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)
    print(f"[jap] Gemini TTS ({model}) -> {out}")


def _font(size):
    for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def _overlay(fr, n, total, font, small):
    im = Image.fromarray(fr); d = ImageDraw.Draw(im, "RGBA"); W, H = im.size
    # mala: 108 beads in a ring, filled up to the current bead
    cx, cy, r = W / 2, H * 0.80, min(W, H) * 0.15
    bead = (n - 1) % 108 + 1 if n else 0
    for i in range(108):
        a = -math.pi / 2 + 2 * math.pi * i / 108
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        on = i < bead
        rr = 6 if on else 4
        d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=(255, 196, 64, 255) if on else (255, 255, 255, 90))
    t = str(n); tw = d.textlength(t, font=font)
    d.text((cx - tw / 2, cy - font.size * 0.62), t, font=font, fill=(255, 255, 255, 255),
           stroke_width=4, stroke_fill=(120, 40, 0, 255))
    s = f"{n} / {total}  ·  mala {(n - 1) // 108 + 1 if n else 0}"; sw = d.textlength(s, font=small)
    d.text((cx - sw / 2, cy + r + 18), s, font=small, fill=(255, 255, 255, 230), stroke_width=2, stroke_fill="black")
    return np.asarray(im.convert("RGB"))


def _clip_cycle(clips, size, fps):
    """One visual cycle: each clip forward then backward (ping-pong) so loops never jump."""
    frames = []
    for c in clips:
        f = [np.asarray(Image.fromarray(x).convert("RGB").resize(size)) for x in iio.get_reader(str(c))]
        frames += f + f[-2:0:-1]
    return frames


def build(audio, clips, count, out, fps=24, tail=3.0, size=(720, 1280)):
    x = _load_mono(audio)
    loop_len = len(x) / SR
    on = onsets(x)
    if not on:
        raise SystemExit("no chants detected in the audio loop")
    k = len(on)
    reps = math.ceil(count / k)
    times = [r * loop_len + t for r in range(reps) for t in on][:count]
    total = times[-1] + max(tail, loop_len - on[-1] if reps * k == count else tail)
    print(f"[jap] {k} chants per {loop_len:.1f}s loop -> {reps} loops, {count} chants, {total/60:.1f} min")
    Path(out + ".times.json").write_text(json.dumps([round(t, 3) for t in times]))

    long_audio = Path(out).with_suffix(".audio.m4a")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-stream_loop", str(reps), "-i", str(audio),
                    "-t", f"{total:.3f}", "-af", f"afade=t=out:st={total-2:.3f}:d=2", "-c:a", "aac",
                    "-b:a", "160k", str(long_audio)], check=True)

    cyc = _clip_cycle(clips, size, fps)
    font, small = _font(int(size[0] * 0.13)), _font(int(size[0] * 0.04))
    silent = Path(out).with_suffix(".video.mp4")
    w = iio.get_writer(str(silent), fps=fps, codec="libx264", quality=7, macro_block_size=8)
    nframes = int(total * fps); idx = 0
    for i in range(nframes):
        t = i / fps
        while idx < len(times) and times[idx] <= t:
            idx += 1
        w.append_data(_overlay(cyc[i % len(cyc)], idx, count, font, small))
        if i % (fps * 60) == 0:
            print(f"[jap] {t/60:.0f}/{total/60:.0f} min")
    w.close()
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(long_audio),
                    "-c", "copy", "-shortest", str(out)], check=True)
    silent.unlink(); long_audio.unlink()
    print(f"[jap] done -> {out}")


def main():
    ap = argparse.ArgumentParser(prog="jap")
    ap.add_argument("--audio", help="chant loop (wav/mp3/m4a), e.g. 10 x 'Radha'")
    ap.add_argument("--tts", help="make the loop with Gemini TTS from this text instead")
    ap.add_argument("--voice", default="Kore")
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--count", type=int, default=1100)
    ap.add_argument("--landscape", action="store_true")
    ap.add_argument("--out", default="jap_1100.mp4")
    a = ap.parse_args()
    audio = a.audio
    if a.tts:
        audio = str(Path(a.out).with_suffix(".loop.wav")); gemini_tts(a.tts, audio, a.voice)
    if not audio:
        ap.error("--audio or --tts needed")
    build(audio, a.clips, a.count, a.out, size=(1280, 720) if a.landscape else (720, 1280))


if __name__ == "__main__":
    main()
