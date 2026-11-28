"""Final assembly: picture + per-shot voice at exact shot offsets + music that ducks under the voice
+ subtitles (.srt always; burned into the picture when Pillow can shape Hindi correctly)."""
import json
import os
import subprocess
from pathlib import Path

import imageio.v2 as iio
import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FONTS = ["/System/Library/Fonts/Kohinoor.ttc", "/System/Library/Fonts/Supplemental/DevanagariMT.ttc",
         "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf"]


def _ts(t):
    h, r = divmod(t, 3600); m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"


def _timeline(film, fps):
    t, rows = 0.0, []
    for s in film["shots"]:
        n = max(1, round(float(s.get("duration", 3)) * fps))
        rows.append((s, t, n / fps)); t += n / fps
    return rows, t


def _shaper():
    """Return a PIL font only if correct Devanagari shaping (libraqm) is available."""
    try:
        from PIL import ImageFont, features
        if not features.check("raqm"):
            return None
        for f in FONTS:
            if Path(f).exists():
                return ImageFont.truetype(f, 46, layout_engine=ImageFont.Layout.RAQM)
    except Exception:
        pass
    return None


def _burn(src, dst, cues, fps):
    from PIL import Image, ImageDraw
    font = _shaper()
    if font is None:
        return False
    w = iio.get_writer(str(dst), fps=fps, codec="libx264", quality=8, macro_block_size=8)
    for i, fr in enumerate(iio.get_reader(str(src))):
        t = i / fps
        text = next((c for a, b, c in cues if a <= t < b), "")
        if text:
            im = Image.fromarray(fr); d = ImageDraw.Draw(im)
            W, H = im.size
            words, lines, cur = text.split(), [], ""
            for wd in words:  # wrap to ~85% width
                trial = (cur + " " + wd).strip()
                if d.textlength(trial, font=font) > W * 0.85 and cur:
                    lines.append(cur); cur = wd
                else:
                    cur = trial
            lines.append(cur)
            y = int(H * 0.78)
            for ln in lines[-3:]:
                tw = d.textlength(ln, font=font)
                d.text(((W - tw) / 2, y), ln, font=font, fill="white", stroke_width=4, stroke_fill="black")
                y += 58
            fr = np.asarray(im)
        w.append_data(fr)
    w.close()
    return True


def build(film_path="film.json", workdir="film_out", fps=24, music=None, music_db=-18):
    film = json.loads(Path(film_path).read_text())
    wd = Path(workdir)
    picture = wd / f"{Path(film_path).stem}.mp4"
    if not picture.exists():
        raise SystemExit(f"{picture} missing - run render first")
    rows, total = _timeline(film, fps)

    cues = [(t, t + float(s.get("voice_secs", d)), s["narration"].strip())
            for s, t, d in rows if s.get("narration", "").strip()]
    srt = wd / "final.srt"
    srt.write_text("".join(f"{i}\n{_ts(a)} --> {_ts(b)}\n{c}\n\n" for i, (a, b, c) in enumerate(cues, 1)),
                   encoding="utf-8")

    vid = picture
    if os.environ.get("MAC16_BURN_SUBS", "1") == "1":
        burned = wd / "_subs.mp4"
        if _burn(picture, burned, cues, fps):
            vid = burned
            print("[film] subtitles burned in")
        else:
            print("[film] Hindi text shaping (libraqm) not available - kept final.srt for the editor/YouTube")

    voiced = [(s["voice"], t) for s, t, _ in rows if s.get("voice") and Path(s["voice"]).exists()]
    music = music or next((str(p) for p in (wd / "music.mp3", wd / "music.m4a") if p.exists()), None)
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-i", str(vid)]
    parts, mix = [], []
    for k, (path, t) in enumerate(voiced, start=1):
        cmd += ["-i", path]
        ms = int(t * 1000)
        parts.append(f"[{k}:a]adelay={ms}|{ms},apad[v{k}]"); mix.append(f"[v{k}]")
    fc = ";".join(parts)
    if voiced:
        fc += f";{''.join(mix)}amix=inputs={len(mix)}:normalize=0,atrim=0:{total:.3f}[voice]"
    if music:
        m = len(voiced) + 1
        cmd += ["-stream_loop", "-1", "-i", music]
        fc += (";" if fc else "") + f"[{m}:a]atrim=0:{total:.3f},volume={music_db}dB[bg]"
        if voiced:  # music ducks automatically whenever someone speaks
            fc += ";[voice]asplit[vo][key];[bg][key]sidechaincompress=threshold=0.03:ratio=8:release=400[duck]"
            fc += ";[vo][duck]amix=inputs=2:normalize=0[aout]"
        else:
            fc += ";[bg]anull[aout]"
    elif voiced:
        fc += ";[voice]anull[aout]"
    final = wd / "final.mp4"
    if fc:
        cmd += ["-filter_complex", fc, "-map", "0:v", "-map", "[aout]", "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k", "-t", f"{total:.3f}", str(final)]
    else:
        cmd += ["-c", "copy", str(final)]
    subprocess.run(cmd, check=True)
    (wd / "_subs.mp4").unlink(missing_ok=True)
    print(f"[film] FINAL {total:.1f}s, {len(voiced)} voice lines, music={'yes' if music else 'no'} -> {final}")
    return final
