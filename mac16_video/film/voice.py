"""Audio-first timing: speak every shot's narration FIRST, then stretch each shot to fit its voice.
Rendering then makes exactly the frames the story needs - voice and picture can never drift apart.

TTS order: edge-tts (free, natural Hindi neural voices, needs internet) -> macOS `say` (offline).
"""
import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
EDGE_VOICE = os.environ.get("MAC16_VOICE", "hi-IN-MadhurNeural")  # female: hi-IN-SwaraNeural
SAY_VOICE = os.environ.get("MAC16_SAY_VOICE", "Lekha")              # macOS Hindi voice
PAD = 0.35  # seconds of breathing room after each line


def _duration(path):
    out = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True).stderr
    for line in out.splitlines():
        if "Duration:" in line:
            h, m, s = line.split("Duration:")[1].split(",")[0].strip().split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    raise RuntimeError(f"cannot read duration of {path}")


def _edge(text, out, rate):
    import edge_tts
    asyncio.run(edge_tts.Communicate(text, EDGE_VOICE, rate=rate).save(str(out)))


def _say(text, out):
    aiff = out.with_suffix(".aiff")
    subprocess.run(["say", "-v", SAY_VOICE, "-o", str(aiff), text], check=True)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(aiff), str(out)], check=True)
    aiff.unlink(missing_ok=True)


def tts(text, out, rate="+0%"):
    if os.environ.get("MAC16_FAKE") == "1":  # test: 0.4 s per word of tone
        secs = max(0.5, 0.4 * len(text.split()))
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        f"sine=frequency=330:duration={secs}", str(out)], check=True)
        return "fake"
    try:
        _edge(text, out, rate); return "edge-tts"
    except Exception as e:
        if not shutil.which("say"):
            raise SystemExit(f"TTS failed ({e}); install edge-tts: .venv/bin/python -m ensurepip && "
                             f".venv/bin/python -m pip install edge-tts")
        print(f"[film] edge-tts unavailable ({type(e).__name__}) - using macOS say")
        _say(text, out); return "say"


def build(film_path="film.json", workdir="film_out", max_shot=8.0):
    """Make voice/<shot>.mp3, then set each shot's duration = max(planned, voice + PAD)."""
    fp = Path(film_path)
    film = json.loads(fp.read_text())
    vd = Path(workdir) / "voice"; vd.mkdir(parents=True, exist_ok=True)
    for s in film["shots"]:
        text = (s.get("narration") or "").strip()
        if not text:
            s.pop("voice", None); continue
        out = vd / f"{s['id']}.mp3"
        if not out.exists():
            engine = tts(text, out)
            print(f"[film] voice {s['id']} ({engine})")
        d = _duration(out)
        if d + PAD > max_shot:  # too long for one shot: speak faster instead of stretching forever
            tts(text, out, rate=f"+{min(40, int((d + PAD) / max_shot * 100 - 100) + 5)}%")
            d = _duration(out)
        s["voice"] = str(out)
        s["voice_secs"] = round(d, 2)
        s["duration"] = round(max(float(s.get("duration", 3)), d + PAD), 2)
    fp.write_text(json.dumps(film, indent=2, ensure_ascii=False))
    total = sum(float(s["duration"]) for s in film["shots"])
    print(f"[film] voice ready, shots re-timed to the voice: {total:.1f}s total")
