"""mac16-film - make a film on a 16 GB Mac.

  mac16-film plan  "story text or path/to/story.txt" --seconds 30 --aspect 9:16
  mac16-film voice                # Hindi narration per shot; shots re-timed to the voice
  mac16-film keys                 # character sheets + one keyframe per shot (Gemini, with QA)
  mac16-film render               # chained Turbo-720 chunks -> film_out/film.mp4
  mac16-film final [--music x.mp3]# voice + ducked music + subtitles -> film_out/final.mp4
  mac16-film all "story" ...      # everything, in order

Options: --film film.json  --out film_out  --seed 42  --lang "Hindi (Devanagari script)"
Test without the model: MAC16_FAKE=1 mac16-film render
"""
import argparse
from pathlib import Path

from . import assemble, compiler, keyframes, render, voice


def main():
    ap = argparse.ArgumentParser(prog="mac16-film")
    ap.add_argument("cmd", choices=["plan", "voice", "keys", "render", "final", "all"])
    ap.add_argument("story", nargs="?")
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--aspect", default="9:16", choices=["9:16", "16:9"])
    ap.add_argument("--film", default="film.json")
    ap.add_argument("--out", default="film_out")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lang", default="Hindi (Devanagari script)")
    ap.add_argument("--music", default=None)
    a = ap.parse_args()

    if a.cmd in ("plan", "all"):
        if not a.story:
            ap.error("story text (or a .txt path) needed")
        p = Path(a.story)
        story = p.read_text() if p.suffix == ".txt" and p.exists() else a.story
        compiler.compile_script(story, a.seconds, a.aspect, a.film, a.lang)
    if a.cmd in ("voice", "all"):
        voice.build(a.film, a.out)
    if a.cmd in ("keys", "all"):
        keyframes.build(a.film, a.out)
    if a.cmd in ("render", "all"):
        render.render(a.film, a.out, a.seed)
    if a.cmd in ("final", "all"):
        assemble.build(a.film, a.out, music=a.music)


if __name__ == "__main__":
    main()
