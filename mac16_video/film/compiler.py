"""Shot compiler: free-text story -> film.json (characters, style, shots with continuity)."""
import json
from pathlib import Path

from . import gemini

SCHEMA_TMPL = """Return JSON only:
{
 "title": str,
 "aspect": "9:16" or "16:9",
 "style": "one line: film look, lens, light, palette (applies to every shot)",
 "characters": [{"id": "short_id", "look": "face, age, body, hair, exact outfit and colours - identical every shot"}],
 "shots": [{
   "id": "s1",
   "duration": seconds (1.5 - 6),
   "characters": ["short_id"],
   "keyframe": "the FIRST frame as a still photo: who, where, pose, framing, camera angle",
   "motion": "what moves in this shot: one clear action + one camera move, present tense",
   "continuity": "what must stay the same as the previous shot (place, light, props)",
   "narration": "spoken line for this shot in {lang} (natural, short; empty string if silent)"
 }]
}"""

RULES = """Rules:
- Each shot = ONE action and ONE camera move (small video models fail on multi-step actions).
- Prefer slow, readable motion: walk, turn, look, raise hand, wind, cloth, water, dolly, orbit.
- Avoid: fast fights, many people touching, hands doing fine work, text on screen.
- Keep the same characters' look text word-for-word in every shot.
- Shots are continuous: each "keyframe" must show the pose/position where the PREVIOUS shot's motion ended
  (if shot 1 ends with him starting to stand, shot 2's keyframe shows him half-risen, not already walking).
- Big body motion (stand up, turn around, walk) => camera "static" or "slow push-in". Never combine a big
  body motion with a tilt/arc/orbit: small video models then stretch or grow the body.
- Never use words like "rise to full stature", "grow", "tower", "giant" unless the character really changes size.
- Count limbs/tails/props explicitly in "look" (e.g. "one long tail") so they are not duplicated.
- Total duration must match the requested length."""


def compile_script(story, seconds=30, aspect="9:16", out="film.json", lang="Hindi (Devanagari script)"):
    narr = ("- Narration: about 2.3 words per second of shot, so the voice fits the shot length. "
            "Simple spoken language, no stage directions.")
    prompt = (f"You are a film director planning shots for a {seconds}-second AI film, aspect {aspect}.\n"
              f"Story:\n{story}\n\n{RULES}\n{narr}\n\n{SCHEMA_TMPL.replace('{lang}', lang)}")
    film = gemini.text_json(prompt)
    film.setdefault("aspect", aspect)
    Path(out).write_text(json.dumps(film, indent=2, ensure_ascii=False))
    total = sum(float(s.get("duration", 3)) for s in film["shots"])
    print(f"[film] {len(film['shots'])} shots, {total:.1f}s -> {out}")
    return film
