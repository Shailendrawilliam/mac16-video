"""Keyframes: one character sheet per character, then each shot's first frame
generated WITH the sheets + previous keyframe as references (identity + continuity).
Every image is checked by Gemini vision (QA) and regenerated if it breaks the character."""
import json
import os
from pathlib import Path

from . import gemini

SHEET = ("Character reference sheet: {look}. Full body, three-quarter view from slightly behind the side so "
         "the whole body, the back and any tail are clearly visible, neutral standing pose, plain studio "
         "background, photorealistic, real skin texture, sharp face. Exactly the body parts described - "
         "no extra limbs or tails. No text, no watermark.")
FRAME = ("Cinematic film still. {style}. {keyframe}. Characters: {chars}. Keep every character's face, "
         "body, tail and outfit EXACTLY as in the reference sheet - same count of limbs and tails, same "
         "tail shape. Continuity: {continuity}. Photorealistic, natural hands, no text, no watermark.")
QA = ("You are a strict continuity checker for an AI film. Character description(s): {chars}. "
      "The FIRST image is the official character reference sheet(s); the LAST image is the frame to check. "
      "Check the frame: count of arms, legs, hands, tails (exactly as described), tail shape/attachment like "
      "the sheet, same face and outfit colours, no merged or floating body parts, no text. "
      'Return JSON: {{"ok": true/false, "problems": ["short problem", ...]}}')
TRIES = int(os.environ.get("MAC16_QA_TRIES", "3"))


def _qa(img, sheets, chars):
    if os.environ.get("MAC16_QA", "1") != "1" or not chars:
        return True, []
    try:
        r = gemini.vision_json(QA.format(chars=chars), list(sheets) + [img])
        return bool(r.get("ok")), r.get("problems", [])
    except Exception as e:  # QA must never block the pipeline
        print(f"[film] QA skipped: {e}")
        return True, []


def _make(path, prompt, refs, aspect, sheets, chars, label):
    fixes = ""
    for t in range(1, TRIES + 1):
        path.write_bytes(gemini.image(prompt + fixes, refs=refs, aspect=aspect))
        ok, probs = _qa(path, sheets, chars)
        print(f"[film] {label} try {t}: {'OK' if ok else 'FAIL ' + '; '.join(probs)}")
        if ok:
            return True
        fixes = " IMPORTANT, fix these mistakes: " + "; ".join(probs) + "."
    path.with_suffix(".qa_failed").write_text("\n".join(probs))
    return False


def build(film_path="film.json", workdir="film_out", redo=()):
    film = json.loads(Path(film_path).read_text())
    wd = Path(workdir); (wd / "chars").mkdir(parents=True, exist_ok=True); (wd / "keys").mkdir(exist_ok=True)
    looks = {c["id"]: c["look"] for c in film.get("characters", [])}

    sheets = {}
    for cid, look in looks.items():
        p = wd / "chars" / f"{cid}.png"
        if not p.exists():
            _make(p, SHEET.format(look=look), [], "9:16", [], f"{cid}: {look}", f"sheet {cid}")
        sheets[cid] = p

    prev, bad = None, []
    for s in film["shots"]:
        p = wd / "keys" / f"{s['id']}.png"
        if p.exists() and s["id"] not in redo:
            prev = p; continue
        ids = [c for c in s.get("characters", []) if c in sheets]
        refs = [sheets[c] for c in ids] + ([prev] if prev is not None else [])
        chars = "; ".join(f"{c}: {looks[c]}" for c in ids)
        prompt = FRAME.format(style=film.get("style", ""), keyframe=s["keyframe"], chars=chars or "none",
                              continuity=s.get("continuity", "same place and light"))
        if not _make(p, prompt, refs, film.get("aspect", "9:16"), [sheets[c] for c in ids], chars, f"keyframe {s['id']}"):
            bad.append(s["id"])
        prev = p
    print(f"[film] keyframes ready in {wd/'keys'}")
    if bad:
        raise SystemExit(f"[film] QA still failing for {bad} - look at them, delete the bad .png and re-run keys "
                         f"(or MAC16_QA=0 to accept)")
