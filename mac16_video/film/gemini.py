"""Tiny Gemini REST client (no SDK). Key: GEMINI_API_KEY or Dodger's saved key."""
import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

DODGER_DB = Path.home() / "Projects/dodger_ai_studio/server/data/database.json"
_CACHE = {}


def _list_models():
    if "models" not in _CACHE:
        req = urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                                     headers={"x-goog-api-key": api_key()})
        with urllib.request.urlopen(req, timeout=30) as r:
            _CACHE["models"] = [m["name"].split("/")[-1] for m in json.load(r).get("models", [])
                                if "generateContent" in m.get("supportedGenerationMethods", [])]
    return _CACHE["models"]


def _pick(env, want_image):
    """Env override, else newest available flash model of the right kind (names change often)."""
    if os.environ.get(env):
        return os.environ[env]
    names = [n for n in _list_models() if "flash" in n and ("image" in n) == want_image
             and not any(x in n for x in ("tts", "live", "audio", "embedding", "lite", "thinking"))]
    if not names:
        raise SystemExit(f"No Gemini {'image' if want_image else 'text'} model found; set {env}")
    stable = [n for n in names if "preview" not in n and "exp" not in n] or names
    return sorted(stable, key=lambda n: [int(x) if x.isdigit() else 0 for x in n.replace("-", ".").split(".")])[-1]


def text_model():
    return _pick("MAC16_GEMINI_TEXT", False)


def image_model():
    return _pick("MAC16_GEMINI_IMAGE", True)


def api_key():
    k = os.environ.get("GEMINI_API_KEY", "")
    if not k and DODGER_DB.exists():
        k = json.load(open(DODGER_DB)).get("settings", {}).get("geminiApiKey", "")
    if not k:
        raise SystemExit("No Gemini key: set GEMINI_API_KEY or save it in Dodger settings")
    return k.strip()


def _call(model, body, timeout=180):
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key()})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Gemini {model} -> HTTP {e.code}: {e.read().decode()[:300]}")


def text_json(prompt):
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.7}}
    resp = _call(text_model(), body)
    return json.loads(resp["candidates"][0]["content"]["parts"][0]["text"])


def image(prompt, refs=(), aspect="9:16"):
    """Generate one image; refs = paths of reference images (character sheets, previous keyframe)."""
    parts = []
    for p in refs:
        p = Path(p)
        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        parts.append({"inline_data": {"mime_type": mime, "data": base64.b64encode(p.read_bytes()).decode()}})
    parts.append({"text": prompt})
    body = {"contents": [{"parts": parts}],
            "generationConfig": {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": aspect}}}
    resp = _call(image_model(), body)
    for part in resp["candidates"][0]["content"]["parts"]:
        blob = part.get("inline_data") or part.get("inlineData")
        if blob:
            return base64.b64decode(blob["data"])
    raise RuntimeError("Gemini returned no image")


def vision_json(prompt, images):
    """Ask the text model about one or more images; returns parsed JSON."""
    parts = []
    for p in images:
        p = Path(p)
        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        parts.append({"inline_data": {"mime_type": mime, "data": base64.b64encode(p.read_bytes()).decode()}})
    parts.append({"text": prompt})
    body = {"contents": [{"parts": parts}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0}}
    resp = _call(text_model(), body)
    return json.loads(resp["candidates"][0]["content"]["parts"][0]["text"])
