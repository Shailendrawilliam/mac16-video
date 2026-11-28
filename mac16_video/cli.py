"""mac16-video CLI: mlx-video Wan generation with 16 GB-friendly patches.

Usage:
  mac16 "your prompt"                      # 832x480, 33 frames, 10 steps
  mac16 "your prompt" --steps 20 --seed 42 # any mlx-video flag works

Env options:
  MAC16_MODEL=./wan13b-bf16    model dir (default)
  MAC16_VAE=causal|original    VAE decoder (default causal for Wan2.1)
  MAC16_VAE_DTYPE=bf16|fp32    VAE precision (default bf16, ~51 dB vs fp32)
  MAC16_TILING=sp:spov:tf:tfov custom tiling (original VAE only)
  MAC16_SAVE_LATENTS=path      save latents before VAE decode
"""
import atexit
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_video.models.wan_2.generate as gen

from mac16_video.core.memory import active_gb, cache_gb, peak_gb, reset_peak
from mac16_video.stages import encode_text as et


def _defaults():
    return {
        "--model-dir": os.environ.get("MAC16_MODEL", "./wan13b-bf16"),
        "--width": "832",
        "--height": "480",
        "--num-frames": "33",
        "--steps": "10",
        "--output-path": f"mac16_{time.strftime('%Y%m%d_%H%M%S')}.mp4",
    }


PRESETS = {
    # M5 16 GB, 704x1280, 41f, tiny VAE + 0.5 GB cache cap: 79 s, 10.15 GB. Turbo breaks faces/hands at 480p.
    "turbo720": {"--model-dir": os.environ.get("MAC16_TURBO_MODEL", "./wan22-5b-turbo-q8"),
                 "--width": "704", "--height": "1280", "--num-frames": "41",
                 "--steps": "4", "--guide-scale": "1"},
    # same, Q4 DiT (scripts/requant_q4.py from Q8): 73 s, 7.8 GB. Faces clean; motion differs from Q8.
    "turbo720q4": {"--model-dir": os.environ.get("MAC16_TURBO_Q4_MODEL", "./wan22-5b-turbo-q4"),
                   "--width": "704", "--height": "1280", "--num-frames": "41",
                   "--steps": "4", "--guide-scale": "1"},
    # base Wan2.2 5B: 480x832, 41f, 20 steps -> 8.5 min. Fallback when Turbo misbehaves.
    # Wan2.2 I2V-A14B, Lightning 4-step LoRA merged, Q8 (Q4 only ~5% faster), block-streamed (scripts/convert_a14b_gguf.py).
    # Lightning settings: 4 steps, CFG 1, euler, shift 5 (2 high-noise + 2 low-noise steps).
    "a14b": {"--model-dir": os.environ.get("MAC16_A14B_MODEL", "./wan22-i2v-a14b-q8"),
             "--width": "480", "--height": "832", "--num-frames": "41",
             "--steps": "4", "--guide-scale": "1", "--shift": "5", "--scheduler": "euler"},
    "a14b-q4": {"--model-dir": os.environ.get("MAC16_A14B_Q4_MODEL", "./wan22-i2v-a14b-q4"),
                "--width": "480", "--height": "832", "--num-frames": "41",
                "--steps": "4", "--guide-scale": "1", "--shift": "5", "--scheduler": "euler"},
    "base480": {"--model-dir": os.environ.get("MAC16_I2V_MODEL", "./wan22-5b-q8"),
                "--width": "480", "--height": "832", "--num-frames": "41", "--steps": "20"},
}


def _apply_preset(argv):
    if "--preset" not in argv:
        return argv
    i = argv.index("--preset")
    name = argv[i + 1] if i + 1 < len(argv) else ""
    argv = argv[:i] + argv[i + 2:]
    if name not in PRESETS:
        raise SystemExit(f"unknown preset '{name}'. Use: {', '.join(PRESETS)}")
    for k, v in PRESETS[name].items():
        if k not in argv:
            argv += [k, v]
    print(f"[mac16] preset {name}")
    return argv


def _with_defaults(argv):
    argv = _apply_preset(argv)
    if "--prompt" not in argv:
        # find the first positional token (not a flag and not a flag's value)
        bool_flags = {"--no-compile", "--no-negative-prompt", "--debug-latents"}
        two_value = {"--lora", "--lora-high", "--lora-low"}
        i = 0
        while i < len(argv):
            t = argv[i]
            if t.startswith("--"):
                i += 1 if t in bool_flags else 3 if t in two_value else 2
                continue
            argv = ["--prompt", t] + argv[:i] + argv[i + 1:]
            break
    for k, v in _defaults().items():
        if k not in argv:
            argv += [k, v]
    # mx.compile gave no speed-up on M5 (143.5 s vs 144.8 s) but pins transformer weights
    if os.environ.get("MAC16_COMPILE") != "1" and "--no-compile" not in argv:
        argv += ["--no-compile"]
    return argv


def _stage(name, fn):
    def w(*a, **k):
        print(f"[mac16] prev stage peak {peak_gb():.2f} GB | now active {active_gb():.2f} GB, cache {cache_gb():.2f} GB -> start {name}")
        reset_peak()
        return fn(*a, **k)
    return w


_MODELS = []


def _track(fn):
    def w(*a, **k):
        m = fn(*a, **k)
        _MODELS.append(m)
        return m
    return w


def _maybe_stream(fn):
    """Sharded model dir (<name>/base.safetensors + block_NN) -> block-streaming DiT."""
    def w(path, config, quantization=None, loras=None):
        from mac16_video.stages import dit_stream
        if dit_stream.shard_dir(path):
            return dit_stream.load_streaming(path, config, quantization, loras)
        return fn(path, config, quantization, loras=loras)
    return w


def _free_models():
    """mlx-video keeps the transformer alive via a loop variable; empty its weights."""
    import gc
    from mlx.utils import tree_map
    for m in _MODELS:
        try:
            if hasattr(m, "_compiled"):
                del m._compiled
            m.update(tree_map(lambda p: mx.zeros((0,), dtype=p.dtype), m.parameters()))
        except Exception as e:
            print(f"[mac16] could not free model weights: {e}")
    _MODELS.clear()
    gc.collect()
    mx.clear_cache()
    print(f"[mac16] transformer weights freed -> active {active_gb():.2f} GB")


class _TinyVAE:
    """Stands in for the 2.6 GB Wan2.2 VAE: generate.py only calls decode_tiled / decode / __call__."""
    def __init__(self, f):
        self.decode_tiled = self.decode = f

    def __call__(self, z, *a, **k):
        return self.decode(z)


def _causal_vae(fn):
    def w(path, config=None, *a, **k):
        _free_models()
        zdim = getattr(config, "vae_z_dim", 16)
        # Wan2.2: TAEHV tiny decoder by default (35 dB PSNR vs causal, 3 s vs 81 s at 720p/41f)
        # A14B (dim 5120, Wan2.1 VAE): taew2_1 tiny decoder by default (29.7 dB vs causal, ~2 s)
        big21 = zdim == 16 and getattr(config, "dim", 0) >= 5120
        mode = os.environ.get("MAC16_VAE", "tiny" if zdim == 48 or big21 else "causal")
        if mode in ("tiny", "tiny_super") and zdim == 48:
            from mac16_video.stages.decode_tiny import decode_tiny
            print(f"[mac16] tiny VAE decode ({mode}, TAEHV), full VAE not loaded")
            return _TinyVAE(lambda z, *aa, **kk: decode_tiny(z, mode))
        if mode == "tiny" and zdim == 16:
            from mac16_video.stages.decode_tiny import decode_tiny21
            print("[mac16] tiny VAE decode (taew2_1, TAEHV), full VAE not loaded")
            return _TinyVAE(lambda z, *aa, **kk: decode_tiny21(z))
        vae = fn(path, config, *a, **k)
        if mode != "causal":
            return vae
        from mac16_video.stages.decode_vae import to_bf16
        dtype = os.environ.get("MAC16_VAE_DTYPE", "bf16")
        if zdim == 16:
            from mac16_video.stages.decode_vae import decode_causal as dec
        elif zdim == 48:
            from mac16_video.stages.decode_vae22 import decode_causal22 as dec
        else:
            return vae
        if dtype == "bf16":
            to_bf16(vae)
        f = lambda z, *aa, **kk: dec(vae, z)
        object.__setattr__(vae, "decode_tiled", f)
        object.__setattr__(vae, "decode", f)
        print(f"[mac16] causal low-memory VAE (Wan{'2.1' if zdim == 16 else '2.2'}, {dtype})")
        return vae
    return w


def _capture(fn):
    def w(*a, **k):
        vae = fn(*a, **k)
        path = os.environ.get("MAC16_SAVE_LATENTS")
        if path:
            done = {"v": False}
            for m in ("decode_tiled", "decode"):
                orig = getattr(vae, m, None)
                if orig is None:
                    continue

                def saver(z, *aa, _o=orig, **kk):
                    if not done["v"]:
                        mx.save_safetensors(path, {"z": z})
                        done["v"] = True
                        print(f"[mac16] latents saved -> {path}")
                    return _o(z, *aa, **kk)
                object.__setattr__(vae, m, saver)
        return vae
    return w


def _pop_flag(argv, name, has_value=True, default=None):
    if name not in argv:
        return argv, default
    i = argv.index(name)
    if not has_value:
        return argv[:i] + argv[i + 1:], True
    if i + 1 >= len(argv):
        raise SystemExit(f"{name} needs a value")
    return argv[:i] + argv[i + 2:], argv[i + 1]


def _set_flag(argv, name, value):
    argv = list(argv)
    if name in argv:
        argv[argv.index(name) + 1] = str(value)
    else:
        argv += [name, str(value)]
    return argv


def _flag(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def _run_child(argv):
    """One generation in a fresh process (clean MLX memory between attempts)."""
    import subprocess
    r = subprocess.run([sys.executable, "-m", "mac16_video.cli"] + argv)
    if r.returncode != 0:
        raise SystemExit(f"[mac16] generation failed (exit {r.returncode})")


def _auto_qa(argv):
    """--auto-qa: render, score every frame with ArcFace vs. the reference face, re-render with the
    next seed when too many frames fall below the threshold. Keeps the best attempt if none passes."""
    import json
    import random
    import shutil
    argv, _ = _pop_flag(argv, "--auto-qa", has_value=False)
    argv, thr = _pop_flag(argv, "--qa-threshold", default="0.6")
    argv, retries = _pop_flag(argv, "--qa-retries", default="2")
    argv, max_bad = _pop_flag(argv, "--qa-max-bad", default="0.1")
    argv, ref = _pop_flag(argv, "--qa-ref")
    thr, retries, max_bad = float(thr), int(retries), float(max_bad)
    argv = _with_defaults(argv)
    ref = ref or _flag(argv, "--image")
    if not ref:
        raise SystemExit("[mac16] --auto-qa needs --image or --qa-ref (the reference face)")
    from mac16_video.qa import FaceQA, verdict
    qa = FaceQA(ref)  # fails fast if the reference has no detectable face
    seed = int(_flag(argv, "--seed") or -1)
    if seed < 0:
        seed = random.randint(0, 2**31 - 1)
    out = Path(_flag(argv, "--output-path"))
    attempts, best = [], None
    for k in range(retries + 1):
        s = seed + k
        tmp = out.with_name(f"{out.stem}.qa{k}{out.suffix}")
        print(f"[mac16-qa] attempt {k + 1}/{retries + 1}, seed {s}")
        _run_child(_set_flag(_set_flag(argv, "--seed", s), "--output-path", tmp))
        r = verdict(qa.score_video(tmp), thr, max_bad)
        r.update(seed=s, file=str(tmp))
        attempts.append(r)
        print(f"[mac16-qa] seed {s}: {'PASS' if r['passed'] else 'FAIL'} median {r['median']} min {r['min']} "
              f"bad {r['bad_frames']}/{r['frames']} (no face {r['no_face_frames']}, turned {r['turned_frames']})")
        if best is None or (r["bad_fraction"], -(r["median"] or 0)) < (best["bad_fraction"], -(best["median"] or 0)):
            best = r
        if r["passed"]:
            break
    shutil.move(best["file"], out)
    keep = os.environ.get("MAC16_QA_KEEP") == "1"
    for r in attempts:
        if r is not best and not keep and Path(r["file"]).exists():
            os.remove(r["file"])
    report = {"output": str(out), "passed": best["passed"], "seed": best["seed"], "reference": ref,
              "attempts": [{k: v for k, v in r.items() if k != "bad_frame_index"} for r in attempts]}
    Path(f"{out}.qa.json").write_text(json.dumps(report, indent=2))
    print(f"[mac16-qa] {'PASSED' if best['passed'] else 'NO ATTEMPT PASSED, kept best'}: seed {best['seed']} "
          f"-> {out} (report {out}.qa.json)")


def main():
    argv = sys.argv[1:]
    if "--auto-qa" in argv:
        return _auto_qa(argv)
    sys.argv = [sys.argv[0]] + _with_defaults(argv)
    lim = os.environ.get("MAC16_CACHE_LIMIT_GB", "0.5")
    if lim is not None:
        # MLX keeps freed buffers in a cache that counts toward the process footprint
        (getattr(mx, "set_cache_limit", None) or mx.metal.set_cache_limit)(int(float(lim) * 1e9))
        print(f"[mac16] MLX buffer cache limit {lim} GB")
    from mac16_video.stages import dit_lowmem
    print(f"[mac16] low-memory DiT {dit_lowmem.apply()}")
    gen.load_t5_encoder = et.load_streaming_t5
    gen.encode_text = et.encode_text
    gen.load_wan_model = _stage("load_wan_model", _track(_maybe_stream(gen.load_wan_model)))
    from mac16_video.stages import encode_vae21
    encode_vae21.apply()  # per-chunk Wan2.1 VAE encode (I2V-A14B conditioning), exact
    gen.load_vae_decoder = _stage("load_vae_decoder",
                                  _capture(_causal_vae(gen.load_vae_decoder)))
    spec = os.environ.get("MAC16_TILING")
    if spec:
        from mlx_video.models.ltx_2.video_vae.tiling import TilingConfig
        from mac16_video.core.tiling import make_cfg
        cfg = make_cfg(*map(int, spec.split(":")))
        TilingConfig.auto = classmethod(lambda cls, *a, **k: cfg)
        print(f"[mac16] custom tiling {spec}")
    atexit.register(lambda: print(f"[mac16] last stage peak {peak_gb():.2f} GB"))
    gen.main()


if __name__ == "__main__":
    main()
