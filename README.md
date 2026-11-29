# mac16-video

**AI video generation tuned for 16 GB Apple Silicon Macs.**

A thin optimization layer on top of [mlx-video](https://github.com/Blaizzy/mlx-video)
that runs Wan2.1 text-to-video on a 16 GB MacBook without heavy swapping.

Tested on: MacBook Air M5, 16 GB unified memory, 512 GB SSD.

## Results (Wan2.1 T2V 1.3B, 832x480, 33 frames, 10 steps)

| | mlx-video | mac16-video | How |
|---|---|---|---|
| **End-to-end peak memory** | 25.7 GB | **13.1 GB** | All of the below |
| **End-to-end time** | 401 s | **220 s** | Less swap, faster VAE |
| T5 text encoder peak | ~22.7 GB | 2.1 GB | Layer-by-layer streaming (float32, exact) + prompt cache |
| VAE decode peak | 19.2 GB | 5.7 GB | Official-style causal frame-by-frame decode, bf16 |
| VAE decode time | 174 s | 32 s | Per-op eval, row-strip convs, bf16 |
| Output frames | 36 | 33 | Causal decode matches official Wan frame count |

bf16 VAE vs float32 causal VAE: **51 dB PSNR** (visually identical).
Use `MAC16_VAE_DTYPE=fp32` for exact float32 (11.2 GB VAE peak).
Full benchmark: [`benchmarks/vae_tiling.md`](benchmarks/vae_tiling.md)

## Install

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install "mac16-video[convert] @ git+https://github.com/Shailendrawilliam/mac16-video.git"
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir ./Wan2.1-T2V-1.3B
python -m mlx_video.models.wan_2.convert --checkpoint-dir ./Wan2.1-T2V-1.3B --output-dir ./wan13b-bf16
```

## Usage

```bash
mac16 "A cinematic shot of a futuristic sports car driving through a neon city at night"
mac16 "ocean waves at sunset, cinematic" --steps 20 --seed 42 --output-path waves.mp4
```

Defaults: 832x480, 33 frames, 10 steps, model `./wan13b-bf16` (override with `MAC16_MODEL`).
Any mlx-video flag works (`--steps`, `--seed`, `--negative-prompt`, `--trim-first-frames`, ...).

VAE benchmark (captures latents once, tests decoders, checks PSNR):

```bash
mac16-bench                       # default set
mac16-bench causal causal+bf16    # specific decoders
```

## Image-to-video (Wan2.2 TI2V-5B, 8-bit) — measured on M5 16 GB

| | before (mlx-video) | mac16-video |
|---|---|---|
| Wan2.2 VAE decode peak (480x832, 41f) | 11.5 GB (causal fp32 path) / 8.3 GB tiled | **5.4 GB** |
| Wan2.2 VAE decode time | 336 s (tiled) | **33 s** |
| Transformer memory left during VAE | 5.4 GB | **0.07 GB** |
| End-to-end 480x832, 41f, 10 steps | 10.4 min, 14.0 GB | **3.2 min, 13.2 GB** |
| End-to-end 704x1280, 41f, 20 steps | - | 21.7 min, 13.5 GB |

How: causal frame-by-frame Wan2.2 VAE decode, bf16-safe fused RMS norm, cache stored as
copies (not views), transformer weights freed before the VAE, `mx.compile` off by default
(no speed difference on M5, but it pinned the weights).

```bash
MAC16_MODEL=./wan22-5b-q8 mac16 "the man looks into the camera and speaks, raises his hand" \
  --image scene.jpg --width 480 --height 832 --num-frames 41 --steps 20
```

### Turbo (4 steps) — recommended

| 704x1280, 41 frames | base 5B, 20 steps | Turbo 5B, 4 steps |
|---|---|---|
| Denoising | 19.7 min | **68 s** |
| VAE decode | 118 s | 91 s |
| End-to-end | 21.7 min | **2.7 min** |
| Peak footprint | 13.5 GB | 13.4 GB |

Turbo is trained at 704x1280. At 480x832 it breaks faces and hands, so use it only at 720p.

```bash
mac16 --preset turbo720 --image scene.jpg "the man looks into the camera and speaks, raises his right hand"
mac16 --preset base480  --image scene.jpg "..."   # fallback, ~8.5 min
```

Turbo weights: `Kijai/WanVideo_comfy` -> `Wan22-Turbo/Wan2_2-TI2V-5B-Turbo_fp16.safetensors`
(same key layout as the official checkpoint; convert with `mlx_video.models.wan_2.convert --quantize --bits 8`).

## Low-memory pass (Nov 2026) — Turbo 704x1280, 4 steps, M5 16 GB

| | peak footprint | total time |
|---|---|---|
| 41f before (Q8, causal VAE) | 13.3 GB | 156 s |
| 41f `turbo720` (Q8) now | 8.5 GB | ~80 s |
| 41f `turbo720q4` | 5.9 GB | ~73 s |
| 81f before (Q8, causal VAE) | 13.3 GB | 327 s |
| 81f `turbo720q4` | 7.0 GB | ~170 s |

What changed (times vary ±15% with heat on a fanless Air):
- **Tiny VAE (TAEHV) is the Wan2.2 default**; the 2.6 GB Wan VAE is not loaded. 35 dB PSNR vs causal,
  decode 81 s -> 1 s. `MAC16_VAE=causal` restores the old decoder.
- **MLX buffer cache capped at 0.5 GB** (`MAC16_CACHE_LIMIT_GB`): -1.4 GB footprint, ~2 s slower.
- **Compact timestep modulation** (`stages/dit_lowmem.py`): TI2V gives each token a timestep, and mlx-video
  built a float32 [L, 6, 3072] tensor (1.36 GB at 81f) per forward and per block. It now runs on the
  distinct timesteps only. DiT activations 6.5 -> 2.5 GB, **byte-identical video**. `MAC16_DIT_COMPACT=0` disables.
  `MAC16_DIT_FFN_CHUNKS=4` / `MAC16_DIT_BLOCK_EVAL=1` exist but save <0.2 GB.
- **Q4 DiT** (`scripts/requant_q4.py wan22-5b-turbo-q8 wan22-5b-turbo-q4`): 5.4 -> 2.95 GB. Faces stay clean,
  but motion differs from Q8 with the same seed. Opt-in via `--preset turbo720q4`.
- Attention slicing / tiled VAE were not needed: attention already uses the fused
  `mx.fast.scaled_dot_product_attention`, and the tiny VAE replaces tiling.

Benchmark: `scripts/bench_opt.sh <label> [flags]`; per-forward DiT memory: `scripts/dit_membench.py`.

## Wan2.2 I2V-A14B (14B, two experts) — block streaming (Nov 2026)

Wan2.2 A14B is two full 14B models (high-noise expert for t >= 900, low-noise below), 27B weights in all.
mac16 streams them: embeddings/head stay resident (~0.5 GB per expert), each of the 40 transformer blocks
is loaded from its own file, run, evaluated and dropped. Lightning 4-step LoRA is merged at conversion.

| 480x832, Lightning 4 steps, CFG 1 | peak footprint | total | video |
|---|---|---|---|
| `a14b` (Q8), 41 frames | 7.7 GB* | ~7 min | 2.6 s @16 fps |
| `a14b-q4`, 41 frames | 7.7 GB | ~7-9 min | 2.6 s |
| `a14b` (Q8), 81 frames | 9.2 GB | ~20.5 min | 5.1 s |

*Measured on Q4 after the frame-split encode fix (encode stage 8.56 -> 6.79 GB); Q8 at 41f was 9.9 GB before it.
81 frames: 10.1 -> 9.2 GB by keeping each expert unloaded until its first step (text embedding computed, then
weights dropped; cross-attn K/V built on first use) and freeing it once the next expert starts.
Reproducibility fix (all models): the streamed T5 used to draw random init values only on a prompt-cache miss,
so the same prompt + seed gave a different video on its second run. Module construction now never touches
MLX's RNG (`core/norandom.py`). Block construction never draws from MLX's RNG, so a seed gives the same video with lazy or eager loading
(streamed and non-streamed runs of the same seed use different noise, since mlx-video draws it after model setup).
Q4 vs Q8 on 14B: 33.7 dB, same motion and face; Q8 is the default (streaming makes Q8 cost only disk + ~5% time).
Compared with 5B Turbo (720p) on the same image/prompt/seed, 14B follows motion prompts better (full head turn).

Setup (~33 GB download, resumable):
```bash
scripts/download_a14b.sh      # QuantStack Q8_0 GGUF experts + lightx2v Lightning LoRA + taew2_1
scripts/setup_a14b.sh         # -> wan22-i2v-a14b-q8/ and -q4/ (GGUF -> MLX, LoRA merged, ~1 min/expert)
mac16 --preset a14b --image scene.jpg "the man turns his head and nods"
```

Pieces: `stages/dit_stream.py` (streaming model, byte-identical to the normal loader on 5B),
`scripts/convert_a14b_gguf.py` (exact Q8_0 decode, per-tensor), `stages/encode_vae21.py` (I2V-A14B
conditioning encode 25.6 -> 6.8 GB: per-chunk/per-op eval + full-res frames one at a time, exact),
`taew2_1` tiny decoder for Wan2.1 latents (29.7 dB vs causal). K-quant GGUFs (Q4_K_M) are not supported.

## Face-consistency auto-QA (`--auto-qa`)

```bash
scripts/download_qa_models.sh        # ArcFace ResNet100 (ONNX Model Zoo) + YuNet, ~261 MB, CPU only
mac16 --preset turbo720 --image scene.jpg --auto-qa "the man turns his head and nods"
mac16-qa --ref scene.jpg clip.mp4    # score existing clips
```

Every frame is compared with the reference face (`--image`, or `--qa-ref`) by ArcFace cosine similarity.
A frame is bad below `--qa-threshold` (0.6) or with no face; turned heads (landmark yaw > 0.35) use
threshold - 0.2, because ArcFace drops to ~0.45 in profile even for the same person. A clip fails when more
than `--qa-max-bad` (10%) of frames are bad and is re-rendered with seed+1, up to `--qa-retries` (2).
If no attempt passes, the best one is kept. A report is written to `<output>.qa.json`; `MAC16_QA_KEEP=1` keeps rejected attempts.

Measured (M5): ~45 ms/frame on CPU (~2 s per 41f clip). Same person: median 0.73-0.85, 0 bad frames.
Other people: median 0.03-0.41, 41/41 bad frames. QA checks identity only, not hands or backgrounds.
Details: [`benchmarks/auto_qa.md`](benchmarks/auto_qa.md).

## Hybrid draft -> final (`--draft`, `--hybrid`)

```bash
mac16 --draft  --image scene.jpg "prompt"   # 5B Turbo preview only (~2 min) + <out>_draft.mp4.final.json
mac16 --final  out_draft.mp4.final.json     # later (e.g. overnight): the 14B final of that draft
mac16 --hybrid --image scene.jpg "prompt"   # draft, then 14B final, one command
```

Draft = `turbo720` (704x1280, 24 fps), final = `a14b` (480x832, 16 fps); change with `--draft-preset` /
`--final-preset`. `--num-frames` sets the final; the draft gets the same duration (41f final -> 61f draft).
Same image, prompt and seed for both. `--auto-qa` flags apply to the final.

Measured (M5, 41f final): draft 125 s, final 531 s, total 659 s. The draft shows framing, lighting,
identity and the rough action; exact motion differs (different model). Use it to reject bad image/prompt
combinations before spending ~9 min on the 14B. Details: [`benchmarks/hybrid.md`](benchmarks/hybrid.md).

## Throttled mode (`--cool`)

`mac16 --cool ...` evaluates every DiT block and pauses 15 ms after it (`MAC16_COOL_MS` sets another pause).
Output is bit-identical. Measured on 81f turbo720: +11% time, GPU mean 87 -> 82 °C, but the peak still reaches
~98 °C; 500 ms keeps the peak under 92 °C for +36% time. Details: [`benchmarks/cool.md`](benchmarks/cool.md).

## Frame interpolation (`--interpolate`)

`mac16 ... --interpolate` doubles the frames with RIFE 4.25 (own MLX port, MIT weights) on the raw frames before
encoding: 41f -> 81f. `mac16-post in.mp4 out.mp4 --interpolate` for existing clips. Models: `scripts/download_post_models.sh`.
Measured: 41f + RIFE = 88 s vs native 81f = 190 s (2.2x faster). Held-out frames: RIFE 34.3 dB / SSIM 0.923
vs blend 31.2 dB / 0.891. Same fps = 2x slow motion (no new motion); `MAC16_INTERP_FPS=double` keeps duration at 48 fps.
Details: [`benchmarks/interpolate.md`](benchmarks/interpolate.md).

## Super-resolution (`--upscale WxH`)

`mac16 ... --upscale 704x1280` runs Real-ESRGAN general-x4v3 (own MLX port, BSD-3 weights) on the raw frames:
x4, then area downscale to WxH. `MAC16_UPSCALE_DENOISE` (default 0.2) trades smoothness for texture;
`MAC16_UPSCALER=lanczos` uses Lanczos + unsharp instead (~free). Also `mac16-post in.mp4 out.mp4 --upscale WxH`.
Measured (41f): turbo 480x832 + ESRGAN 54 s vs native 704x1280 77 s (-30%); ESRGAN is 484 ms/frame.
Fidelity (720 -> 480 -> 720): ESRGAN 37.6 dB vs Lanczos+unsharp 41.5 dB at equal sharpness.
Best use: 480p-native models (a14b). Details: [`benchmarks/upscale.md`](benchmarks/upscale.md).

## Overnight batches (`mac16-batch`)

```bash
mac16-batch jobs.json            # sequential, under caffeinate -dims, --cool added to every job
mac16-batch jobs.json --resume   # skip jobs whose output exists; --no-cool for full speed
```

`jobs.json` is an array of `{"image", "prompt", "output", "flags"}` (`image` optional, `flags` a list or a
string; relative paths are relative to `jobs.json`). Each job runs in its own process with its log in
`<output>.log`; a failed job is recorded and the batch continues. `batch_report.json` (rewritten after every job)
holds pass/fail, seconds, exit code, the last log lines of failures and, for `--auto-qa` jobs, the ArcFace scores
from `<output>.qa.json`. Exit code 1 if any job failed.

## Roadmap

- [x] Streaming T5 encoder + prompt cache
- [x] Per-stage memory profiling
- [x] Causal low-memory VAE decode (bf16 default)
- [x] `mac16` command with sensible defaults
- [x] Wan2.2 TI2V-5B (text + image to video)
- [x] Layer streaming for 14B models (Wan2.2 I2V-A14B)
- [x] 4-step Turbo image-to-video at 720p
- [ ] Simple UI + job queue for overnight batches

## Credits

Built on [mlx-video](https://github.com/Blaizzy/mlx-video) (MIT) and
[Wan2.1](https://github.com/Wan-Video/Wan2.1) (Apache 2.0).

## License

Apache-2.0
