# --upscale: Real-ESRGAN general-x4v3 in MLX (28 Nov 2026, M5 16 GB)

Model: Real-ESRGAN SRVGGNetCompact x4 (xinntao, BSD-3), own MLX implementation (`mac16_video/post/esrgan.py`),
weights mlx-community/Real-ESRGAN-general-x4v3 (+ wdn variant), fp16, 1.21 M params. x4 then area downscale.
Port check: zero pixel offset and matching mean colour vs reference.

## Fidelity: native 704x1280 frames -> 480x832 -> 704x1280 (41 frames)
| Method | PSNR | SSIM | Sharpness vs native | Time |
|---|---|---|---|---|
| Real-ESRGAN, denoise 1.0 (upstream model alone) | 36.05 dB | 0.9352 | 0.70x | 484 ms/frame |
| Real-ESRGAN, denoise 0.2 (default) | 37.62 dB | 0.9497 | 0.65x | 484 ms/frame |
| Lanczos | 42.43 dB | 0.9782 | 0.27x | <5 ms |
| Lanczos + unsharp 5:5:0.6 (Dodger's compositor) | **41.51 dB** | **0.9777** | **0.64x** | <5 ms |

Denoise sweep (11 frames): 1.0 -> 35.96 dB, 0.5 -> 37.13, 0.2 -> 37.49, 0.0 -> 37.44. At 1.0 skin turns waxy
(pores removed); 0.2 keeps more texture and scores best, so it is the default (`MAC16_UPSCALE_DENOISE`).

## Time: turbo at 480x832 + upscale vs native 704x1280 (41f, seed 42, GPU below 45 °C)
| Pipeline | Denoise | Upscale | Total (wall) |
|---|---|---|---|
| Native turbo720 704x1280 | 67.0 s | — | 76.8 s |
| turbo 480x832 + Real-ESRGAN | 24.7 s | 20.3 s | **53.8 s (-30%)** |
| turbo 480x832 + Lanczos+unsharp (`MAC16_UPSCALER=lanczos`) | ~25 s | 0.2 s | ~34 s (-56%) |

Face QA: native median 0.767, 480+ESRGAN 0.862, both 0/41 bad.

## Verdict
- On real 480p renders ESRGAN looks cleaner and smoother (slightly airbrushed); Lanczos+unsharp keeps grain and
  texture but over-sharpens bright edges. Neither matches the native 720p render: rendering at 480p changes
  the content, not just the resolution, and Turbo is trained at 704x1280 (faces/hands can break at 480p).
- ESRGAN costs 20 s per 41f clip and is less faithful than the near-free Lanczos+unsharp at equal sharpness.
- Use `--upscale` for 480x832-native models (a14b 14B, base480) when a clean 704x1280/1080x1920 master is wanted.
  For speed with Turbo, native 720p remains the quality reference.
