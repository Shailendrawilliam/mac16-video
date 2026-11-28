# --interpolate: RIFE 4.25 in MLX (28 Nov 2026, M5 16 GB)

Model: Practical-RIFE IFNet 4.25 (MIT, hzwer), own MLX implementation (`mac16_video/post/rife.py`),
weights mlx-community/RIFE-4.25 (official flownet.pkl converted, fp32, 5.66 M params). Strict weight load.

## Fidelity: rebuild held-out frames of a native render
Native turbo720 81f clip (seed 42): keep the 41 even frames, rebuild the 40 odd ones, compare with the real ones.
`scripts/bench_post.py interp bench_out/cool/cool_0.mp4`

| Method | PSNR | SSIM | Sharpness vs real |
|---|---|---|---|
| RIFE 4.25 | **34.34 dB** | **0.9233** | 0.82x |
| Linear blend of neighbours | 31.19 dB | 0.8912 | 0.59x |
| Duplicate previous frame | 27.27 dB | 0.8322 | 1.08x |

RIFE: 221 ms/frame at 704x1280 (40 frames in 8.8 s).

## Time: 41f + RIFE vs native 81f (turbo720 704x1280, both from a GPU below 45 °C)
| Clip | Render | Post | Total |
|---|---|---|---|
| Native 81f | 190.0 s | — | 190.0 s |
| 41f + `--interpolate` -> 81f | 84.5 s (incl. 9.6 s RIFE) | | **88.1 s (2.2x faster)** |

Face QA vs reference: interpolated median 0.774, 0/81 bad; native 81f median 0.756, 0/81 bad.
At the largest-motion interpolated frame (head turn) there is no ghosting; skin texture is slightly softer.

## What it is not
Interpolation adds in-between frames, not new motion. 41f -> 81f at 24 fps plays the same 1.7 s of motion
over 3.4 s (2x slow motion). A native 81f render has 3.4 s of real-speed motion. `MAC16_INTERP_FPS=double`
writes 48 fps instead (same 1.7 s, smoother). For Dodger's 1.25x ping-pong slow-mo this replaces frame repeats
with real in-betweens.
