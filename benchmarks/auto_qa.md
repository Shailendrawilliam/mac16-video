# Face-consistency auto-QA — calibration (28 Nov 2026, M5 16 GB)

Models: ArcFace ResNet100 (`arcfaceresnet100-8.onnx`, ONNX Model Zoo, listed Apache-2.0) + YuNet 2023mar
(OpenCV Zoo, MIT), run by OpenCV dnn on CPU. insightface `buffalo_l` was not used: non-commercial licence.

Speed: 451 frames in 20.3 s (~45 ms/frame) -> ~2 s per 41-frame clip, beside a ~80 s render.

## Same person (reference `bench_out/i2v_input.jpg`)
| Clip | Median | Min | Turned frames | Bad (pose-aware) |
|---|---|---|---|---|
| 5B turbo720, prompt 1 | 0.767 | 0.638 | 22 | 0/41 |
| 5B turbo720, prompt 2 | 0.734 | 0.678 | 0 | 0/41 |
| 5B turbo720, prompt 2, CPU-prefetched T5 | 0.731 | 0.685 | — | 0/41 |
| 5B Turbo at 480x832 | 0.851 | 0.453 | 11 | 0/41 |
| 14B a14b Q8 | 0.843 | 0.726 | 14 | 0/41 |

## Different people (same clips, other references)
| Reference | Median | Bad |
|---|---|---|
| aanya.jpg | 0.03-0.06 | 41/41 |
| williams.jpg | 0.37-0.41 | 41/41 |

## Why pose-aware
With a flat 0.6 threshold, the 480p clip failed 8/41 frames (seed 42) and 10/41 (seed 43). The failing frames
were not broken faces: they were the head turn the prompt asked for. Similarity falls with landmark yaw
(|nose - eye midpoint| / eye distance): 0.95 at |yaw| 0.05, ~0.6 at 0.4, ~0.47 at 0.6. Turned frames
(|yaw| > 0.35) are therefore judged at threshold - 0.2 = 0.4. Other people stay below that.

## Limits
- Identity only: hands, background and body artifacts are not checked.
- Margin for turned frames is narrower than for frontal ones (Williams up to ~0.4).
- Still photos: williams.jpg vs lead_character.jpg = 0.593. If those are different people, frontal frames
  of one could come close to passing against the other.
