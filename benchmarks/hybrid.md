# Hybrid scheduler: 5B draft -> 14B final (28 Nov 2026, M5 16 GB)

`mac16 --hybrid --image bench_out/i2v_input.jpg --seed 42 "the man looks into the camera, blinks, slowly turns his head and nods, hair moves in the wind"`

| Pass | Preset | Size | Frames / fps | Duration | Denoise | Total |
|---|---|---|---|---|---|---|
| Draft | turbo720 (Wan2.2 5B Turbo Q8) | 704x1280 | 61 / 24 | 2.54 s | 114.6 s | 125 s |
| Final | a14b (Wan2.2 I2V-A14B Q8, streamed) | 480x832 | 41 / 16 | 2.56 s | 480.0 s | 531 s |

Draft is 4.2x faster than the final. A 41-frame draft (1.7 s of motion) would take ~80 s instead, but would
preview a shorter clip than the final, so the draft frame count is matched to the final's duration.

ArcFace vs. reference: draft median 0.887 (0/61 bad), final 0.880 (0/41 bad).

What the draft predicts: framing, lighting, identity, the rough action (both nod at the midpoint).
What it does not: exact motion. At the end the draft faces the camera again, the final stays turned.
Seeds do not transfer between models (different model, resolution and noise shape).

Workflow: `--draft` every scene of a film, review drafts, `--final` only the accepted ones (overnight).
