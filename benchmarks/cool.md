# --cool throttled mode (28 Nov 2026, M5 MacBook Air 16 GB, fanless)

turbo720, 704x1280, **81 frames**, 4 steps, seed 42 (~3 min sustained load per run). Each run starts after the
GPU cooled below 45 °C. Temperatures/power from `macmon` (sudoless), 1 s samples. `scripts/bench_cool.py`.

| Mode | Wall | Denoise | GPU mean | GPU max | CPU max | GPU power | Energy |
|---|---|---|---|---|---|---|---|
| default | 190.0 s | 177.3 s | 87.1 °C | 98.2 °C | 88.3 °C | 10.6 W | 0.56 Wh |
| per-block eval, no sleep | 219.4 s | 206.0 s | 79.1 °C | 98.9 °C | 88.1 °C | 7.7 W | 0.47 Wh |
| `--cool` (15 ms) | 210.6 s (+11%) | 199.2 s | 82.1 °C | 98.9 °C | 88.5 °C | 8.5 W | 0.50 Wh |
| 150 ms | 231.7 s (+22%) | 219.1 s | 78.6 °C | 97.4 °C | 86.9 °C | 7.7 W | 0.49 Wh |
| 500 ms | 259.1 s (+36%) | 246.5 s | 76.4 °C | 91.8 °C | 80.7 °C | 7.5 W | 0.54 Wh |

All five outputs are bit-identical (same MD5 over all decoded frames): throttling does not change the video.

Findings
- The 15 ms pause itself is negligible (120 block calls x 15 ms = 1.8 s). The cost and the cooling both come from
  the per-block `mx.eval` that `--cool` needs (otherwise the sleep only delays graph building, not GPU work):
  the GPU drains after every block and its clock drops (1196 -> ~1050 MHz while busy).
- Mean GPU temperature falls 5-11 °C, but every mode up to 150 ms still reaches ~98 °C, the throttle point.
  Only 500 ms kept the peak below 92 °C, for +36% time.
- Energy per clip does not drop: the same work is spread over more time.
- Baseline started at 38.8 °C, the others at ~45 °C (cooldown target); the comparison slightly favours the baseline.

Use: `--cool` (15 ms) for a cooler chassis during long batches at +11% time. `MAC16_COOL_MS=500` to keep the
GPU below ~92 °C. For speed, leave it off.
