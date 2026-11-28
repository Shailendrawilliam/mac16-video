# GPU + ANE parallel execution — investigation (28 Nov 2026, M5 16 GB)

**Result: no speed-up available. Not adopted as default.**

## Can MLX use the ANE?
No. MLX 0.32.4 exposes only `mx.cpu` and `mx.gpu` (`mx.DeviceType` has no ANE member).
The Apple Neural Engine is reachable only through Core ML (`coremltools` conversion), which would mean
porting the T5 / VAE / DiT graphs out of MLX.

## Where the time goes (turbo720, 704x1280, 41f, 4 steps)
| Stage | Time | Share |
|---|---|---|
| T5 encode (streamed, incl. tokenizer) | 5.3 s | 6% |
| Image (VAE) encode | 1.6 s | 2% |
| DiT denoise | 80.2 s | 89% |
| Tiny VAE decode | 1.1 s | 1% |

Inside one clip the stages are strictly sequential (DiT needs T5 + image latents; the decoder needs DiT output),
so they cannot overlap. Even a perfect ANE offload of everything except the DiT caps the gain at ~11%,
and the DiT itself (5B/14B params) is not a realistic ANE target on a 16 GB machine.

## Cross-clip overlap experiment
The only parallelism left is between clips: encode clip N+1's prompt while the DiT renders clip N.
`mac16-prefetch` fills the T5 disk cache; `scripts/bench_prefetch.sh` renders two clips (same image, seed 42).

| Run (2 clips) | Wall | Clip 1 DiT | Clip 2 T5 stage | Prefetch |
|---|---|---|---|---|
| A sequential | 157.6 s | 64.9 s | 4.8 s | — |
| B prefetch on CPU | 158.9 s | 67.2 s | 3.0 s | 15.0 s (CPU) |
| C prefetch on GPU | 163.2 s | 67.0 s | 2.6 s | 6.6 s (GPU) |
| A2 sequential (hot) | 167.1 s | 65.0 s | 4.9 s | — |

- Prefetch saves ~2 s on clip 2, but slows clip 1's DiT by 2.1–2.3 s: CPU and GPU share one memory bus.
- Thermal drift (A → A2: +9.5 s) is larger than any gain. Net effect: within noise.
- CPU float32 T5 differs from GPU float32 (41 dB SNR, max abs diff 0.045), so CPU-prefetched clips are not
  bit-identical to normal runs with the same seed. GPU prefetch is identical.

## Conclusion
Speed has to come from the DiT (fewer steps, smaller attention, quantization), not from offloading the small stages.
`mac16-prefetch` stays as an opt-in tool (GPU device recommended for identical output).
