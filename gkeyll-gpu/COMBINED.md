# H100-03 · add the flux-grid fix to direct diffusion

**Question:** does reducing the two collisionless CUDA launch grids close the 2.26 s/µs gap left by [H100-02](h100-02/README.md)? Measure the incremental effect against **direct diffusion alone**, not an older node or the generic solver. Do not multiply speedups across experiments.

## Fixed design

- One eight-H100 SXM node, at most 60 minutes including teardown. Eight independent single-GPU lanes. Keep the [H100-02 design](EVOLUTION.md): `00225` frame 505 → 506 (+1.998469 µs), original FP64 distributions, restart verification, source, drag, field, CFL and retry policy. Same instrumented binary and same 128-thread direct diffusion kernel in both arms. No profiler in measured runs.
- **Primary:** median combined loop seconds per simulated µs, target **≤330**. Count all accepted updates and retries. Compare direct / combined per GPU, report all eight speedups and medians by order. Report wall time through the same diagnostic writes, loop and transport ms/RHS, and RHS/µs separately.
- **Live audit (22).** Before timing, advance 12 accepted updates per device with both fixes. For every flux invocation, copy the incoming surface and CFL arrays to scratch, run the original launch grids there and use the smaller grids on the actual solver arrays. Require finite, nonzero outputs and bitwise agreement on both complete buffers. Also shadow every diffusion invocation against generic DG as in H100-02. Stop on any discrepancy. No shadow work in timed runs.
- **Balanced crossover.** `c0-N` and `c1-N` are fresh processes on GPU N. Slots 0, 3, 5, 6 run combined (21) then direct only (20); 1, 2, 4, 7 reverse order. Mode 20 requires zero right-sized flux calls during evolution. Mode 21 requires exactly two per RHS. Both require one direct diffusion call per species per RHS. Require exact clocks and reconciled counters before scoring.
- **Decision.** Keep the previous gate: meet target, improve all eight pairs and pass all numerical checks before testing a different geometry. Compare all 120 endpoint pairs across the same 29 quantities including both full distributions. For each quantity flag either a combined/combined or cross-mode median above the direct/direct maximum. Report maximum excursions separately. Passing this screen does not certify long-time equivalence.

## Reproduction

Follow the [evolution build](EVOLUTION.md) on a fresh disposable tree but use `bash "$kit/build_evolution.sh" --combined`. Use `(mode, limit)` of `(22, 12)`, `(20, 0)`, `(21, 0)` with `trial.run`. The launch helper in [grid_live.cuh](grid_live.cuh) keeps the original device kernels and counts actual dispatches. Both measured modes use diffusion mode 11 internally; the audit uses 12.

From `gkeyll-gpu/`, reduce the verified private readback with `PYTHONPATH=.. python3 crossover.py --combined OUTPUT --reduce ROOT REFERENCE.npy TIMES.json`. Reproduce the published decision with `python3 crossover.py --combined`. `python3 gains.py` refreshes the graph from complete experiments. Keep the private artifacts and deletion checks from H100-02.
