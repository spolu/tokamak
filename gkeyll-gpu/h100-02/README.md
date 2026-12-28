# H100-02 · direct diffusion in evolution

**397.07 → 332.26 H100 loop seconds per simulated µs.** The 128-thread kernel improved all eight same-GPU pairs. Median paired speedup **1.200×**. The numerical screen passed, but the median missed the fixed ≤330 target by **2.26 s/µs (0.69%)**. Hold the second geometry. No production change.

[Protocol frozen before launch](https://github.com/spolu/tokamak/blob/ca024d4/gkeyll-gpu/EVOLUTION.md) · [kernel](../diffusion.cuh) · [timings](trials.csv) · [audit](audit.csv) · [endpoints](pairs.csv). Reproduce with `python3 gkeyll-gpu/crossover.py`.

## Time to frame 506

Sixteen fresh `00225:505` FP64 restarts, same two checkpoint files, same final time (+1.998469 µs). One process per H100 SXM, **stock flux grids in both arms**. Each GPU ran both modes in opposite rounds. No extra comparison kernels in the timed runs. Medians [min, max] across eight runs per mode:

| Metric | Generic diffusion | Direct diffusion | Ratio of medians |
|---|---:|---:|---:|
| **Loop s/µs** | **397.07 [391.34, 404.94]** | **332.26 [324.84, 339.29]** | **1.195×** |
| Wall s/µs | 458.97 [453.19, 466.65] | 394.04 [386.57, 401.28] | 1.165× |
| Loop ms/RHS | 246.67 [241.61, 248.57] | 204.98 [202.94, 209.28] | 1.203× |
| Diffusion ms/RHS, both species | 95.25 [95.11, 95.46] | 56.44 [56.38, 56.50] | 1.688× |
| Collisionless ms/RHS | 52.73 [52.53, 52.85] | 52.73 [52.54, 52.82] | 1.000× |
| RHS/µs | 1,624 [1,597, 1,642] | 1,623 [1,596, 1,629] | 1.001× |

**Per-device speedups**, slots 0–7: 1.200, 1.215, 1.185, 1.197, 1.231, 1.222, 1.199, 1.153×. Median 1.200× in each order. The median paired time reduction was 16.65%. Two of eight direct runs beat 330. Wall includes ~123 s of initialization and the nine diagnostic writes, not the subsequent 5D validation dumps.

The speedup came from cheaper calls, not fewer of them. All 51,762 timed candidate diffusion invocations used the direct kernel. Generic: 729–732 accepted updates, 3,191–3,282 RHS calls, 32.41% on failed attempts. Direct: 731–732 updates, 3,189–3,256 RHS calls, 32.19% on failed attempts. Both arms capped 1–2 timestep proposals per run. Diffusion fell from 38.80% to 27.52% of pooled loop time. Median field time also differed (19.97 vs 17.12 ms/RHS); do not attribute every millisecond saved to diffusion.

## Numerical checks

**824/824 live diffusion calls matched bitwise** across eight unscored audits, 96 accepted updates and 412 RHS evaluations including retries. Each comparison covered both complete additive RHS and CFL arrays. Each required finite values and a nontrivial change. Both species used the direct output to advance. All 16 measured initial diagnostics matched E3 within 8.79×10⁻¹⁵ relative L2 per field. Stock repeats were not bitwise-identical trajectories: the first differing accepted clock occurred at step 5 for the median stock/stock pair, also step 5 for the median cross-mode pair.

**0/29 median flags.** At frame 506 all cross-mode and direct/direct medians stayed below the corresponding stock/stock maximum. The screen covers both entire 5D distributions and three views of each of nine DG fields. Symmetric relative L2 `‖a−b‖ / sqrt((‖a‖² + ‖b‖²)/2)`, median / maximum in %. Pairs share trajectories; they are not independent samples.

| Quantity | Stock/stock (28) | Stock/direct (64) | Direct/direct (28) |
|---|---:|---:|---:|
| Electron distribution | 0.0936 / 0.2894 | 0.0681 / 0.2905 | 0.0533 / 0.1082 |
| Ion distribution | 0.0146 / 0.0251 | 0.0125 / 0.0248 | 0.0118 / 0.0222 |
| Potential, binormal mean | 3.67 / 13.67 | 4.18 / 11.42 | 2.77 / 7.09 |
| Potential, fluctuation | 0.401 / 1.573 | 0.467 / 1.307 | 0.335 / 0.843 |
| Electron M1, binormal mean | 5.68 / 18.80 | 4.06 / 18.91 | 2.93 / 6.63 |
| Electron M1, fluctuation | 0.855 / 2.832 | 0.604 / 2.850 | 0.427 / 0.982 |

Cross-mode maxima exceeded stock maxima on **11/29** quantities; no direct/direct maximum did. The largest relative excess was the electron M2∥ mean (0.0461% vs 0.0363%). This is a short-interval screen, not proof of long-time equivalence.

## Next test

At 1,623 RHS/µs, the gap to target is ~1.40 ms/RHS. [H100-01](../h100/README.md) measured ~6.95 ms/RHS saved in transport by right-sizing the grids, but also saw larger endpoint differences. Compare direct diffusion alone against direct diffusion + right-sized grids on the same GPUs and geometry. Keep the endpoint checks; do not assume the savings add.

## Provenance

One 8× H100 SXM 80 GB node, driver 580.196.07. Sampled peak 27,635 MiB per device. Samples with >24,000 MiB used and >75% utilization had 1,980 MHz SM clocks and 317 W median power. **38 min 15 s** from request through verified deletion. Verified 100 private objects (`gkeyll-gpu/h100-02`); confirmed the instance, its 120 GB boot disk, temporary IP and security group absent. Raw 5D endpoints were scratch only. Shared benchmark products, SHA-256:

```
90a97bbef738564745af3b312f2cda0ee63cb9f02ed2a6833d217b235a2f5feb  bench
168afd862c5dec26f5b8271a7f5e523fe3c76c93890878c55c1d4b4105708f87  libg0gyrokinetic.so
```
