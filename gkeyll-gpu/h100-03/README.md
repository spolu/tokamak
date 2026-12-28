# H100-03 · direct diffusion plus smaller flux grids

[Fixed protocol](https://github.com/spolu/tokamak/blob/896bde0/gkeyll-gpu/COMBINED.md) · [audit](audit.csv) · [flux wrapper](../grid_live.cuh)

**332.83 → 322.40 H100 loop seconds per simulated µs.** All eight GPUs improved and every combined run beat the 330 target. **Hold:** one of 29 numerical comparisons failed the predeclared median check. Keep direct diffusion alone as the reference for the next optimization. No production change or second geometry yet.

[Trials](trials.csv) · [endpoint pairs](pairs.csv) · [gains graph](../gains.png). Reproduce with `python3 gkeyll-gpu/crossover.py --combined`.

## Matched performance

Both arms used the 128-thread direct diffusion kernel. The combined arm changed only the grid sizes of two collisionless launches. Sixteen fresh single-GPU FP64 restarts from `00225` frame 505 to the exact frame 506 clock (+1.998469 µs). Median [min, max] across eight runs per arm:

| Metric | Direct diffusion | Direct + grids | Ratio of medians |
|---|---:|---:|---:|
| **Loop s/µs** | **332.83 [327.89, 337.17]** | **322.40 [313.91, 326.69]** | **1.032×** |
| Wall s/µs | 395.19 [390.39, 399.13] | 384.92 [376.38, 388.85] | 1.027× |
| Loop ms/RHS | 206.48 [203.44, 209.81] | 197.21 [196.77, 202.82] | 1.047× |
| Transport ms/RHS | 52.73 [52.65, 52.90] | 45.87 [45.78, 45.99] | 1.150× |
| Diffusion ms/RHS | 56.44 [56.34, 56.63] | 56.45 [56.36, 56.64] | 1.000× |
| RHS/µs | 1,613 [1,592, 1,626] | 1,617 [1,592, 1,640] | 0.998× |

**Incremental same-GPU speedup: 1.0318×** [1.0037, 1.0642]. Median paired time reduction 3.09%. Combined first: 1.0396×; direct first: 1.0318×. The speedup is relative to direct diffusion, **not generic stock**. Do not multiply this ratio by H100-02’s speedup.

Transport saved 6.86 ms/RHS. Median field time also differed (18.47 vs 16.75 ms/RHS). Both arms took 730–732 updates with 1–2 caps per trial. Failed attempts accounted for 31.87% vs 32.26% of RHS calls. The combined runs executed 51,786 small-grid flux calls versus zero in direct-only runs. Wall includes ~124 s of initialization and the nine diagnostic writes, not the later 5D validation dumps.

## Live audit

**824/824 flux calls and 824/824 diffusion calls matched bitwise** across eight GPUs. Each process advanced with both changes for 12 accepted updates. We checked both species at every one of the 412 RHS evaluations, including retries. The grid audit checked complete flux and CFL buffers against original launches. The diffusion audit checked complete additive RHS and CFL buffers against generic DG. All arrays passed finiteness and nontrivial-output checks. Maximum initial relative L2 against the E3 restart: 8.39×10⁻¹⁵. No shadow operations enter the scored runs.

## Why the numerical screen failed

At frame 506 the **binormal mean of the electron parallel second moment (M2∥)** varied more between combined runs. The combined/combined median difference was **0.03616%**, above the **0.03036%** direct/direct maximum. The cross-mode median was below that limit. Sixteen of 28 combined pairs exceeded it. The flag persisted in seven of eight exploratory checks omitting one GPU at a time; it disappeared when omitting slot 6. The decision uses all eight slots.

Symmetric relative L2 `‖a−b‖ / sqrt((‖a‖² + ‖b‖²)/2)`. Median / maximum in %. Pairs share trajectories and are not independent samples.

| Frame 506 | Direct/direct (28) | Cross-mode (64) | Combined/combined (28) |
|---|---:|---:|---:|
| Electron M2∥, mean | 0.01874 / 0.03036 | 0.02676 / 0.05588 | **0.03616** / 0.07253 |
| Electron distribution | 0.0912 / 0.2110 | 0.1257 / 0.2972 | 0.1337 / 0.3122 |
| Ion distribution | 0.0117 / 0.0242 | 0.0163 / 0.0269 | 0.0183 / 0.0347 |
| Potential, mean | 3.84 / 9.52 | 4.04 / 12.44 | 5.41 / 14.10 |
| Potential, fluctuation | 0.441 / 1.132 | 0.472 / 1.477 | 0.627 / 1.639 |
| Electron M1, mean | 5.86 / 13.19 | 7.46 / 19.36 | 8.27 / 20.28 |
| Electron M1, fluctuation | 0.881 / 1.935 | 1.083 / 2.922 | 1.250 / 3.062 |

Combined/combined medians and maxima exceeded their direct/direct counterparts on all 29 quantities. Only the M2∥ median exceeded the **maximum** allowed by the gate. This measures repeat spread, not a directional bias or evidence that the audited kernels changed an FP64 result. The initial diagnostics already differed in low bits across fresh processes (all within 8.74×10⁻¹⁵ relative L2 of E3). The median first differing clock occurred at update 3 for both direct/direct and cross-mode pairs.

**Follow-up:** [the pinned CUDA maximum has a cross-block race](../CFL.md). The first accepted timestep already spans 3.17% within direct-only repeats. This is a plausible contributor, not a causal attribution. Test the reducer on frozen input, then compare stage-level CFL reductions, field solves and distribution updates. Include a direct/direct control. Keep the original acceptance threshold.

## Provenance

One eight-H100 SXM 80 GB node, driver 580.196.07. Sampled peak 29,327 MiB per device. Samples with >24,000 MiB used and >75% utilization had 1,980 MHz SM clocks and 330 W median power. A startup API timeout delayed deployment; the same instance and shutdown deadline remained in force. **34 min 20 s** from request through verified deletion. Verified 100 private objects (`gkeyll-gpu/h100-03`) and confirmed the instance, its 120 GB boot disk, temporary IP and security group absent. Full 5D endpoints were temporary scratch. Shared products, SHA-256:

```
ffab234fc4f5aaba860962daef28bc798a5942c929ff65298a7f409b5c448a92  bench
d826d62ee8653e6b025e4cd925bc2cc581bac56ba759157fe07d7820a3e322dd  libg0gyrokinetic.so
```
