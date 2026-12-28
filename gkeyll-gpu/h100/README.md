# H100 · `00225` frame 505 → 506

**391.59 → 386.10 H100 loop seconds per simulated µs (1.014×).** Lower is better. The grid fix consistently speeds up collisionless transport, but the whole-loop ranges overlap and endpoint differences exceed the stock repeat spread. **Keep the stock solver as the validated baseline.**

[Protocol](../PILOT.md) · [all unprofiled trials](trials.csv) · `python3 gkeyll-gpu/score.py`

## Matched interval · 1.998469 µs

Four independent launches per mode on one node. Stock on even GPUs, grid on odd. Median [min, max]; speedup divides medians. These were **not** same-device crossovers.

| Metric | Stock | Grid | Stock/grid |
|---|---:|---:|---:|
| **Loop s/µs** | **391.59 [389.54, 396.64]** | **386.10 [375.87, 393.30]** | **1.014×** |
| Wall s/µs | 453.69 [451.66, 458.89] | 448.13 [437.99, 455.26] | 1.012× |
| Loop ms/RHS | 242.82 [242.14, 243.75] | 240.30 [234.67, 240.60] | 1.010× |
| Collisionless ms/RHS | 52.75 [52.69, 52.81] | 45.81 [45.70, 45.95] | 1.152× |
| RHS/µs | 1,615 [1,604, 1,627] | 1,610 [1,593, 1,638] | 1.003× |

Transport saved 6.95 ms/RHS. Median field time rose 16.08 → 20.23 ms/RHS, offsetting much of the gain. This design cannot separate GPU placement and run variability from a causal effect. Startup including flux replay took ~124 s per launch. Wall runs through the final native diagnostic write, before final upload. The stock loop spent **39.26%** on diffusion, **10.12%** on drag. Failed attempts accounted for 32.07% of stock and 31.99% of grid RHS calls.

## Numerical checks

All eight runs reached exactly frame 506. At frame 505 all nine fields matched E3 within 10⁻¹⁴ relative L2. Each process reproduced both species’ flux and CFL bits on fixed inputs. All counters reconciled. Stock took 731 steps, 3,206–3,252 RHS calls; grid took 729–731 steps, 3,183–3,273 calls. The trajectories were **not** bitwise identical.

[Endpoint comparisons](pairs.csv): symmetric relative L2 `‖a−b‖ / sqrt((‖a‖²+‖b‖²)/2)`. Compare the full eight-mode DG array, the binormal mean of its cell-average mode and the residual after subtracting that mean. Values below are median / maximum, in %. The pairs share runs and are not independent samples.

| Frame 506 | Stock/stock (6) | Stock/grid (16) | Grid/grid (6) |
|---|---:|---:|---:|
| Potential, mean | 2.58 / 4.19 | 3.84 / 9.69 | 6.32 / 12.49 |
| Potential, fluctuation | 0.313 / 0.506 | 0.454 / 1.071 | 0.707 / 1.393 |
| Electron M1, mean | 2.55 / 4.83 | 3.77 / 24.25 | 13.38 / 24.23 |
| Electron M1, fluctuation | 0.374 / 0.696 | 0.576 / 3.632 | 2.009 / 3.661 |

`full-1` took 729 steps and had the largest electron M1 discrepancy. Across nine fields × three comparisons, 8/27 cross-mode medians and 27/27 maxima exceeded the corresponding stock maximum. Those are descriptive checks, not a significance test. Fixed-input parity does not establish trajectory equivalence. Repeat with randomized same-GPU crossovers and trace the first divergence before promoting the change.

## Custom diffusion kernel · isolated, not in the primary score

[Implementation and protocol](../DIFFUSION.md) · [replay times](diffusion.csv). Direct calls to the original 3x2v P1 kernels, one velocity pair per block. Two fresh H100 processes × two species. Medians over eight invocations per case, then median [min, max] of the four case ratios:

| Diffusion variant | ms/species | Speedup vs generic |
|---|---:|---:|
| Generic DG | 47.671 | 1.000× |
| 64 threads | 28.729 | 1.659× [1.647, 1.671] |
| **128 threads** | **28.162** | **1.692× [1.684, 1.701]** |
| 256 threads | 28.194 | 1.691× [1.675, 1.703] |

All 12 final comparisons matched every RHS and CFL bit. Relative to the pre-diffusion inputs, 63,691,776 electron and 63,470,592 ion RHS coefficients changed; 1,326,912 electron and 1,322,304 ion CFL values changed. No solver update consumed the experimental output.

128 and 256 threads are effectively tied. Test **128 threads with stock flux grids** next. If 1.692× holds across the 39.26% diffusion share and all other costs and work stay fixed, Amdahl gives **1.19×, ~329 loop s/µs**. This is a projection, not a result. Validate over the same physical interval before testing the combined changes.

## Launch-grid screening result

All six GPUs improved on the same-device crossover. Each GPU ran stock and right-sized launch grids in opposite rounds. Discard eight warmup updates, then include all retries in 32 accepted updates. Medians by mode and median of the six **paired** speedups:

| Metric | Stock | Grid | Paired speedup |
|---|---:|---:|---:|
| Loop ms/RHS | 246.31 | 236.68 | **1.036×** [1.022, 1.048] |
| Collisionless ms/RHS | 52.72 | 45.80 | **1.151×** |
| LBO ms/RHS | 119.92 | 119.87 | 1.000× |

Bitwise flux and CFL parity passed for both species on each start. The grid fix removes 255/256 of scheduled blocks from two launches, not 255/256 of the arithmetic. Each screen covered 0.0863–0.0878 µs; work ranged from 126 to 145 RHS calls. These runs cannot establish time to frame 506.

**First custom target: mapped diffusion.** In the stock screens, synchronized LBO diffusion took 38.81% of loop time, drag 9.99%. Collisionless transport took 21.48%, sources 8.65%, fields 7.44% and collision moments 5.09%. Fractions use pooled seconds, not the mean of printed percentages.

## Separate profiler runs

[Nsight Systems 2025.5.2 aggregates](profile.csv), four measured updates, 14 RHS calls per mode. The shared `hyper_dg` symbol accounts for 61.8% of stock GPU kernel time across 84 launches. It includes transport, drag **and** diffusion. NVTX marks dispatch, not completion; use synchronized operator timers to separate them. The two flux kernels total 31.54 → 21.71 ms/RHS under tracing. Do not mix these with unprofiled times.

Stock: 2,655 device synchronizations, 32,175 kernel launch calls and 24,668 `cudaMemcpy2DAsync` calls. GPU execution overlaps host waits: 3.20 s in `cudaDeviceSynchronize` is **not** 3.20 s of removable overhead. Nsight Compute counters required admin access; skipped. SM90 `cuobjdump --dump-resource-usage` reports 255 registers and 25,688 stack bytes for `hyper_dg`, not measured spill traffic or achieved occupancy.

## Provenance

One node, **36 min 15 s** from provisioning request through verified deletion (60 min cap). Verified private readback of 11 preflight, 108 primary and 9 replay objects. All four public CSVs reproduced byte-for-byte. Confirmed the instance, its 120 GB boot disk, both temporary IPs and the dedicated security group absent in Scaleway.

Single-rank solves, one per H100 SXM 80 GB, driver 580.196.07. Sampled every ~2 s: peak 27,663 MiB per device. Samples with >24,000 MiB in use and >75% utilization had 1,980 MHz SM clocks and 309.8 W median power. Same instrumented executable and library for both modes. [Build](../build.sh) · [reader and launch controls](../trial.py). Private artifacts: `gkeyll-gpu/h100-01` (logical ID). SHA-256 of benchmark products:

```
56edaf4621b561ab74a674121aac7ab836c411e7178c9ea4c7d981eac1ba2ea4  bench
1a157f508c97202b45911624300d8624ffefe42216fe1a3332e92a16fb95e8a1  libg0gyrokinetic.so
```

First preflight stopped before update one: the reader grouped moments by species, unlike E3. [Fix](https://github.com/spolu/tokamak/commit/e191d24) restored E3 ordering. All eight preserved preflight starts passed the unchanged 10⁻¹⁰ threshold on reread (max field relative L2 8.69×10⁻¹⁵). No failed or profiled trial enters the score.
