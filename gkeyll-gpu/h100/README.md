# H100 · `00225` frame 505 → 506

**Primary score: H100 loop seconds per simulated µs. Lower wins.** Matched runs pending. [Protocol](../PILOT.md) · [all unprofiled trials](trials.csv) · `python3 gkeyll-gpu/score.py`.

## Screening result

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

Single-rank solves, one per H100 SXM 80 GB, driver 580.196.07. Same instrumented executable and library for both modes. [Build](../build.sh) · [reader and launch controls](../trial.py). Private artifacts: `gkeyll-gpu/h100-01` (logical ID). SHA-256 of benchmark products:

```
56edaf4621b561ab74a674121aac7ab836c411e7178c9ea4c7d981eac1ba2ea4  bench
1a157f508c97202b45911624300d8624ffefe42216fe1a3332e92a16fb95e8a1  libg0gyrokinetic.so
```

First preflight stopped before update one: the reader grouped moments by species, unlike E3. [Fix](https://github.com/spolu/tokamak/commit/e191d24) restored E3 ordering. All eight preserved preflight starts passed the unchanged 10⁻¹⁰ threshold on reread (max field relative L2 8.69×10⁻¹⁵). No failed or profiled trial enters the score.
