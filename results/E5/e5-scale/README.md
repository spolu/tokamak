# E5 scale · M-D, L-D and XL-D

**XL-D wins all six site errors and all three short forecasts. It still fails the physics gate.** Against M-D, XL-D reduces +8 µs MSE by 43.3% but loses two warm stability passes and predicts near-zero inward separatrix particle flux in five cold runs. All 96 trajectories across the three fits finished numerically. A complete profile does not guarantee physically valid moments or transport.

[Study plan](PLAN.md) · [Validation by exposure and compute](progress.png) · [Training vs validation](train-valid.png) · [Scores](progress.csv) · [Matched comparisons](matched.csv)

## Full validation · 400k updates each

| Fit | Parameters | Train reset | Validation reset | Four-step mean | +8 µs | +200 µs warm | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|---:|---:|
| M-D | 3,615,240 | 0.004752 | 0.004931 | 0.015204 | 0.028172 | 0.280397 | 25.63 |
| L-D | 9,711,752 | 0.003451 | 0.003782 | 0.011525 | 0.021724 | **0.190443** | 28.39 |
| XL-D | 28,049,704 | **0.002585** | **0.003011** | **0.008576** | **0.015970** | 0.192958 | 37.35 |

Each fit reached the full 3.2M-target budget. The terminal checkpoint also minimized full reset MSE for each fit. Scores exclude the penalty. At 400k, XL-D beat L-D and L-D beat M-D on reset, four-step mean and +8 µs in **all 16 validation simulations**. At the final warm lead, L-D narrowly beats XL-D. Across all 100 warm leads, XL-D has lower mean MSE (0.1559 vs 0.1629).

- **Equal exposure:** XL-D lowered reset and +8 µs MSE by 38.9% and 43.3% versus M-D, at 45.7% more optimizer H100-hours. Relative to L-D, the reductions were 20.4% and 26.5%.
- **Similar compute:** XL-D at 300k (28.04 H100·h) beat L-D at 400k (28.39 H100·h) by 11.0% on reset and 11.6% at +8 µs. These are measured checkpoints, not interpolated scores.
- **Scope:** one seed per size, four validation geometries. Width changes initialization and compute. These differences describe this panel, not seed-to-seed uncertainty.

## Terminal physics

| Diagnostic | M-D | L-D | XL-D |
|---|---:|---:|---:|
| Warm stable | 5/16 | 4/16 | 3/16 |
| Power tests passed | 18/21 | 20/21 | 19/21 |
| Cold whole-grid passes | 0/16 | 0/16 | 1/16 |
| Cold / warm separatrix particle flux within 20% (out of 16) | 6 / 13 | 3 / 11 | 4 / 11 |
| Cold inward particle flux | 0/16 | 1/16 | 5/16 |
| Cold / warm correct ion heat flux sign (out of 16) | 6 / 8 | 5 / 9 | 10 / 11 |
| Common-age ion-temperature response | +1.15 eV | −5.01 eV | +33.66 eV |

**Stability.** No fit passed the warm gate. XL-D passed warm stability on `00046`, `00047`, `00226` and the cold whole-grid check only on `00047`. XL-D exceeded the whole-grid limit for nonpositive parallel electron temperature in 11 warm and 15 cold runs. Warm electron-density failures rose from 1/16 for M-D to 8/16 for XL-D. XL-D failed the separatrix and SOL ion-temperature fluctuation checks.

**Transport.** XL-D predicted negative cold final-window particle flux in `00044`, `00048`, `00049`, `00050` and `00226`. Magnitudes were only 0.31–0.92% of the positive Gkeyll reference. The main error is missing outward transport, not large inward flow. Keep the signs: two windows show drift, and the negative estimate for `00044` is within two jackknife standard errors of zero. No model reversed this flux in the warm window.

**Heating.** The mean XL-D response looks closer to Gkeyll (+59.35 eV) but one geometry dominates. At κ = 1.8, δ = −0.60, XL-D overshoots by 69.8 eV. At κ = 1.8, δ = +0.60, it predicts the wrong sign. The table shows cold separatrix Tᵢ at 1 MW minus 0.1 MW, averaged at 800–998 µs.

| κ | δ | Gkeyll (eV) | M-D | L-D | XL-D |
|---:|---:|---:|---:|---:|---:|
| 1.2 | −0.15 | +47.15 | +1.16 | +6.25 | +5.97 |
| 1.2 | +0.15 | +57.90 | −12.19 | −73.25 | +13.08 |
| 1.8 | −0.60 | +49.56 | −9.23 | +3.26 | +119.36 |
| 1.8 | +0.60 | +82.78 | +24.85 | +43.70 | −3.79 |

[Physics overview](physics/physics.png) · [Moment violations and thermal drift](physics/stability.png) · [Gate and transport counts](physics/diagnostics.csv) · [Power checks](physics/power.csv) · [Signed transport](physics/transport.csv) · [Rollouts](physics/rollouts.csv)

### Six site errors · final 100 frames

| Fit | Cold Edge | Cold Separatrix | Cold SOL | Warm Edge | Warm Separatrix | Warm SOL |
|---|---:|---:|---:|---:|---:|---:|
| M-D | 0.4464 | 0.6936 | 0.6006 | 0.1724 | 0.2733 | 0.2822 |
| L-D | 0.4504 | 0.6236 | 0.5472 | 0.1460 | 0.2354 | 0.2097 |
| XL-D | **0.3679** | **0.4637** | **0.4350** | **0.1069** | **0.1806** | **0.1545** |

Available and matched means coincide: 16/16 runs per site and 544/544 usable radius-windows per fit for both final windows. Lower is better. Each score averages six normalized absolute errors, then averages over simulations. For XL-D vs M-D the cold separatrix mean fell by 0.230; the ion heat flux term alone fell by 0.210. The particle flux term **worsened** by 0.016.

The separate common-age window has 533/544 usable XL-D radii. Density support failed at x34 in `00051` and x25–34 in `00226`, including the SOL site. The three-way common-age SOL comparison therefore uses 15 runs. No imputation, masking of forecast MSE or removal of difficult cases.

[Site means and support](site-errors.md) · [Per-run errors](site-errors-by-run.csv) · [Pairwise contributions](physics/site-pairs.csv) · [Grid violations](physics/violations.csv)

## GPU scaling

**Four H100s speed up XL-D more than L-D.** Doubling from two to four GPUs cut the projected optimizer time by 7.45 hours for XL-D and 3.50 hours for L-D. At four GPUs, L-D needs 32% more H100-hours than at two; XL-D needs 10% more. Neither fit used eight ranks. These probes cannot establish the speed of an eight-rank L-D fit.

[Study plan](PLAN.md) · [Benchmark data](benchmark.csv) · [Historical M-D](../m-real/README.md) · [Model code](../../../e1/e5_scale.py)

## Measured scaling · 2 January 2027

| Fit | 2 GPUs, targets/s | 4 GPUs, targets/s | Speedup | Efficiency | Projected optimizer h, 2 → 4 | Projected H100·h, 2 → 4 |
|---|---:|---:|---:|---:|---:|---:|
| L-D | 86.12 | 130.29 | 1.51× | 75.6% | 10.32 → 6.82 | 20.64 → 27.29 |
| XL-D | 53.63 | 97.47 | 1.82× | 90.9% | 16.57 → 9.12 | 33.15 → 36.48 |

Both fits ran simultaneously on one eight-H100 SXM host, first 2+2, then 4+4. Global batch stayed at eight per fit; local batch fell from four to two. Host contention changed. Efficiency is speedup divided by two, not device utilization. Each timing covers 100 updates after eight warmups. Each projection assumes constant throughput over 3.2M targets, excluding validation, saves and replays. The node serves both fits, so their times overlap.

All four probes restored the next update exactly. Maximum BF16/DDP relative loss discrepancy versus FP32 was 0.0097%; minimum gradient cosine was 0.999986. Peak allocations on four GPUs were 2.60 GiB/GPU for L-D and 4.59 GiB/GPU for XL-D. Both layouts reproduced the ordered first 108 global draws. The [benchmark reducer](benchmark.py) checks the timing overlap, layouts, inputs and restart evidence.

## Execution · complete

L-D and XL-D trained concurrently on four GPUs each. Production sustained 125.23 and 95.20 targets/s, respectively (7.10 and 9.34 optimizer hours). Historical M-D sustained 138.72 targets/s. All three used six FAFT-zero blocks, fixed 2×2×2 patches, C4 B8, seed 17, identical ordered startup-weighted draws and MSE plus realizability at weight 1. No probe updates entered production.

Both new fits completed all 400k updates and 32 autonomous FP32 replays each. The campaign verified 1,928 stored objects, including 958 receipts per fit and four disposable probe checkpoints. The GPU host and independent guardian were deleted, with their dedicated IPs, disks and groups verified absent and guardian access revoked. Estimated joint lease cost €332.72, excluding tax and ongoing storage. This is not an invoice.

[Forecast reducer](compare.py) · [Terminal physics reducer](replays.py) · [Frozen deployment](https://github.com/spolu/tokamak/commit/c0118c96cd7da67ca27594c49afa8838d37ca2f9)
