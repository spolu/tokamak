# E5 scale · M-D, L-D and XL-D

**L-D finished at 400k. Forecast errors fell, but physical stability did not improve.** L-D beat M-D on all three short forecasts in all 16 validation simulations. At +200 µs, warm MSE fell 32.1%. All 32 L-D trajectories finished numerically, but only 4/16 warm runs passed the stability screen and no cold run passed the whole-grid screen. XL-D is still training.

[Validation by exposure and compute](progress.png) · [Training vs validation](train-valid.png) · [Scores](progress.csv) · [Matched comparisons](matched.csv)

## Full validation

| Fit | Updates | Reset MSE | Four-step mean | +8 µs MSE | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| M-D (terminal) | 400k | 0.004931 | 0.015204 | 0.028172 | 25.63 |
| L-D (terminal) | 400k | 0.003782 | 0.011525 | 0.021724 | 28.39 |
| XL-D (interim) | 300k | 0.003364 | 0.010143 | 0.019198 | 28.04 |

L-D used 10.8% more optimizer compute than M-D at the same 3.2M targets. Its terminal checkpoint also had its best full reset MSE. Relative to M-D, reset MSE fell 23.3%, four-step mean 24.2% and +8 µs MSE 22.9%. Full training reset MSE was 0.003451.

At similar compute, XL-D at 300k already beats L-D at 400k on reset by 11.0% and at +8 µs by 11.6%. At **matched 300k exposure**, the corresponding reductions are 18.4% and 18.5%. XL-D has no terminal physics results yet. Plots show monitors through 310k for XL-D; lines use fixed origins, dots full validation. MSE excludes the penalty.

## M-D and L-D · terminal physics

| Diagnostic | M-D | L-D |
|---|---:|---:|
| Warm +200 µs MSE | 0.280397 | 0.190443 |
| Warm stable | 5/16 | 4/16 |
| Power tests passed | 18/21 | 20/21 |
| Cold whole-grid passes | 0/16 | 0/16 |
| Cold / warm separatrix particle flux within 20% | 6 / 13 of 16 | 3 / 11 of 16 |
| Cold / warm correct ion heat flux sign | 6 / 8 of 16 | 5 / 9 of 16 |
| Common-age separatrix ion-temperature response, 1 minus 0.1 MW | +1.15 eV | −5.01 eV |

Gkeyll's mean heating response was **+59.35 eV** across the same four geometry pairs. L-D gets the sign wrong. In cold run `00048`, L-D predicts weak inward particle transport at the separatrix (−0.87% of the positive reference). M-D had no cold reversals.

L-D failed only the SOL ion-temperature variance test among the 21 power checks. All 12 unstable warm runs breached whole-grid limits. Nonpositive parallel electron temperature exceeded its limit in 11 warm and all 16 cold runs. Neither model qualifies under the warm physical gate.

### Six site errors · final 100 frames

| Fit | Cold Edge | Cold Separatrix | Cold SOL | Warm Edge | Warm Separatrix | Warm SOL |
|---|---:|---:|---:|---:|---:|---:|
| M-D | 0.4464 | 0.6936 | 0.6006 | 0.1724 | 0.2733 | 0.2822 |
| L-D | 0.4504 | 0.6236 | 0.5472 | 0.1460 | 0.2354 | 0.2097 |

Available and matched means coincide: 16/16 runs per cell, all 544 radius-windows supported for each fit and start. Each score averages six normalized absolute errors, then averages over simulations. Lower is better. L-D improved five of six means. At the cold separatrix, lower ion heat flux error drove the aggregate improvement, but L-D won only 6/16 cases.

[Site means and counts](site-errors.csv) · [Pairwise contributions](physics/site-pairs.csv) · [Diagnostics](physics/diagnostics.csv) · [Power checks](physics/power.csv)

These two-model results use the terminal checkpoints and verified replay metrics. The L-D fit ledger matched all 958 stored objects by size and version. The joint campaign remains open until XL-D completes and both fits pass the final audit.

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

## Training · in progress

Both production fits started from scratch on four GPUs each. No probe updates carried over. Both match M-D's 40 draw intervals, training scales, C4 B8 schedule and single-step MSE plus realizability loss (λ = 1). The historical M-D fit used four GPUs and sustained 138.72 targets/s. Its terminal reset MSE was 0.004931 and its +8 µs MSE was 0.028172. Only 5/16 warm rollouts passed the physical stability screen; none passed the cold whole-grid screen. Better short forecasts alone would not demonstrate a physical improvement.

[Forecast reducer](compare.py) · [Terminal physics reducer](replays.py) · [Frozen deployment](https://github.com/spolu/tokamak/commit/c0118c96cd7da67ca27594c49afa8838d37ca2f9)
