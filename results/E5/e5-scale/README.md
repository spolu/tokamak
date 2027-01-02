# E5 scale · M-D, L-D and XL-D

**L-D at 350k beats terminal M-D on all three forecasts in 16/16 simulations**, using 3% fewer optimizer H100-hours. Reset MSE falls 20.6%, four-step mean 20.8% and +8 µs MSE 19.4%. L-D still improved from 300k to 350k: −5.0% on reset and −3.5% at +8 µs. Neither new fit is complete. Autonomous physics results are pending.

### Full validation · similar optimizer compute

| Fit | Updates | Reset MSE | Four-step mean | +8 µs MSE | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| M-D (terminal) | 400k | 0.004931 | 0.015204 | 0.028172 | 25.63 |
| L-D | 350k | 0.003916 | 0.012040 | 0.022711 | 24.86 |
| XL-D | 250k | 0.003714 | 0.012017 | 0.023362 | 23.37 |

These are measured checkpoints, not interpolated scores. L-D has 2.8% lower mean +8 µs MSE than XL-D here but wins only 7/16 cases and uses 6.4% more compute. XL-D has lower reset MSE in all 16 cases.

### Full validation · matched exposure

At 350k, L-D beats M-D by 23.3% on reset and 37.4% at +8 µs. M-D's +8 µs error fell substantially at 400k, so the comparison above uses that stronger reference.

The latest shared checkpoint is 250k updates (2M targets each). XL-D beats L-D and L-D beats M-D in all 16 simulations on all three metrics.

| Fit | Reset MSE | Four-step mean | +8 µs MSE | +8 µs vs M-D | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| M-D | 0.005767 | 0.020254 | 0.039869 | — | 16.02 |
| L-D | 0.004518 | 0.014577 | 0.027759 | −30.4% | 17.77 |
| XL-D | 0.003714 | 0.012017 | 0.023362 | −41.4% | 23.37 |

[Validation by exposure and compute](progress.png) · [Training vs validation](train-valid.png) · [Scores](progress.csv) · [Matched comparisons](matched.csv)

**Monitor update · 390k L-D, 290k XL-D.** From 350k to 390k, L-D’s reset MSE fell 3.5% to 0.003929 and +8 µs MSE fell 8.9% to 0.021200 on the same 256 fixed validation origins. At 390k, L-D reduced mean reset MSE by 22.7% and mean +8 µs MSE by 25.2% versus M-D. It won both metrics in all 16 cases. These are not full validation results. Lines show monitors; dots show full scans. MSE excludes the penalty.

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
