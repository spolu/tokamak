# E5 scale · M-D, L-D and XL-D

**First full validation · 50k updates, 400k targets each.** Both larger models beat M-D on reset MSE in all 16 simulations. XL-D beats L-D by 10.2% on reset, but its mean +8 µs error is 3.8% higher despite winning 9/16 cases. XL-D used 34% more optimizer H100-hours than L-D. One early checkpoint; no autonomous physics results yet.

| Fit | Reset MSE | Four-step mean | +8 µs MSE | +8 µs vs M-D | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| M-D | 0.010382 | 0.033628 | 0.061025 | — | 3.17 |
| L-D | 0.008759 | 0.029535 | 0.054806 | −10.2% | 3.52 |
| XL-D | 0.007869 | 0.029614 | 0.056908 | −6.7% | 4.71 |

[Validation by exposure and compute](progress.png) · [Training vs validation](train-valid.png) · [Scores](progress.csv) · [Matched comparisons](matched.csv)

The plots include the completed M-D reference and interim monitors through 70k for L-D and 50k for XL-D. Lines use 256 fixed validation origins; dots use the full validation set. Compare like scopes at the same step. MSE excludes the penalty.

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
