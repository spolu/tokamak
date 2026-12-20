# FAFT zero-shift · million-target run

**20 December 2026, 07:39 CET.** M and L finished. At 1M targets, L beat M by **19.05%** on reset, **19.41%** on the four-step mean and **18.66%** on the fourth step. L won every metric in all 16 validation runs. XL is still training. These are independent of the [400k fits](../double/README.md).

[Plan](PLAN.md) · [Plots](curves.png) · [Aggregate CSV](losses.csv) · [Plot code](curves.py)

## Full validation · completed schedules

| Size | Targets | Reset train | Reset validation | Four-step mean | +8 µs alone | Electron M1 corr. | RMS retained | GPU-min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M | 1M | 0.005195 | 0.006681 | 0.019769 | 0.035539 | 0.962 | 96.3% | 200.05 |
| L | 1M | 0.003499 | **0.005408** | **0.015931** | **0.028908** | 0.971 | 96.9% | 294.11 |

Both fits used all 250,000 updates. The final checkpoint also had the lowest full reset MSE for each. L at 1M beat the [400k XL endpoint](../double/README.md) by 3.60% on reset and 3.05% at +8 µs. L used 294.11 training minutes on H100 SXM versus XL's 241.76 on H100 PCIe. The hardware and training schedules differ.

## XL · full validation so far

| Size | Targets | Reset train | Reset validation | Four-step mean | +8 µs alone | Electron M1 corr. | RMS retained | GPU-min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XL | 200k | 0.008598 | 0.009694 | 0.037904 | 0.073778 | 0.944 | 95.2% | 121.06 |
| XL | 300k | 0.006600 | 0.007937 | 0.026873 | 0.050853 | 0.955 | 95.4% | 181.61 |
| XL | 400k | 0.005383 | 0.007020 | 0.028075 | 0.056173 | 0.960 | 93.5% | 242.18 |
| XL | 500k | 0.004091 | 0.005858 | 0.018117 | 0.033481 | 0.968 | 96.7% | 302.77 |

At 500k targets, XL beat L at the same target count by 14.83% on reset, 23.15% on the four-step mean and 25.99% on the fourth step (16/16 runs each). XL took 302.77 training minutes versus 147.27 for L. This is not a comparison of final checkpoints.

## M and L · same targets versus similar training time

| Size | Targets | Reset train | Reset validation | Four-step mean | +8 µs alone | Electron M1 corr. | RMS retained | GPU-min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M | 400k | 0.008715 | 0.009756 | 0.032417 | 0.059390 | 0.942 | 93.6% | 80.08 |
| M | 500k | 0.007221 | 0.008406 | 0.027509 | 0.051183 | 0.951 | 95.0% | 100.13 |
| M | 600k | 0.006574 | 0.007881 | 0.024940 | 0.045736 | 0.955 | 95.7% | 120.12 |
| M | 700k | 0.006155 | 0.007555 | 0.029583 | 0.059660 | 0.957 | 96.5% | 140.08 |
| M | 800k | 0.005589 | 0.006961 | 0.020683 | 0.037205 | 0.961 | 96.5% | 160.11 |
| M | 900k | 0.005350 | 0.006836 | 0.021114 | 0.038788 | 0.961 | 96.1% | 180.10 |
| L | 400k | 0.006362 | 0.007751 | 0.024587 | 0.044831 | 0.955 | 95.0% | 117.85 |
| L | 500k | 0.005355 | 0.006878 | 0.023573 | 0.045237 | 0.961 | 96.0% | 147.27 |
| L | 600k | 0.004791 | 0.006425 | 0.022886 | 0.045185 | 0.964 | 96.1% | 176.67 |
| L | 700k | 0.004262 | 0.006031 | 0.019765 | 0.037330 | 0.967 | 97.3% | 206.07 |
| L | 800k | 0.003851 | 0.005658 | 0.017397 | 0.032176 | 0.969 | 96.5% | 235.40 |
| L | 900k | 0.003622 | 0.005500 | 0.016117 | 0.029142 | 0.970 | 96.7% | 264.75 |

- **M, 600k → 700k → 800k:** reset MSE fell at both checkpoints. Fourth-step MSE rose 30.45%, then fell 37.64% to finish 18.65% below 600k. Electron M1 accounted for 99.67% of the net rise and 90.06% of the subsequent drop. Its standardized fourth-step MSE went from 0.308612 to 0.433519 to 0.251506.
- **500k each:** L reduced reset MSE by 18.17% versus M (16/16 runs), the four-step mean by 14.30% (13/16) and fourth-step MSE by 11.62% (12/16).
- **400k each:** L reduced reset MSE by 20.55% and won in 16/16 validation runs. It reduced the four-step mean by 24.15% and fourth-step MSE by 24.51%, winning 15/16 runs on each.
- **About 120 GPU-minutes each:** L at 400k beat M at 600k by 1.65% on reset (12/16 runs), 1.42% on the four-step mean (10/16) and 1.98% at +8 µs (9/16). These are measured checkpoints, not interpolated estimates. The two fits are at different points in their learning-rate schedules.

## Matched full validation · 300k targets

| Size | Reset train | Reset validation | Four-step mean | +8 µs alone | Electron M1 corr. | RMS retained | GPU-min |
|---|---:|---:|---:|---:|---:|---:|---:|
| M · 3.62M | 0.009679 | 0.010552 | 0.031915 | 0.056732 | 0.937 | 92.2% | 60.07 |
| L · 9.71M | 0.007936 | 0.009136 | 0.030775 | 0.057270 | 0.946 | 93.4% | 88.37 |

L won on reset in 16/16 runs. It won on the fourth step in 13/16, but larger losses on the other three runs outweighed those gains.

## Matched full validation · 200k targets

| Size | Reset train | Reset validation | Four-step mean | +8 µs alone | Electron M1 corr. | RMS retained | GPU-min |
|---|---:|---:|---:|---:|---:|---:|---:|
| M · 3.62M | 0.012218 | 0.012895 | 0.045675 | 0.084598 | 0.922 | 93.1% | 40.06 |
| L · 9.71M | 0.009826 | 0.010684 | 0.034398 | 0.062012 | 0.937 | 93.5% | 58.90 |

At 200k, L lowered reset MSE by 17.15%, the four-step mean by 24.69% and the fourth-step error by 26.70%. It won on all 16 runs for each metric. M's fourth-step error increased slightly since 100k despite lower reset MSE. Early stopping uses reset MSE, not the fourth step.

## First full validation · 100k targets

| Size | Reset train | Reset validation | Four-step mean | +8 µs alone | Electron M1 corr. | RMS retained | GPU-min |
|---|---:|---:|---:|---:|---:|---:|---:|
| M · 3.62M | 0.016047 | 0.016079 | 0.047498 | 0.082741 | 0.901 | 88.6% | 19.95 |
| L · 9.71M | 0.013093 | 0.013480 | 0.039480 | 0.068406 | 0.917 | 90.6% | 29.40 |
| XL · 28.05M | 0.011500 | 0.012096 | 0.036785 | 0.064849 | 0.926 | 92.2% | 60.50 |

XL reduced reset MSE by **10.27%** versus L (16/16 runs), the four-step mean by 6.83% (16/16) and fourth-step MSE by 5.20% (15/16). XL trained at 27.55 targets/s and peaked at 25.03 GiB on H100 PCIe. The hardware differs from M and L, so timings do not isolate model size.

Compared with M at 100k, L reduced reset MSE by 16.17% (16/16 runs), the four-step mean by 16.88% (16/16 runs) and the fourth-step error by 17.33% (15/16). Correlation and retained RMS refer to electron M1 fluctuations about the binormal mean at reset. M trained at 83.56 targets/s and peaked at 20.74 GiB; L at 56.70 targets/s and 22.22 GiB. Both used H100 SXM.

[![FAFT zero-shift training and validation loss versus training targets and H100 minutes](curves.png)](curves.png)

**Read the curves at matched budgets.** The lines use 512 fixed training windows and 256 fixed validation windows. Hollow markers use 12,144 validation reset origins or 12,096 four-step origins. Average standardized MSE over cells and fields within each run, then weight runs equally. The fixed windows are noisy; only full reset scores count toward early stopping. No fit can stop for rising loss before 400k targets.

These are fresh [M/L fits](https://github.com/spolu/tokamak/tree/8a11e9bcb1ee312a6d37ddd8910eee7a3d34948d/e1/forecast) with H=1, C=4 and B=4, not extensions of the [200k schedule](../../E2/README.md). [XL](https://github.com/spolu/tokamak/tree/eaebfef053b3c9c405ad5012b1b2e2a77f424e54/e1/forecast) uses the same schedule. Checked stored score digests, frozen inputs and scales, paired reductions and checkpoint associations. Verified the selected M/L model, optimizer and sampler states. No early stop triggered. One seed, no sealed tests.

**Operations:** storage timeouts delayed M/L verification after shutdown. Verified 1,436 private objects and both selections, then confirmed deletion of the M/L node, dedicated disk, IP, security group, watchdog and its temporary access. Estimated M/L leases €49.17 before tax and storage. The separate XL provider watchdog missed heartbeats from 07:11 to 07:38 CET during a restart loop. The guest shutdown timer remained active. Its original service recovered after archiving a stale startup marker. Verified the extended cutoff on the worker and watchdog after M/L release.

Regenerate with `uv run --no-project --with matplotlib==3.11.2 results/E2d/big/curves.py`.
