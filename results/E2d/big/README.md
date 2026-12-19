# FAFT zero-shift · million-target run

**Interim · 19 December 2026, 23:59 CET.** At 300k targets, L reduced next-frame validation MSE by **13.41%** relative to M. Its four-step mean improved by 3.57%, but its fourth-step error was 0.95% higher. XL joined later and has 90k monitored targets in this snapshot. These are checkpoints from the 1M schedule, not the [separate 400k fits](../double/README.md).

[Plan](PLAN.md) · [Plots](curves.png) · [Aggregate CSV](losses.csv) · [Plot code](curves.py)

## Matched full validation · 300k targets

| Size | Reset train | Reset validation | Four-step mean | +8 µs alone | Electron M1 corr. | RMS retained | GPU-min |
|---|---:|---:|---:|---:|---:|---:|---:|
| M · 3.62M | 0.009679 | 0.010552 | 0.031915 | 0.056732 | 0.937 | 92.2% | 60.07 |
| L · 9.71M | 0.007936 | 0.009136 | 0.030775 | 0.057270 | 0.946 | 93.4% | 88.37 |

L won on reset in 16/16 runs. It won on the fourth step in 13/16, but larger losses on the other three runs outweighed those gains. M reached 400k with full reset MSE 0.009756, four-step mean 0.032417 and fourth-step MSE 0.059390. This is not a matched 400k comparison yet.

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

At 100k, L reduced reset MSE by 16.17% (16/16 runs), the four-step mean by 16.88% (16/16 runs) and the fourth-step error by 17.33% (15/16). Correlation and retained RMS refer to electron M1 fluctuations about the binormal mean at reset. M trained at 83.56 targets/s and peaked at 20.74 GiB; L at 56.70 targets/s and 22.22 GiB. Both used H100 SXM.

[![FAFT zero-shift training and validation loss versus training targets and H100 minutes](curves.png)](curves.png)

**Read the curves at matched budgets.** The lines use 512 fixed training windows and 256 fixed validation windows. Hollow markers use 12,144 validation reset origins or 12,096 four-step origins. Average standardized MSE over cells and fields within each run, then weight runs equally. The fixed windows are noisy; only full reset scores count toward early stopping. No fit can stop for rising loss before 400k targets.

These are fresh [M/L fits](https://github.com/spolu/tokamak/tree/8a11e9bcb1ee312a6d37ddd8910eee7a3d34948d/e1/forecast) with H=1, C=4 and B=4, not extensions of the [200k schedule](../../E2/README.md). Checked stored digests, frozen inputs and scales, paired reductions, and model, optimizer and sampler states through update 75,000 for both and 100,000 for M. [XL](https://github.com/spolu/tokamak/tree/eaebfef053b3c9c405ad5012b1b2e2a77f424e54/e1/forecast) uses the same schedule. No sealed tests.

Regenerate with `uv run --no-project --with matplotlib==3.11.2 results/E2d/big/curves.py`.
