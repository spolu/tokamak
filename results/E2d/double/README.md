# FAFT zero-shift · 400k versus 1M targets

**Complete · 20 December 2026.** XL won all three metrics at 400k. Against L on the same schedule, it reduced reset MSE by **18.40%**, the four-step mean by **25.15%** and fourth-step MSE by **28.01%**. XL won all three comparisons in every validation run.

[Matched curves](comparison.png) · [400k curves](curves.png) · [400k CSV](losses.csv) · [1M results](../big/README.md) · [Plan](PLAN.md) · [Plot code](compare.py)

## Full validation at 400k targets

| Schedule | Reset train | Reset validation | Four-step mean | +8 µs alone | Electron M1 corr. | RMS retained | GPU-min |
|---|---:|---:|---:|---:|---:|---:|---:|
| M · 2× endpoint | 0.007608 | **0.008769** | **0.028537** | **0.053845** | 0.948 | 95.4% | 79.50 |
| M · 5× intermediate | 0.008715 | 0.009756 | 0.032417 | 0.059390 | 0.942 | 93.6% | 80.08 |
| L · 2× endpoint | 0.005281 | **0.006875** | **0.021982** | **0.041419** | 0.961 | 96.3% | 117.68 |
| L · 5× intermediate | 0.006362 | 0.007751 | 0.024587 | 0.044831 | 0.955 | 95.0% | 117.85 |
| XL · 2× endpoint | 0.003681 | **0.005610** | **0.016454** | **0.029816** | 0.969 | 97.3% | 241.76 |
| XL · 5× intermediate | 0.005383 | 0.007020 | 0.028075 | 0.056173 | 0.960 | 93.5% | 242.18 |

**At equal target count**, the shorter schedule won all three aggregate metrics for every size. The difference was largest for XL: 20.09% on reset and 46.92% on the fourth step. Both schedules saw the same ordered draws for 100,000 updates. The final learning rate for 2× was 0.000030; 5× was still at 0.000212.

**At the end of each schedule**, training for 1M targets instead of 400k lowered all three errors for every size. These comparisons include 2.5× as many sampled targets. All six fits selected their last checkpoint.

| Size | Reset reduction | Four-step reduction | Fourth-step reduction | 1M wins out of 16 (reset / mean / fourth) |
|---|---:|---:|---:|---:|
| M | 23.82% | 30.73% | 34.00% | 16 / 16 / 16 |
| L | 21.34% | 27.53% | 30.21% | 16 / 16 / 15 |
| XL | 12.07% | 15.12% | 14.72% | 16 / 16 / 16 |

**Selection:** all three 2× fits exhausted their budgets and selected their last checkpoint by full reset MSE. M's 300k checkpoint had lower fourth-step error (0.051487), but rollout error does not determine selection. The 5× scores above are intermediate measurements.

[![Matched validation curves for the two schedules by model size](comparison.png)](comparison.png)

## Earlier checkpoints · full validation

| Size | Targets | Plan | Reset train | Reset validation | Four-step mean | +8 µs alone | Electron M1 corr. | RMS retained | GPU-min |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| M | 300k | 2× | 0.008531 | **0.009565** | **0.028805** | **0.051487** | 0.943 | 93.4% | 59.65 |
| M | 300k | 5× | 0.009679 | 0.010552 | 0.031915 | 0.056732 | 0.937 | 92.2% | 60.07 |
| L | 300k | 2× | 0.006155 | **0.007610** | **0.024122** | **0.044656** | 0.956 | 94.8% | 88.31 |
| L | 300k | 5× | 0.007936 | 0.009136 | 0.030775 | 0.057270 | 0.946 | 93.4% | 88.37 |
| XL | 300k | 2× | 0.004520 | **0.006253** | **0.018764** | **0.034301** | 0.965 | 95.5% | 181.27 |
| XL | 300k | 5× | 0.006600 | 0.007937 | 0.026873 | 0.050853 | 0.955 | 95.4% | 181.61 |
| M | 200k | 2× | 0.011202 | **0.012034** | 0.046119 | 0.088483 | 0.927 | 94.6% | 39.77 |
| M | 200k | 5× | 0.012218 | 0.012895 | **0.045675** | **0.084598** | 0.922 | 93.1% | 40.06 |
| L | 200k | 2× | 0.008743 | **0.009893** | 0.037761 | 0.073372 | 0.942 | 95.3% | 58.87 |
| L | 200k | 5× | 0.009826 | 0.010684 | **0.034398** | **0.062012** | 0.937 | 93.5% | 58.90 |
| XL | 200k | 2× | 0.006997 | **0.008340** | **0.036297** | 0.074792 | 0.952 | 95.4% | 120.82 |
| XL | 200k | 5× | 0.008598 | 0.009694 | 0.037904 | **0.073778** | 0.944 | 95.2% | 121.06 |
| M | 100k | 2× | 0.015281 | **0.015407** | **0.042186** | **0.071200** | 0.904 | 88.6% | 19.86 |
| M | 100k | 5× | 0.016047 | 0.016079 | 0.047498 | 0.082741 | 0.901 | 88.6% | 19.95 |
| L | 100k | 2× | 0.012546 | **0.012959** | **0.038383** | **0.066880** | 0.919 | 90.2% | 29.44 |
| L | 100k | 5× | 0.013093 | 0.013480 | 0.039480 | 0.068406 | 0.917 | 90.6% | 29.40 |
| XL | 100k | 2× | 0.010525 | **0.011218** | **0.034165** | **0.060518** | 0.931 | 92.9% | 60.38 |
| XL | 100k | 5× | 0.011500 | 0.012096 | 0.036785 | 0.064849 | 0.926 | 92.2% | 60.50 |

## Matched reductions · 2× relative to 5×

The 2× fit won on reset in all 16 runs at every matched full evaluation. That advantage did not always carry over to free predictions. At 200k, 2× raised fourth-step MSE for all three sizes.

| Size | Targets | Reset reduction | Four-step reduction | Fourth-step reduction | 2× wins out of 16 (reset / mean / fourth) |
|---|---:|---:|---:|---:|---:|
| M | 400k | 10.12% | 11.97% | 9.34% | 16 / 14 / 13 |
| L | 400k | 11.30% | 10.59% | 7.61% | 16 / 13 / 11 |
| XL | 400k | 20.09% | 41.39% | 46.92% | 16 / 16 / 16 |
| M | 300k | 9.35% | 9.75% | 9.25% | 16 / 15 / 15 |
| L | 300k | 16.71% | 21.62% | 22.03% | 16 / 16 / 16 |
| XL | 300k | 21.21% | 30.18% | 32.55% | 16 / 16 / 16 |
| M | 200k | 6.68% | −0.97% | −4.59% | 16 / 8 / 5 |
| L | 200k | 7.40% | −9.78% | −18.32% | 16 / 3 / 1 |
| XL | 200k | 13.97% | 4.24% | −1.37% | 16 / 9 / 7 |
| M | 100k | 4.18% | 11.18% | 13.95% | 16 / 16 / 15 |
| L | 100k | 3.86% | 2.78% | 2.23% | 16 / 8 / 7 |
| XL | 100k | 7.25% | 7.12% | 6.68% | 16 / 14 / 14 |

**Fixed-window view.** The 400k schedule had lower reset MSE at all 40 shared nonzero monitors for each size. These are repeated measurements on the same 256 validation windows, not independent trials.

[![Training and validation curves on the 400k schedule, by targets and training minutes](curves.png)](curves.png)

## How to read the comparison

- **Schedules:** independent scratch fits, same model, seed 17, ordered draws, H=1, C=4 and B=4. The 2× and 5× labels refer to the original 200k target budget. The 2× schedule warms up for 2,000 updates instead of 5,000 and decays faster. This comparison does not isolate warmup from decay.
- **Scoring:** 12,144 reset origins and 12,096 four-step origins. Average runs equally. Correlation and retained RMS refer to electron M1 fluctuations about the binormal mean at reset.
- **Hardware:** M and L used H100 SXM, peaking at 20.74 and 22.22 GiB. XL used H100 PCIe and peaked at 25.03 GiB. Training minutes exclude evaluation and transfers.
- **Verification:** checked model settings, frozen inputs and scales, stored score digests, per-run means and checkpoint associations. Checked model, optimizer and sampler states for the three selected endpoints. Verified 876 private objects including completion records, 120 recovery checkpoints and the three selections. No sealed tests.
- **Closeout:** a transfer error interrupted XL monitoring, not training. Verified all outputs before deletion. Both GPU nodes, their dedicated disks, IPs, security groups, the CPU watchdog and its temporary access are gone. Estimated leases €42.69 before tax and storage, counting both GPUs while M waited for L.

Regenerate both plots from the repository root with `uv run --no-project --with matplotlib==3.11.2 python -m results.E2d.double.compare`.
