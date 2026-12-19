# E1 · Batch size scan

Context 8. Batch 4 reuses the [direct H=1 control](h1-200k.md). Larger physical batches combine consecutive groups of four draws; no gradient accumulation.

Batch 32 stopped early by request with 128,000 logged examples and a 128k checkpoint. Its last fixed-window score is at 124k. **100k is the last full evaluation shared by every setting.** No extrapolation or 200k score for 32.

![Batch size by examples and measured H100 training time](batch-scan.png)

[CSV](batch-scan.csv) · [Plot code](scan_loss.py) · [Design and interim results](scans.md)

## 100k examples · all settings

Lowest validation MSE at 100k examples: **4** for reset, **4** for the four-step mean, **4** at +8 µs.

| Batch | Train +2 | Valid +2 | Valid four-step mean | Valid +8 | Training GPU-min | Frames/s | Electron M1 corr. | Retained RMS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.021034 | 0.020915 | 0.052091 | 0.084327 | 43.93 | 37.94 | 0.860 | 87.3% |
| 8 | 0.023872 | 0.023525 | 0.054114 | 0.084992 | 39.04 | 42.70 | 0.839 | 83.4% |
| 16 | 0.029916 | 0.029226 | 0.061204 | 0.092542 | 37.55 | 44.38 | 0.800 | 79.5% |
| 32 | 0.041387 | 0.040183 | 0.066702 | 0.090140 | 36.78 | 45.32 | 0.717 | 69.7% |

## 200k examples · completed fits only

Lowest validation MSE at 200k examples: **4** for reset, **4** for the four-step mean, **4** at +8 µs.

| Batch | Train +2 | Valid +2 | Valid four-step mean | Valid +8 | Training GPU-min | Frames/s | Electron M1 corr. | Retained RMS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.015218 | 0.016016 | 0.039876 | 0.064849 | 87.92 | 37.91 | 0.892 | 88.8% |
| 8 | 0.018221 | 0.018627 | 0.045511 | 0.073718 | 78.08 | 42.69 | 0.873 | 87.3% |
| 16 | 0.023132 | 0.023087 | 0.050057 | 0.076298 | 75.11 | 44.38 | 0.842 | 83.8% |

Batch 16 processed 17.1% more examples per second than batch 4, but made only one quarter as many optimizer updates. At 200k, batch 4 reduced reset error by 30.6% and fourth-step error by 15.0% relative to 16. This compares the specified training schedules, not the best possible learning rate for each batch.

## Accounting

| Setting | Logged updates | Peak GiB | Selected at examples |
|---:|---:|---:|---:|
| 4 | 50,000 | 23.83 | 200,000 |
| 8 | 25,000 | 29.02 | 200,000 |
| 16 | 12,500 | 39.32 | 200,000 |
| 32 | 4,000 | 59.88 | Stopped · no selection |

Validation persistence on the same reset windows: 0.159043. Full evaluations at 40k, 100k and, for completed fits, 200k. Select the lowest full reset validation MSE, ties to earlier checkpoints. The tables always use the indicated checkpoint. Electron M1 correlation and predicted-to-true binormal fluctuation RMS are for full +2 µs validation. GPU time excludes setup, scoring and transfers. The CSV includes initialization; logarithmic plots omit it.

One seed, 16 runs in two held-out geometry groups. The same ordered draws, transforms and evaluation support within this scan; different supports between scans. Checked sampler states at 100k and for all completed fits at 200k. Checkpoint and score digests verified off-instance, all relevant workers and temporary resources independently confirmed deleted. No test cases used.
