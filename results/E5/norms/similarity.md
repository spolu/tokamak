# Why do A, B and C look so similar?

**The overlap is strongest at one step.** For each of the 16 fixed monitors from 40k through 640k targets, compute `100 × (worst / best − 1)` among A/B/C on the **absolute** MSE scores. This avoids any common denominator from plotting improvements against the same control.

| Monitor | Median spread | Largest spread |
|---|---:|---:|
| Training reset | 2.60% | 6.63% |
| Validation reset | 2.20% | 8.70% |
| Four-step mean | 10.95% | 35.54% |
| Fourth lead · +8 µs | 13.25% | 49.87% |

Each alternative beats the original MSE control on every metric at all 16 monitors. These are repeated measurements on the same runs, **not** 16 independent replications. The 600k full scores for B and C are unusually close. At the 640k monitor the fourth-lead errors are A 0.04280, B 0.02856 and C 0.03855.

## What the objectives have in common

Fix the target and multiply one example's entire error field by ten. MSE gives that field ten times the **output-gradient norm**. Each alternative gives approximately the same norm as before. This concerns the derivative with respect to the predicted field, not the parameter gradient or the AdamW step.

For one field with error vector `e`, standardized target `y` and `N` cells, before the common batch and field average:

| Training objective | Gradient with respect to the prediction |
|---|---|
| MSE | `2e / N` |
| A · per-field RMSE | `e / (N × sqrt(mean(e²) + 1e−12))` |
| B · MAE | `sign(e) / N` |
| C · relative L2 | `e / (‖e‖₂ × (‖y‖₂ + 1e−6))` for nonzero error |

A and C keep the spatial error direction; C also weights by inverse target norm. B changes direction by using signs. All three reduce the dependence on error magnitude across fields and examples. A does this **before** averaging, unlike taking a single square root of the minibatch MSE. Less influence from high-error fields or examples is a plausible shared benefit, not a proven explanation for the forecast gain.

## Are the runs distinct?

The four 1.6M fits have identical initial weights, ordered draw digests and logged learning rates through 160,000 updates. The loss bindings differ, the first logged objectives differ and the checkpoint digests are distinct. The optimizer trajectories also differ substantially.

To compare gradient variability despite different units, omit the first 10k updates, then split updates 10,001–160,000 into 15 consecutive blocks of 10,000. For each block compute the 99.9th percentile of the logged parameter-gradient norm divided by that block's median. Report the median of those ratios. Separately, take the 100 largest gradient norms in each block. Overlap is the fraction of these 1,500 indices shared with the 1.6M MSE fit.

| Fit | GPUs × local batch | First logged objective | p99.9 / median | Top 1% overlap with MSE |
|---|---:|---:|---:|---:|
| MSE · 1.6M | 4 × 1 | 1.71906 | 3.39 | — |
| A · RMSE | 2 × 2 | 1.25792 | 2.23 | 1.13% |
| B · MAE | 2 × 2 | 0.91739 | 2.05 | 1.00% |
| C · relative L2 | 2 × 2 | 1.12282 | 2.64 | 0.87% |
| MSE · [short schedule](../short/README.md) | 2 × 2 | 1.71906 | 3.12 | 57.80% |

A/B/C share only 3.93–11.93% of their own highest-gradient indices with one another. The two MSE fits share 57.8% despite different schedules and device layouts. This is consistent with the training norm changing which batches produce large gradients. It does not show which examples caused the peaks or how much the parameters moved.

**Remaining confound:** A/B/C used two GPUs each while the original MSE fit used four. All have global batch four. A/B/C also beat the two-GPU short MSE fit on reset at all 16 monitors, which weighs against a layout-only explanation. But that fit has a different LR schedule. A two-GPU MSE fit on the identical 1.6M schedule would isolate layout more cleanly. One seed cannot establish how stable the ranking is.

[Read-only reduction](similarity.py) · [Loss definitions](../../../e1/xxl_norms.py) · [Absolute curves](training.png) · [Relative curves](forecasts.png)
