# E4b · Short forecasts during training

**23 December 2026 · Final short forecasts.** Including startup in training cost 1.25% in reset MSE and 3.85% at +8 µs at 400k. Both models see four observed frames here. The [paired rollout results](README.md) show what happens when each model instead starts from frame zero.

[Matched scores](forecasts.csv) · [Plot](forecasts.png) · [Code](forecasts.py) · [Original XL 400k](../E2d/double/README.md)

![The startup-trained model has higher error at all four full checkpoints. The reset gap narrows while the fourth-step gap varies.](forecasts.png)

## Endpoints · 400,000 sampled targets

| Validation MSE | Original XL | Startup-trained XL | Relative change | Startup wins / 16 |
|---|---:|---:|---:|---:|
| Reset +2 µs | 0.005610 | 0.005680 | +1.25% | 1 |
| Four-step mean | 0.016454 | 0.016930 | +2.89% | 4 |
| Fourth step +8 µs | 0.029816 | 0.030966 | +3.85% | 4 |

Both fits reached 100,000 optimizer updates and selected the final checkpoint by full validation reset MSE. Training reset MSE on the original support was 0.003681 vs 0.003772. Validation reset rose in both geometry groups: +1.94% at κ = 1.2 and +0.50% at κ = 1.8. On matched four-step origins the relative gap grew from +1.25% at +2 µs to +1.74%, +2.55% and +3.85% at successive leads. Electron M1 accounted for 83.8% of the net reset difference and 83.6% at +8 µs.

The fourth-step gap was smaller than at 300k (+10.3%) and smaller than the final fixed-window monitor suggested (+7.8%). This is one seed per training policy, not an estimate of variation across seeds.

## Third full evaluation · 300,000 sampled targets

| Validation MSE | Original XL | Startup-trained XL | Relative change | Startup wins / 16 |
|---|---:|---:|---:|---:|
| Reset +2 µs | 0.006253 | 0.006305 | +0.8% | 2 |
| Four-step mean | 0.018764 | 0.020058 | +6.9% | 1 |
| Fourth step +8 µs | 0.034301 | 0.037846 | +10.3% | 3 |

Both fits more than halved their fourth-step errors between 200k and 300k. The original improved more, so the relative gap widened. Electron M1 accounts for 84.0% of the net fourth-step difference. On the matched four-step origins, the E4b penalty grows with lead: +0.8%, +2.3%, +5.9% and +10.3%.

At 320k the fixed-window monitor shows E4b 2.2% higher on reset, 3.0% higher on the four-step mean and 3.9% higher at +8 µs. These are not full scores.

## Second full evaluation · 200,000 sampled targets

| Validation MSE | Original XL | Startup-trained XL | Relative change | Startup wins / 16 |
|---|---:|---:|---:|---:|
| Reset +2 µs | 0.008340 | 0.008554 | +2.6% | 2 |
| Four-step mean | 0.036297 | 0.037592 | +3.6% | 5 |
| Fourth step +8 µs | 0.074792 | 0.078622 | +5.1% | 5 |

Both fits improved on reset since 100k. The fourth-step gap narrowed partly because the original worsened (0.06052 → 0.07479) while E4b improved (0.08751 → 0.07862). Both fits show a local spike at 200k: from 190k → 200k → 210k the fourth-step monitor MSE is 0.05080 → 0.07413 → 0.05553 for the original and 0.05512 → 0.07853 → 0.04880 for E4b.

At 270k the fixed-window monitor shows E4b 0.6% higher on reset, 10.1% lower on the four-step mean and 12.3% lower at +8 µs. That monitor advantage did not persist at the 300k full evaluation.

## First full evaluation · 100,000 sampled targets

| Validation MSE | Original XL | Startup-trained XL | Relative change | Startup wins / 16 |
|---|---:|---:|---:|---:|
| Reset +2 µs | 0.011218 | 0.012760 | +13.7% | 0 |
| Four-step mean | 0.034165 | 0.046183 | +35.2% | 0 |
| Fourth step +8 µs | 0.060518 | 0.087511 | +44.6% | 1 |

Electron M1 accounts for 70.9% of the reset difference and 70.2% of the fourth-step difference. Those shares describe the error, not its cause. Both geometry groups have higher reset MSE at 100k.

The 100k comparison is unusually large. From 90k → 100k → 110k the **monitor** fourth-step MSE changes from 0.07659 → 0.05849 → 0.07137 for the original fit and 0.07375 → 0.08672 → 0.06401 for the new fit. At 130k the new model's monitor errors are lower by 3.4%, 5.9% and 6.2% respectively. Monitors use only 16 fixed windows per validation run. We have no full scores at 90k, 110k or 130k.

Both models use four observed frames, the same train32 scales, seed 17, architecture, objective, optimizer, budget and validation windows. All three validation metrics matched exactly before the first update. E4b changes the training support and thus the sampled targets, not the validation support. Full reset covers 12,144 origins; four-step metrics cover 12,096. Average fields and runs equally. Relative change is new/original minus one. The two fits do not isolate padding from the rest of the early transient.

Reproduce from `e1/` using the two private evidence directories containing `identity.json`, `monitor/` and `scores/`. The command checks the original scores against the published E2d table, verifies matched identities and recomputes full metrics from the per-run records. Omit all options to redraw from the public CSV alone.

```sh
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E4b.forecasts \
  --original ORIGINAL_EVIDENCE --trained E4B_EVIDENCE --through 400000
```
