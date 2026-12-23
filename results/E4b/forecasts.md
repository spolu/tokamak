# E4b · Short forecasts during training

**Interim · 23 December 2026 · Full validation through 200k, monitors through 270k.** The startup-trained XL still trails the original at 200k, but the fourth-step gap narrowed from 44.6% to 5.1%. Neither result tests whether turbulence develops from frame zero. That requires the [paired 400k rollouts](PLAN.md).

[Matched scores](forecasts.csv) · [Plot](forecasts.png) · [Code](forecasts.py) · [Original XL 400k](../E2d/double/README.md)

![The startup-trained model has higher error at both full checkpoints. The gap narrows at 200k, and the monitor comparison changes sign repeatedly.](forecasts.png)

## Second full evaluation · 200,000 sampled targets

| Validation MSE | Original XL | Startup-trained XL | Relative change | Startup wins / 16 |
|---|---:|---:|---:|---:|
| Reset +2 µs | 0.008340 | 0.008554 | +2.6% | 2 |
| Four-step mean | 0.036297 | 0.037592 | +3.6% | 5 |
| Fourth step +8 µs | 0.074792 | 0.078622 | +5.1% | 5 |

Both fits improved on reset since 100k. The fourth-step gap narrowed partly because the original worsened (0.06052 → 0.07479) while E4b improved (0.08751 → 0.07862). Both fits show a local spike at 200k: from 190k → 200k → 210k the fourth-step monitor MSE is 0.05080 → 0.07413 → 0.05553 for the original and 0.05512 → 0.07853 → 0.04880 for E4b.

At 270k the fixed-window monitor shows E4b 0.6% higher on reset, 10.1% lower on the four-step mean and 12.3% lower at +8 µs. The monitor comparison has changed direction repeatedly. The next full evaluation is at 300k.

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
  --original ORIGINAL_EVIDENCE --trained E4B_EVIDENCE --through 270000
```
