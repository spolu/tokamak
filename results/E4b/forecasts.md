# E4b · Short forecasts during training

**Interim · 23 December 2026 · 100k full evaluation, monitors through 130k.** The startup-trained XL has higher error at the first full checkpoint, but the fixed-window comparison reverses on either side of it. Neither result tests whether turbulence develops from frame zero. That requires the [paired 400k rollouts](PLAN.md).

[Matched scores](forecasts.csv) · [Plot](forecasts.png) · [Code](forecasts.py) · [Original XL 400k](../E2d/double/README.md)

![Validation error difference between the two schedules. The startup-trained model has higher error at 100k but lower monitor error at 90k and 110k.](forecasts.png)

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
  --original ORIGINAL_EVIDENCE --trained E4B_EVIDENCE --through 130000
```
