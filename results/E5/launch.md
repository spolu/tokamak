# E5 · Production launch

**23 December 2026, 18:52 CET.** All three fits started on the same eight-H100 node. The first 500 optimizer updates per fit passed independent readback, sequence, learning-rate and finiteness checks. This is a launch record, not a model comparison.

[Plan](PLAN.md) · [Training code at launch](https://github.com/spolu/tokamak/tree/67a291814935e8ff35b079238bfafc6062aa5715/e1/forecast) · [Terminal evaluation](../../e1/freerun/e5_replay.py) · [E0 closeout](../E0/train220.md)

## Data and startup

We verified 440,000,094,157 bytes of selected inputs and references from 220 training and 16 validation simulations. No test data. All 28 training groups remain. We excluded only the [four unavailable archives](PLAN.md#available-training-runs). Train220 has 181,003 native frames and **180,783 next-frame targets**. The first frame of each run provides the real initial condition and contributes to normalization, never as a prediction target.

All three groups checked the four earliest histories in every training run against the packed frames, geometry and controls. The first forecast uses `[0,0,0,G₀]`, where zero is literal **after** normalization. Serial replay of seed 17 gives [all 660 padded targets](PLAN.md#startup-coverage-before-training) in each full schedule. During training each group checks its actual draws against the serial stream every 10,000 updates.

We recomputed train220 field scales from 2,502,185,472 cells per field and checked them independently during packing. The matched 32-frame scoring support gives 173,963 training reset targets and 12,144 validation reset targets. Equal-run persistence MSE: **0.16347873 training, 0.16077849 validation**. The earlier train32 scales are not the E5 scoring scale.

## Concurrent preflight on the production inputs

| Fit | GPUs | Targets/s | BF16 predictions/s | Save + readback | Peak allocation per GPU | Exact next update |
|---|---:|---:|---:|---:|---:|---|
| XL 1.6M | 2 | 62.15 | 163.74 | 4.89 s | 3.87 GiB | Yes |
| XL 3.2M | 2 | 62.39 | 164.42 | 4.85 s | 3.87 GiB | Yes |
| XXL 1.6M | 4 | 63.34 | 154.32 | 15.86 s | 5.02 GiB | Yes |

Rates cover 100 optimizer steps per group after eight warmup updates. The simultaneous scoring check used 17,600 predictions per group on training data only. Worst relative loss difference from a full-batch single-device FP32 reference: **0.00389%**. Minimum gradient cosine: **0.9999879**. Each group reproduced its next draw, learning rate, loss, gradient norm and parameters after a same-layout restore. None of the preflight updates entered production.

Fresh processes reset seeds, optimizers and schedules. Both XL jobs produced identical initial training, validation and four-step monitor records, including all per-run values. Their warmups differ by design. The first 500 steps averaged 61.1 / 60.9 / 62.6 targets/s respectively, excluding evaluation and publication.

At preflight rates, the [calculator](estimate.py) projects another **19.0 hours** at admission, including a two-hour allowance. The slowest job determines node time. First full validation at 50,000 updates per fit; no model selection from monitors. Evaluate cold and warm physics, including the ion-temperature hole, on each actual terminal checkpoint.
