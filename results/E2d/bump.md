# FAFT zero-shift · why does rollout error rise near 200k?

**The main effect is amplification during free prediction.** There is no learning-rate restart at 200k targets (50,000 updates). Reset scores move much less than fourth-step scores. The bump appears in training and validation windows, then recedes. It is not a permanent loss of convergence.

[![Fourth-step error around 200k and relative change by forecast lead](bump.png)](bump.png)

## What changes?

M and XL peak locally at 200k, L at 210k. To cover both, compare the mean error at 200k and 210k with the mean at 190k and 220k. This is a retrospective description, not a significance test. All four leads use the same 256 fixed validation windows. The first prediction sees four observed frames. The fourth sees one observation and three predictions. Training only scores the next frame.

| 1M schedule | +2 µs | +4 µs | +6 µs | +8 µs | Runs worse at +8 | Electron M1 share of +8 increase |
|---|---:|---:|---:|---:|---:|---:|
| M | +6.5% | +10.5% | +13.6% | +16.7% | 13/16 | 86.1% |
| L | +5.9% | +12.1% | +14.6% | +15.3% | 13/16 | 92.8% |
| XL | +6.6% | +13.9% | +19.2% | +24.8% | 14/16 | 80.5% |

Electron M1 is the first parallel velocity moment (density times mean parallel velocity). Its share is the change in that field's fourth-step squared error divided by the summed change across all nine fields. This identifies **where the error appears**, not which input or physical process caused it. On the 512 training windows, fourth-step MSE also rose by 25.5%, 19.8% and 25.8% for M, L and XL.

Full validation at 200k confirms the level: fourth-step MSE was 0.084598, 0.062012 and 0.073778 versus 0.085133, 0.062169 and 0.073697 on the monitor. There are no full scores at 190k, 210k or 220k.

## Why then?

- **Shared training draws are a plausible trigger.** All sizes and both budgets used the same ordered batches of four. Replaying the sampler reproduced the stored 50,000-update state. The 400k fits show a similar bump despite a different learning rate. These runs are not independent replications.
- **No evidence of exploding gradients at the checkpoint.** For each 1M fit, even the largest gradient norm in the 100 updates ending at 200k was below that fit's 98th percentile across updates 35,001–62,500. The score is measured before the full evaluation runs, so that evaluation cannot cause the spike.
- **The learning rate may affect sensitivity, but does not explain the timing alone.** At 200k the 1M schedule was at 0.000278, the 400k schedule at 0.000169. On the original 200k schedule, M had already decayed to 0.000030. Its full fourth-step MSE was 0.054472 versus 0.084598 and 0.088483 on the two longer schedules. The schedules also differ in warmup and prior optimization history.

A small change in the one-step map can have a much larger effect on generated inputs. These logs do not establish which batch, parameter update or feedback path caused the change. All fits used one seed.

[1M measurements](big/losses.csv) · [400k measurements](double/losses.csv) · [Original 200k](../E2/README.md) · [Plot code](bump.py) · [Training loop](../../e1/forecast/fit.py)
