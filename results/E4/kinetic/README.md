# E4-C · Does a kinetic snapshot improve the next forecast?

**Interim · 320k of 640k targets per arm, 28 December.** Adding the kinetic snapshot to third moments reduced reset MSE by **0.78%** (11/16 simulations). Without third moments it reduced reset MSE by **1.16%** (10/16). Neither gain approaches the [5% endpoint criterion](PLAN.md#decision-and-follow-up). Training continues.

| Extra information at the origin | Reset +2 µs | Four-step mean | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| N · None | .006053 | .014132 | .024935 | 4.120 |
| M · Third moments | .006020 | **.014065** | **.024821** | 4.119 |
| K · Kinetic | .005983 | .019298 | .037386 | 4.260 |
| MK · Both | **.005973** | .014377 | .025782 | 4.265 |

Full validation on the same 16 simulations: 2,424 reset and 2,411 four-step origins. Lower standardized nine-field MSE is better. Each arm predicts only the first step. The same frozen dense XL continues every forecast, with no later M3 or kinetic observations.

[![Matched validation forecasts by training exposure](progress.png)](progress.png)

**The kinetic-only result reversed at longer leads.** At 240k, K beat N at +8 µs by 18.06% (14/16 wins). At 320k, K lost all 16 by a mean error ratio of +49.93%. Its own reset improved 13.80% over that interval, but its +8 µs error rose 53.21%. K already trails N at +4 µs in all 16 runs.

Electron M1 accounts for 94.50% of the K–N gap at +8 µs; the other eight fields combined are 14.14% worse. MK did not show the same spike: its +8 µs error was 3.87% higher than M's. This tests how the frozen model propagates different first predictions. It does not show that kinetic information harms autonomous transport.

[Plan](PLAN.md) · [Scores](progress.csv) · [Paired changes and wins](matched.csv) · [Reducer](compare.py). Changes use the ratio of run means minus one; negative favors the named arm. One seed, no sealed tests.
