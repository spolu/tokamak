# E5 · e5-ensemble

[Evaluation plan](PLAN.md) · [Frozen replay implementation](../../../e1/m_ensemble.py) · [Four original models](../m222/README.md) · [Trajectory averages and coverage](trajectory/site-errors.md)

## Independent trajectory averages

**A + F + I + D reduces cold Edge Error and both warm separatrix and SOL errors below all four individual models.** It does not beat A or I at the cold separatrix. The ensemble predicts a physical statistic, not a more stable field trajectory.

Use the terminal M222 fits: A = MSE, D = MSE + realizability (λ=1), F = relative L2, I = MSE + signed ion heat. Average signed quantities across members at each radius **after** each independent replay. Only then take absolute errors. Each member must have a valid measurement. No new inference for this comparison.

| Ensemble | Cold Edge | Cold Separatrix | Cold SOL | Warm Edge | Warm Separatrix | Warm SOL | Complete profiles cold / warm |
|---|---:|---:|---:|---:|---:|---:|---:|
| A + D | .4004 | .5430 | .5716 | .1677 | .2554 | .2499 | 14 / 14 |
| F + D | .3712 | .7188 | .4165 | .1161 | .2459 | .2391 | 11 / 16 |
| A + F + I + D | .3417 | .5115 | .4109 (13) | .1340 | .2229 | .2184 | 6 / 7 |

All usable simulations, 16 unless noted. On the same 13 cold SOL cases the three means are **.5368 / .3868 / .4109** respectively. This changes which estimate has the lowest error. The other five sites have complete support across these seven estimators. Lack of support away from the three sites still breaks a full radial profile.

| Ensemble | Cold Γ within 20% | Warm Γ within 20% | Cold Qᵢ MAE | Warm Qᵢ MAE | Heating ΔTᵢ |
|---|---:|---:|---:|---:|---:|
| A + D | 9/16 | 10/16 | 2.48 | 1.38 | +1.94 |
| F + D | 4/16 | 12/16 | 3.94 | 1.58 | +17.67 |
| A + F + I + D | 9/16 | 11/16 | 2.52 | 1.29 | +9.25 |

Separatrix turbulent particle flux Γ and signed conductive ion heat Qᵢ (mean absolute error in kW/m²) use the final 100 frames. Heating is the mean separatrix ion-temperature change in eV between 0.1 and 1 MW at 800–998 µs. All four geometry pairs measured. Gkeyll gives +59.35 eV. No average restores that response.

[All usable cases](trajectory/available.csv) · [Matched site errors](trajectory/matched.csv) · [Member checks](trajectory/member-diagnostics.csv) · [Pairwise contributions](trajectory/pairs.csv) · [Reduction code](trajectory.py)

The [new parameter and stepwise averages](PLAN.md) require six separate autonomous evaluations. Do not assign their forecast or gate metrics to trajectory statistics. One seed per member, 16 validation simulations, no sealed tests.

Hoffmann et al. [Gkeyll TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff).
