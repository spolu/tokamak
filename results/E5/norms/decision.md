# E5 · Scale with relative L2

**Decision · 25 December 2026. Close the loss study. Train new scale-up fits with per-field relative L2 (C).** It cut reset MSE by 14.7% and +8 µs MSE by 25.3% versus the matched XXL MSE fit. Only C passed the warm physical screen. Keep [standardized MSE](../../../PROTOCOL.md#shared-training-objective) for forecast comparisons, early stopping and checkpoint selection.

**Keep the MSE-trained XXL 1.6M as the cold transport benchmark.** Relative L2 lost sustained transport in six cases. Neither model has demonstrated reliable shape ranking. Both failed the whole-trajectory cold grid check in every case.

## Why relative L2

On the same 16 validation simulations, relative L2 reduced short-forecast MSE at every measured horizon below in all 16 cases. It passed the warm physical screen without giving up fluctuation power. Its advantage extends beyond the pass threshold: **14 of 15** warm radial diagnostics have lower median relative L1 error, including both temperatures and both conductive heat profiles. The exception is radial velocity RMS (8.76% → 10.08%). The 15 diagnostics are correlated, not independent replications.

| XXL 1.6M · seed 17 | MSE | Relative L2 |
|---|---:|---:|
| Reset MSE | 0.002887 | **0.002461** |
| Four-step mean MSE | 0.008028 | **0.006132** |
| +8 µs MSE | 0.014851 | **0.011088** |
| Warm stable | 0/16 | **16/16** |
| Warm power | 21/21 | 21/21 |
| Warm correction MSE | 3.880 × 10⁻⁷ | **3.208 × 10⁻⁷** |
| Warm electron temperature profile error | 10.28% | **4.00%** |
| Warm ion conductive heat profile error | 63.53% | **40.33%** |
| Warm turbulent particle flux profile error | 14.02% | **13.94%** |

The warm particle-flux profile is effectively tied. At the separatrix alone MSE has smaller absolute warm flux error in 10/16 runs. Passing the screen does not mean every cell is physical or every transport observable improves.

## Why not retire MSE

| Cold transport | MSE | Relative L2 |
|---|---:|---:|
| ≥ half the reference separatrix flux at 800–998 µs | **16/16** | 15/16 |
| ≥ half in the final 100 frames | **16/16** | 9/16 |
| Inward in the final 100 frames | **0/16** | 6/16 |
| Median absolute relative separatrix flux error, final | **18.55%** | 85.78% |
| Complete final radial flux profiles | **16/16** | 15/16 |
| Median relative L1 radial flux error, final | **19.39%** | undefined; bounds 77.50–86.86% |
| Whole-grid passes, final 100 frames only | 0/16 | **13/16** |
| Whole-grid passes, entire trajectory | 0/16 | 0/16 |

MSE has smaller absolute final separatrix particle flux error in 11/16 runs and electron heat flux error in 12/16. All six relative L2 reversals pass the final-window grid check. This rules out using that check alone to choose a model. The [equal-age traces](diagnosis/README.md) already show potential damping and density buildup before most sustained transport losses.

## What changes if the goal is shaping?

A [cold start](../../../PROTOCOL.md#e3b--shaping-trends) tests whether geometry, power and the initial state suffice. A warm start supplies four turbulent frames from the target geometry. Those observations already contain part of the shape response. For screening a new design without running Gkeyll to turbulence, **cold transport is a requirement, not a secondary metric**.

The cost of switching to relative L2 depends strongly on duration. Median absolute relative separatrix flux error is 24.7% for MSE versus 23.9% for relative L2 at the common age of 800–998 µs. Over each archive’s last 100 frames it is 18.6% versus 85.8% (4.6×). The latter windows differ in simulation age. The [matched-age analysis](diagnosis/README.md) shows why the earlier flux score alone is not enough.

**Predicting the shape effect is a separate test.** At the separatrix, subtract the negative-δ turbulent electron particle flux from the positive-δ flux at fixed κ, |δ| and heating power. Compare this difference with the corresponding Gkeyll difference in all eight validation pairs. Errors below are median absolute errors in the difference, in 10²⁰ m⁻² s⁻¹. A zero prediction assumes no effect of changing triangularity.

| Cold window | Sign correct · MSE | Sign correct · relative L2 | MSE error | Relative L2 error | No-change error |
|---|---:|---:|---:|---:|---:|
| 800–998 µs | 4/8 | 5/8 | 3.17 | 1.06 | **0.84** |
| Final 100 frames | 4/8 | 5/8 | 2.52 | 1.45 | **0.87** |

In the final window, MSE and relative L2 each get 2/4 signs right at κ = 1.2; at κ = 1.8 they get 2/4 and 3/4 respectively. Only one of the eight reference contrasts meets the [resolution rule](../../E4b/compare.py); both get its direction right. Neither beats predicting no change on median error. Relative L2’s six reversals affect both members of three pairs. Subtracting two nearly zero fluxes can give a small contrast error for the wrong reason. These are local midplane measurements, not integrated confinement.

## When to revisit

**Only if scale-up falls short.** Check forecast skill, warm physical validity, sustained cold transport and the paired shape response. Compare cold predictions with Gkeyll at both common age and archive end. A better reset score does not offset lost transport. No further loss sweep or checkpoint replay is planned.

One seed and two endpoints cannot establish a robust loss ranking. The [MSE checkpoint history](../grid/README.md) ranges from 5/16 half-flux recoveries at 1.44M to 16/16 at 1.6M. Keep the tests sealed.

## Basis

[Forecast comparison](pairs.md) · [Warm screen](physics/screen.csv) · [Radial diagnostics](physics/radial-summary.csv) · [Separatrix cases](physics/separatrix.csv) · [Definitions and missing support](physics/README.md)

For each diagnostic compare the two warm medians only with 16 complete profiles per fit. For the cold separatrix use the median of the 16 casewise absolute errors `abs(predicted/Gkeyll − 1)`, not the absolute error of the median ratio. For paired wins compare `abs(predicted − Gkeyll)` on the same case and window. The two fits used the same initial weights, controls, sampler, batch and schedule, but different GPU rank layouts. These are validation results. The training decision applies prospectively and changes no evaluation threshold.
