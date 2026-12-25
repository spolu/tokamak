# E5 · Relative L2 or MSE?

**Recommendation: use relative L2 for the next simulator iteration. Retain MSE as the cold transport benchmark.** Relative L2 is the only completed fit to satisfy the frozen warm screen. Its main unresolved problem is sustaining transport over long cold runs. Neither fit qualifies for end-to-end acceleration: both fail the whole-trajectory cold grid check in every case.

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

**Next decision test, not a launch:** compare the two losses at the same late training checkpoints, with the same warm and cold windows. Report how often each passes the warm screen while retaining outward transport, not just its best checkpoint. The [MSE checkpoint history](../grid/README.md) ranges from 5/16 half-flux recoveries at 1.44M to 16/16 at 1.6M. One seed and two endpoint measurements cannot establish a robust loss ranking. Do not select by looking at sealed tests.

## Basis

[Forecast comparison](pairs.md) · [Warm screen](physics/screen.csv) · [Radial diagnostics](physics/radial-summary.csv) · [Separatrix cases](physics/separatrix.csv) · [Definitions and missing support](physics/README.md)

For each diagnostic compare the two warm medians only with 16 complete profiles per fit. For the cold separatrix use the median of the 16 casewise absolute errors `abs(predicted/Gkeyll − 1)`, not the absolute error of the median ratio. For paired wins compare `abs(predicted − Gkeyll)` on the same case and window. The two fits used the same initial weights, controls, sampler, batch and schedule, but different GPU rank layouts. This is a validation recommendation, not a change to the frozen protocol.
