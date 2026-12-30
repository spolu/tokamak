# Cold starts: late growth is not just a time shift

**One run out of six reached 2 ms.** The others stopped on negative electron
perpendicular temperature. In all six, once a visible density disturbance
existed, the fluid took **at least 5–15 times as long** to amplify it
100-fold, depending on shape. Even the survivor missed particle transport.

**Power mismatch:** all three numerical variants used the same target,
one sixth of that measured in the Gkeyll deck. [Direct source audit](POWER.md).
The clock comparison describes these actual trajectories; it cannot assign
the delay to any one equation, closure or numerical choice.

![Whole-domain density fluctuation traces](starts.png)

## Distinguish the seed from amplification

The [earliest archived signal](SEED.md) lies close to the rounding scale.
A smaller seed could delay a solver that otherwise grew at the right rate.
So start a second clock **after** both solvers have a visible signal. Use
electron-density RMS over all cells after removing each instantaneous
(x,z) ring's binormal mean. Compare 10⁻⁴ → 10⁻² of 2 × 10¹⁹ m⁻³, a
hundredfold increase in amplitude (not power).

| Run | Gkeyll first 1% (µs) | Path sheath first 1% (µs) | Gkeyll rise, at most (µs) | Path sheath rise, at least (µs) |
|---|---:|---:|---:|---:|
| 00046 | 10 | 380 | 4 | 20 |
| 00050 | 10 | 472 | 2 | 20 |
| 00194 | 12 | 548 | 4 | 32 |
| 00222 | 16 | 796 | 4 | 60 |
| 00226 | 14 | 582 | 6 | 34 |
| 00254 | 18 | 878 | 6 | 58 |

Use actual Gkeyll timestamps, rounded in the table. Bracket each *observed*
threshold crossing between its first sample above threshold and the preceding
sample. Subtract the latest possible lower-threshold time from the earliest
possible upper-threshold time for the minimum duration (never negative);
reverse the endpoints for the maximum. Both Gkeyll crossings for 00050
occur within one sampling interval: the observed difference is zero, the
true rise need not be instantaneous. These bounds cannot exclude an entire
unobserved crossing and reversal between samples.

Even the most favorable placement inside these intervals leaves a slower
rise in **every shape**. A pure horizontal translation of the observed
growth curves cannot explain the difference. This is not a measured linear
growth eigenvalue. The mean states, their ages, and possibly the dominant
modes are different. A seed can also affect which disturbance grows.
[Exact brackets and alternate thresholds](growth.csv) · [code](../../../../e1/gyrofluid/growth.py).
Exploratory analysis after seeing the traces; not a new held-out test.

## Numerical changes, separately scored

* [Original](PRIMARY.md): all six stopped on negative ion T∥, 168–204 µs.
* **Shared work**: all six stopped again, 197–625 µs. Five fell below zero
  in electron T∥ and one (00194) in electron T⊥, all at z=15. Only 00194
  and 00226 reached 1% density RMS (488 and 524 µs). Halving the time step
  moved the 00222 failure from 199.816 to 233.936 µs. No comparable
  100-frame transport window. [All six](shared/runs.csv) · [two smaller
  steps](shared/fine.csv) · [support](shared/errors.csv).
* **Path sheath**: require enough energy to cross the electrostatic barrier
  from the cell centre, not just from the face. [Why and what changed](SHEATH-PLAN.md).
  All six developed 1% density fluctuations; that does not establish a
  correct instability or turbulence. Five stopped at z=0 with negative
  electron T⊥, 636–999 µs. Both pilot checks ran to the planned 250 µs
  at 4 ns. [All six](orbit/runs.csv) · [fine checks](orbit/fine.csv) ·
  [refinement differences](orbit/refinement.csv).

Halving the step in the last variant gave <0.008% relative L2
disagreement for potential and <0.0002% for densities and temperatures
through 250 µs on both pilots. That is still **before** fluid onset,
not a convergence demonstration for turbulence. Maximum relative energy
defect <4.8 × 10⁻⁷ in every shared and path case. The integral of absolute
numerical work redistributed between thermal reservoirs was 1.21–5.68 times
the initial energy for the path cases. The 2 ms case had signed transfer
−1.46 and absolute transfer 5.68. These are accumulated internal transfers,
not a net loss of total energy. They are too large to treat as a small
perturbation of the perpendicular-pressure equation.

## The 2 ms survivor

00046 (κ=1.2, δ=−0.15) completed all 250,000 SSPRK steps in 4,821 s on
one CPU lane. Positive whole-grid state without clipping, restarts or
neural inputs. Compare the last available kinetic window, frames
900–999 (nominal 1.800–1.998 ms), **not** the fluid's final 901–1000.
Outboard midplane, first open cell. Errors at right use all 34 interior
radii, sum of absolute differences divided by sum of absolute references.

| Quantity | Gkeyll | Fluid | Radial error |
|---|---:|---:|---:|
| nₑ (10¹⁸ m⁻³) | 9.18 | 6.87 | 25.1% |
| Tₑ (eV) | 96.2 | 117.8 | 37.2% |
| Tᵢ (eV) | 167.0 | 162.8 | 10.3% |
| Turbulent particle flux (10²⁰ m⁻² s⁻¹) | 9.80 ± 0.81 | −0.009 ± 0.023 | 89.9% |
| Qₑ (kW/m²) | 18.13 | 0.27 | 94.3% |
| Qᵢ (kW/m²) | −0.70 | +0.04 | 95.4% |

Particle error bars are single block-jackknife standard errors. Fluid
particle flux here is statistically unresolved from zero, **not** a
resolved reversal. Fluid Tₑ and Tᵢ both carry drift and short-sampling
flags. Instantaneous binormal covariance averaged in time also misses
the flux (−0.0094 vs +9.82 in the same units); the discrepancy is not
a peculiarity of pooling times. That cell's density RMS about its
instantaneous ring mean is 0.37 vs 2.44 × 10¹⁸ m⁻³. A near match to Tᵢ
at one site is not transport recovery.

Only 00046 and 00254 supported the earlier common 800–998 µs window.
Their turbulent particle-flux radial errors were 76.0% and 88.3%.
00254 stopped at 998.968 µs **after** the last common output. None of
the six kinetic archives supports a direct 2 ms comparison. Do not rank
models by this selected survivor.

[All clocks and budgets](starts.csv) · [all windows, including unsupported
ones](orbit/errors.csv) · [profiles, error bars and flags](orbit/profiles.csv) ·
[reference profiles](primary/profiles.csv) · [shared trace](shared/onset.csv) ·
[path trace](orbit/onset.csv) · [reference trace](primary/onset.csv) ·
[plot and aggregation](compare_start.py). Shared and path CSVs omit identical
Gkeyll rows already in primary; both full reductions were repeated and
byte-identical. Solver revisions and command lines in the [index](README.md).
Reference: [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff),
[TCV dataset](https://doi.org/10.5281/zenodo.20146930).
