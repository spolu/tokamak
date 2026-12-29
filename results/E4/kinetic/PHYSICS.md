# E4-C · What survives one kinetic initialization?

**A better warm particle-flux profile, not a physically reliable simulation.** Adding kinetics reduced warm radial particle-flux error in 11/16 matched cases with M3 and 11/16 without. All four arms failed the whole-grid checks in every warm and every full cold run. The same frozen model generated every prediction after the first. These are differences between initializations, not four different recurrent simulators.

[Forecast results](README.md) · [Window summary](summary.csv) · [Native clocks](clocks.csv) · [N and K tables](without-m3/) · [M and MK tables](with-m3/)

[![Signed particle flux at the outboard separatrix sample: common cold age, terminal cold age and aligned warm forecast](flux.png)](flux.png)

## Cold starts: a near-correct median can hide two failure modes

**K's median final flux ratio was 0.98, but its median absolute relative error was 100%.** Six cases fell below 1% of the reference in magnitude; six others exceeded twice the reference. Only three finished within 20%. A median of signed ratios can conceal the loss of turbulence in some runs and excess transport in others.

| Separatrix turbulent particle flux | N | M | K | MK |
|---|---:|---:|---:|---:|
| ≥half, 800–998 µs | 11/16 | 12/16 | 9/15 | 13/16 |
| ≥half, final 200 µs | 11/16 | 11/16 | 10/16 | 11/16 |
| Final, magnitude <1% | 5 | 5 | 6 | 5 |
| Final, >2× | 9 | 7 | 6 | 5 |
| Final, within 20% | 0 | 2 | 3 | 0 |
| Final, median absolute error (10²⁰ m⁻² s⁻¹) | 10.13 | 9.62 | 9.13 | 9.16 |
| Final, drift flags | 5 | 4 | 4 | 6 |
| Final, complete 34-cell radial profiles | 7 | 8 | 7 | 7 |

Flux is the signed covariance of electron density and radial E×B velocity from each trajectory's own potential, centered over binormal position and time. Positive is outward. We use cell 12 at z=8, about 0.17 cm outside the separatrix. Half means ≥0.5× a positive Gkeyll value, not accuracy.

- **Near zero:** all 21 cases across the four arms had κ=1.2. Both density and radial velocity RMS fell below 8% of their reference values. The tiny negative fluxes (magnitude <0.4%) do not establish sustained inward transport. For each arm the first above-threshold bin ended at 40 µs in 12 runs; Gkeyll first crossed at 60–100 µs. Early onset did not guarantee sustained turbulence.
- **Overshoot:** 22 of 27 cases above 2× had κ=1.8. Across all cases above 2×, each arm's median density RMS was 1.70–1.77× Gkeyll, while median radial velocity RMS was 0.91–0.97×. Correlation also enters the flux. κ, |δ| and simulation duration covary.
- **Support:** nonpositive density blocks derived profiles at the affected radius. K lacks the common-age separatrix estimate for `00255`; no imputation. With at most eight complete final profiles per arm, no finite upper bound exists for the 16-run median radial error. We keep every drift flag, including five in the Gkeyll final fluxes.

[Flux and RMS: N/K](without-m3/separatrix.csv) · [M/MK](with-m3/separatrix.csv) · [Errors, uncertainty and drift: N/K](without-m3/separatrix-checks.csv) · [M/MK](with-m3/separatrix-checks.csv) · [Onset: N/K](without-m3/growth.csv) · [M/MK](with-m3/growth.csv)

## Heating: the stronger response still misses three quarters

Separatrix Tᵢ at 1 MW minus 0.1 MW, in eV, at the same geometry and age (800–998 µs):

| κ, δ | Gkeyll | N | M | K | MK |
|---|---:|---:|---:|---:|---:|
| 1.2, −0.15 | +47.2 | −76.7 | −75.3 | +8.4 | +10.5 |
| 1.2, +0.15 | +57.9 | +27.6 | +36.6 | +41.5 | +15.6 |
| 1.8, −0.60 | +49.6 | +18.2 | +15.3 | +16.0 | +13.9 |
| 1.8, +0.60 | +82.8 | −26.5 | +31.1 | −19.2 | +17.8 |
| **Mean** | **+59.3** | **−14.3** | **+1.9** | **+11.7** | **+14.5** |

MK got the sign right for all four shapes, but recovered only 24% of the mean response. The mean improvement over M came from one geometry (κ=1.2, δ=−0.15); MK actually moved farther from Gkeyll in the other three. This is a difference between two evolving plasmas, not the instantaneous gain of the network's power input. [Seven age intervals at three sites](heating.csv)

## Warm starts: gains depend on the observable

| 200 µs warm forecast | N | M | K | MK |
|---|---:|---:|---:|---:|
| Radial turbulent particle-flux error | 16.9% | 15.5% | 14.2% | **12.6%** |
| Radial electron heat-flux error | 18.3% | 18.3% | 15.7% | **14.8%** |
| Radial ion heat-flux error | 35.9% | 37.3% | 35.2% | **33.9%** |
| Radial Tᵢ error | 2.6% | **2.4%** | 2.6% | 2.6% |
| Separatrix turbulent flux within 20% | 11/16 | 11/16 | 10/16 | 12/16 |
| Separatrix ion heat-flux sign matches | 12/16 | 15/16 | 14/16 | 13/16 |
| Mean physical correction MSE ×10⁷ | 3.87 | 4.07 | 3.39 | 3.45 |
| Grid / sampled midplane passes | 0 / 16 | 0 / 16 | 0 / 16 | 0 / 16 |
| Fluctuation power passes | 20/21 | 20/21 | 20/21 | 20/21 |

Radial error = sum of absolute discrepancies across all 34 interior radial cells divided by the sum of absolute Gkeyll values, then the median over 16 complete runs. K and MK each reduced ion heat-flux error in 10/16 pairs versus N and M respectively. Nevertheless, **MK worsened the separatrix ion heat-flux sign count** versus M. Species fluxes include grad-B; turbulent E×B flux does not. We do not rank physically ineligible models.

- **Stability:** every warm run exceeded the grid threshold for nonpositive parallel electron temperature. Over 99% of those violations were in the outer six radial cells in each arm. The three sampled midplane sites all passed. All four arms failed the scrape-off-layer Tᵢ fluctuation power check: median forecast/reference power 1.45–1.51×. The check compares median absolute log error with the training 90th percentile. Correction MSE measures the distance to admissible species moments in common train32 units, not an applied repair.
- **Shaping:** positive minus negative triangularity, holding κ, |δ|, power and site fixed. In N/M/K/MK order, warm turbulent flux matched **16/13/14/17 of 24** signs, including **2/2/3/2 of 3** resolved signs. Median absolute contrast errors were 1.29/1.23/0.89/0.79 ×10²⁰ m⁻² s⁻¹; predicting zero contrast gave **0.77**. Warm Tᵢ matched 24/23/24/24 signs, but the observed eight frames already supplied 23/24. No arm beat that input's median absolute Tᵢ contrast error of 2.21 eV.
- **Ion-temperature hole:** `00252` was the only resolved Gkeyll hole in both final and aligned warm windows. Warm outer recovery was +8.03 eV in Gkeyll versus +4.00/+4.36/+4.33/+2.88 eV. All four warm classifications were inconclusive. In the unshifted cold tail N, M and MK predicted absence; K was inconclusive. Missing cases elsewhere remain missing. [Hole definition](../../E3/hole/README.md)

[Radial summaries: N/K](without-m3/radial-summary.csv) · [M/MK](with-m3/radial-summary.csv) · [Signed transport: N/K](without-m3/transport.csv) · [M/MK](with-m3/transport.csv) · [Shape contrasts: N/K](without-m3/shaping.csv) · [M/MK](with-m3/shaping.csv) · [Holes: N/K](without-m3/holes.csv) · [M/MK](with-m3/holes.csv)

## Coverage and checks

All **128 trajectories** finished, with **56,960 autonomous predictions** and no numerical stops. Cold runs started at G₀ with seven null slots and continued through the solver revision change to the native end. Whole cold grid passes: **0/16 per arm**. The common-age window covers frames 400–499; the cold tail covers each simulation's final 100 frames. Warm starts used the latest simultaneous origin with 100 targets left. The warm window ended 0/1/2/3/4 frames before the native end in 1/3/6/4/2 runs. Each forecast uses its own clock for the reference B, preceding A and held-input baseline. Do not compare these warm numbers to unshifted E3 results as matched measurements.

Uncertainty uses five 40 µs blocks. A shape contrast counts as resolved when A and B have the same sign, B is not undersampled and |B| exceeds two combined block standard errors. The 24 comparisons share simulations. Onset uses the first of two consecutive 20 µs bins at or above half the common-age Gkeyll relative density RMS. Blank estimates denote missing support. No clipping, no substitution, no test-set access.

[Whole cold validity: N/K](without-m3/cold-validity.csv) · [M/MK](with-m3/cold-validity.csv) · [Window violations: N/K](without-m3/violations.csv) · [M/MK](with-m3/violations.csv) · [Power: N/K](without-m3/power.csv) · [M/MK](with-m3/power.csv) · [Correction: N/K](without-m3/correction.csv) · [M/MK](with-m3/correction.csv)
