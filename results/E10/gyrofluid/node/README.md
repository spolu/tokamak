# E10 · Stable to 32 µs, still the wrong wave

**Changing only the electrostatic twist kept all four cold runs physical to 32 µs.** The original field solver stopped in all four. With measured initial slopes, both negative-triangularity runs also passed. But the new solver did not recover Gkeyll’s onset or phase. In the cleanest comparison, the model put **93% of k11 power in the second radial cell**, versus **25% in Gkeyll**.

[Plan](PLAN.md) · [Starting states](STARTS.md) · [Decisions](decisions.csv) · [Checks and failures](AUDIT.md) · [Reproduce](REPRODUCE.md)

## What changed

On a closed field line the potential at one parallel end samples a shifted copy of the other end. The original solver **C** used each radial cell’s center to choose that shift. Two adjacent cells could assign different potentials to their shared point. **N** evaluates the shift at the point itself. This removes that jump but also changes interpolation phase and smoothing. The plasma connection, four moments per species, work, sources and pressure corrections stayed fixed. Both solvers computed the potential at every stage.

The [previous test](../twist/README.md) used artificial waves through 4 µs. **No artificial waves here.** Two inspected training shapes, κ = 1.7, δ = −0.6 (NT) and +0.6 (PT), 1 MW per species. Two independent starts per shape: cold, or a prescribed perturbation retaining measured radial density slopes at 8 µs NT / 12 µs PT. No later Gkeyll field entered the solver. Each start ran with 1,000 and 2,000 steps per interval, in that order in paired entries below.

| Start | Original C: last accepted µs | Shared N: last accepted µs | N full-screen pass at both steps? |
|---|---:|---:|:---:|
| NT cold | 14.892 / 15.046 | 32.001 / 32.001 | Yes |
| PT cold | 20.343 / 20.348 | 32.002 / 32.002 | Yes |
| NT measured | 15.186 / 15.309 | 32.001 / 32.001 | Yes |
| PT measured | 20.661 / 20.784 | 32.002 / 30.915 | No |

N reached the last clock numerically in **7/8**, physically in **6/8**, passing the planned **3/4 starts** survival test. C scored 0/8 on both. Both PT measured runs failed the full corner check before their first forecast, as did their controls. Physical here means passing the [specified checks](SCORING.md), not agreement with kinetic physics. [All 16 dispositions](runs.csv).

## Cold starts: k4 loses its majority

At the last shared test clocks C had a resolved k4 with 97.7–99.6% of nonzero electron density power. Both shapes passed the [suppression test](suppression.csv) at both timesteps.

| Clock | C k4 RMS / n₀ | N k4 RMS / n₀ | N k4 power share |
|---|---:|---:|---:|
| NT 14 µs | 0.00530 / 0.00336 | (3.49 / 2.96) × 10⁻¹⁵ | 0.062 / 0.066% |
| PT 20 µs | 0.0362 / 0.0361 | (5.08 / 8.00) × 10⁻⁵ | 3.25 / 6.80% |

The NT k4 amplitudes are below the 10⁻¹³ n₀ resolution threshold. Do not interpret their ratio as a precise attenuation factor. In PT the reduction was **713× / 451×**. No N cold save from 6 through 32 µs had a resolved k4 with ≥50% of power. This is not elimination: k4 briefly ranked first in PT at 16 / 18 µs with only 24.9 / 36.8%, and reached 28.7% in coarse NT by 32 µs. [All saves](waves.csv) · [Returns](returns.csv).

![Cold electron fluctuations and k4 power shares for both field solvers and Gkeyll](cold.png)

**Neither shape passed onset.** Gkeyll first exceeded 1% at 12 µs NT and 16 µs PT. N crossed at 28 µs in coarse NT, never at a saved clock in fine NT, and at 22 µs in both PT runs. At the weaker 10⁻⁴ threshold, N lagged by eight frames NT and three PT. [Crossings](onset.csv).

At **32 µs** the PT total RMS looked close: 2.62 / 2.85% of n₀ vs 3.01% kinetic. But k3 held 69.7 / 69.6% of N power. Gkeyll put **97.1% into k7**, which held only **0.66 / 0.56%** in N. Despite agreeing on the peak, the two PT fluid patterns had signed cosine **−0.615** with each other. In NT the cold peaks differed even in mode number: k10 / k12 vs kinetic k7. The kinetic peak itself changed since early NT onset at k11. [Spectra](spectrum.csv) · [Timestep comparisons](steps.csv).

![At the final cold clock, both kinetic cases peak at k7; neither shared-node solver does](spectrum.png)

## Measured start: k11 grows in the wrong place

NT isolates a second problem. With the measured perturbation the solver grew k11 rapidly. The two N timesteps agreed on gain within 0.04% at every test clock and on the k11 pattern to cosine >0.99999. That repeatability did not give the right answer.

| NT k11 | N gain from 8 µs | Gkeyll gain | Signed cosine | Holding the seed fixed | Relative phase |
|---|---:|---:|---:|---:|---:|
| 10 µs | 101 | 148 | +0.714 | +0.928 | −31° |
| 12 µs | 1,679 | 3,515 | +0.480 | +0.496 | −55° |
| 14 µs | 2,351 | 3,049 | −0.361 | +0.607 | −135° |

Fine step shown. Both timesteps missed the factor-two amplitude band at 12 µs (0.478× kinetic). **Neither beat persistence at any of the three clocks.** Changing C to N shifted the signed cosine by less than 0.002 in all six NT comparisons. [Growth and phase](growth.csv) · [Control fidelity](replication.csv).

![NT k11 radial power and signed cosine against Gkeyll, with persistence and phase-only bounds](phase.png)

The [post hoc radial split](DETAIL.md) shows the mismatch **before the first x0 repair**. From identical initial k11 shares, the innermost cell x0 fell to 23.4% in N vs 53.7% in Gkeyll at 10 µs. The x0 correction first acted at 10.525 / 10.526 µs. The outer limiter had already acted. The mismatch cannot require an earlier x0 repair; this does not exclude other boundary or numerical effects.

By 14 µs N had 6.3% at x0 vs 71.5% kinetic, and 93.0% at x1 vs 24.9%. The x0 wave was almost reversed (179°). Excluding x0 left a negative cosine of −0.339. Even one optimal global phase change could reach only **0.513**, below the required 0.70. Allowing three independent phase changes, one each for x0, x1 and the rest, still bounds the cosine below **0.595**. That is less than holding the initial wave fixed. [Derivation](AUDIT.md#why-a-phase-shift-is-not-enough) · [Radial terms](bands.csv).

**PT k7 remains physically unresolved.** The already flagged N runs grew k7 by 36.1 / 45.9 at 18 µs, vs 1,108 kinetic. The numerical gains disagreed by 21.4%, with cosines −0.310 / −0.505 to Gkeyll. The original controls also failed four of six historical comparisons. These numbers cannot establish a physical improvement.

## Interpretation

The field connection explains a major numerical failure, not the missing kinetic response. A large cold-start benefit coexists with almost unchanged early NT k11 phase error. Even the six fully screened completions had **92–1,080%** relative radial particle-flux error at the final snapshot. These are single clocks, not transport averages. The conservative correction also repeatedly redistributed substantial energy. [Snapshot errors](errors.csv) · [Numerical audit](AUDIT.md).

The next discriminating measurement is the **first 8→10 µs NT interval**: why does the fluid amplify k11 in x1 while under-amplifying it in x0, before the inner pressure rule acts? Compare the radial and binormal flux contributions to each cell’s complex density change. No such intervention, new kinetic run or wider shape scan is part of this test.

Training data and geometry: Antoine C. D. Hoffmann and the Gkeyll dataset team, [dataset](https://doi.org/10.5281/zenodo.20146930) · [paper](https://doi.org/10.1088/1741-4326/ae4eff). No holdout, speedup, late transport or shaping claim.
