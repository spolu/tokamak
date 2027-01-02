# E10 · The field map improves. The radial wave does not.

[Plan](PLAN.md) · [Starting checks](START.md) · [Scoring](SCORING.md) · [Coupled slopes](MECHANISM.md) · [Jump penalty](NUMERICS.md) · [Reproduction](REPRODUCE.md)

**Projecting the shifted field fixes a boundary operation, not the incoming wave.** It does not bring back the earlier k4 instability in the short probe. It also does not recover the radial density structure. The main new clue is elsewhere: the numerical penalty at the first radial interface transfers power **into** k11 while it reduces the total squared density. That finding comes from the saved rates, not a second intervention.

One inspected NT training case, `00194`, κ = 1.7, δ = −0.6, 1 MW **per species**. The four-moment model computes potential from evolving charge at every stage. N interpolates the shifted upper potential at shared nodes. P instead projects it onto the receiving cell’s bilinear polynomial, following the [Gkeyll boundary calculation](../slope/CONNECTION.md). Both use the same plasma transport, geometry, work accounting and pressure rule. No later Gkeyll values or neural predictions enter either trajectory.

## What the controlled test settles

![Lower potential errors under three source choices and short signed k4 response](connection.png)

The left panel separates three questions at 10 µs:

1. **Is the boundary calculation right?** Given the measured upper trace, P matches the measured lower k11 trace to 5.23 × 10⁻⁸ relative error. N misses by 89.3%.
2. **Does that suffice with measured charge?** No. A full fluid field solve on that charge leaves 23.4% lower-trace error with P. The upper trace is already off by 23.3%.
3. **What happens when the fluid evolves its own charge?** P misses the upper trace by 85.2% and the lower by 84.7%. Its lower-trace RMS is 0.00648 V versus 0.03314 V in Gkeyll. Across the two inner rings, k11 charge error is 78.8%. Even the corrected map receives a weak wave. [Fields](fields.csv) · [Charge](charge.csv) · [Signed error split](split.csv).

Only the third row uses autonomous endpoint data. P recovers a binormal jump absent in N, but not its size. At 10 µs the fluctuating binormal drift acting on mean density gives a slope rate of 1.38 × 10⁻⁴ per µs in P, versus 2.12 × 10⁻⁷ in N and 8.72 × 10⁻⁴ on the measured fields. That is about **651× N but only 16% of the measured-field action**. Nearly all of P’s squared rate is in the receiving parallel cell. These are three evaluations of the **fluid** stencil, not kinetic fluxes.

The right panel tests the earlier [k4 failure](../twist/README.md) separately, with matched positive and negative perturbations around a cold control. At 4 µs the full-seed coarse gain is **1.113× P vs 1.212× N**. P/N = 0.91832–0.91833 across both timesteps and the half seed. Both maps peak at x9, z12. Both pass the isolation and sensitivity checks. This rules out a large increase in this probe, not late-time spontaneous growth. [Signed controls](probes.csv) · [Quarter intervals](quarters.csv) · [Decisions](guard.csv).

## The missing wave

Measured radial-slope start at 8.001236 µs → 10.001199 µs. Fine timestep below. Gains are amplitude ratios, not power ratios. The common x coefficient is the sum of the two cells’ radial density slopes divided by √2. Opposite xy is the difference of their mixed radial–binormal slopes divided by √2. The joint score concatenates both over all 16 parallel cells.

| k11 measurement | Gkeyll | N · shared nodes | P · projection |
|---|---:|---:|---:|
| Whole cell-mean gain | 147.90× | 100.62× | 100.39× |
| Common x gain | 137.32× | 23.36× | 23.32× |
| Opposite xy gain | 143.31× | 13.45× | 13.42× |
| Joint gain | 139.30× | 20.66× | 20.63× |
| Joint complex error | 0 | 95.639% | 95.630% |
| Full binormal slope error | 0 | 74.92% | 75.00% |
| Two-cell mean error | 0 | 69.51% | 69.58% |
| Whole-wave signed cosine | 1 | .7136 | .7129 |
| Phase, reference relative to model | 0° | −31.38° | −31.44° |
| Radial peak | x0 | x1 | x1 |

**Primary test failed at both timesteps.** P reduced joint error by 0.0097% relative, not the required 10%. The change in the joint vector was just 0.246% of its kinetic norm. Both other errors rose. Neither map beat the unchanged starting wave’s cosine of .9283. Both missed the radial winner. [Scores](scores.csv) · [All modes](modes.csv) · [Contrasts](contrasts.csv) · [Decisions](decisions.csv).

![Radial and mixed slope gain, and concentration of the two fields at the common interface](radial.png)

Within 0.2 µs the fluid’s common x amplitude fell to 47% of its starting value while opposite xy still held 107%. By 10 µs the two facing traces held only 50.3% of P’s binormal-slope intensity versus 96.7% in Gkeyll. There are no intermediate kinetic observations. [Why the two slopes separate](MECHANISM.md).

## What to test next

At the last snapshot the first radial penalty contributes **+0.293/µs** to P’s two-cell k11 squared-density growth, despite damping the sum over all modes. The speed variation multiplying the **mean density jump** contributes +0.420/µs. Its electric part dominates. The [penalty analysis](NUMERICS.md) explains why that can happen. The [slope analysis](MECHANISM.md) also finds a reversal in the direction of exchange between the two coefficients. Neither result proves the penalty caused that reversal.

A useful next test would isolate the varying-speed × mean-jump term while preserving the original jump damping, common face transfer and field-work balance. Include a same-state control and a paired stability check. **Not run here.** Removing numerical damping indiscriminately is not a closure.

## Scope

20/20 numerical and physical completions, 50,000 accepted updates. Four measured trajectories, four cold controls and twelve signed probes; not twenty independent plasmas. Zero inner repairs. The outer limiter operated in the measured interval. No retries. No claim about late turbulence, other shapes, required moment count or speedup. The [audit](REPRODUCE.md) includes all dispositions, primary and post hoc definitions, and checks on independent implementations.

Reference: Antoine C. D. Hoffmann and the Gkeyll dataset team, [TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) and [paper](https://doi.org/10.1088/1741-4326/ae4eff). The short kinetic comparisons use the [matched original-revision replay](../autonomous/STARTUP.md), not later long-archive clocks.
