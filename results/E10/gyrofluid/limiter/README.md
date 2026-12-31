# E10 · The limiter distinguishes a cold start from a growth test

[Plan](PLAN.md) · [equations and fluxes](METHOD.md) ·
[numerical work](WORK-PLAN.md) · [geometry discovery](VOLTAGE.md) ·
[reproduction](REPRODUCE.md) · [previous DG panel](../spatial/README.md)

**All eight cold starts now pass the 2 µs screen. None of the 104
integrations initialized with measured perturbations reaches 2 µs.**
Every stop is a nonpositive electron parallel temperature in one
of the first two open radial cells, adjacent to the limiter. We still
cannot compare the autonomous instability gain to Gkeyll.

Two findings explain why passing a field check or conserving energy is
not enough:

1. **The wrong voltage difference can hide behind a good face voltage.**
   Accounting for variation of the static Miller geometry inside the
   cell reduced upper-end zonal drop error from 49–88% to 1.6–1.7%
   in an [additional-clock check](VOLTAGE.md). This is an instantaneous
   reconstruction. The new field estimator was **not** in the runs.
2. **Where the code debits electrical work matters.** Both tested
   allocations of penalty work cool the low-pressure node. Reducing
   its share of the debit reversed the **net** initial temperature
   tendency and delayed failure. It did not prevent it.

![Geometry and voltage](voltage.png)

## What we evolve

This is a full-density electrostatic moment model, not a velocity grid
or a neural network. For each of electrons and ions the four-moment
control evolves density, parallel momentum, total kinetic energy and
perpendicular pressure. Six adds raw v∥³ and v∥v⊥²/2 moments. Their
central parts represent the two parallel heat fluxes. Both start
at zero; four keeps them zero, six evolves them. Higher moments come
from a truncated shifted Hermite–Laguerre expansion. Potential comes
from charge at each Runge–Kutta stage, not the reference potential.

All eight spatial coefficients of each moment remain dynamic.
The two-species models have 64 or 96 dynamic numbers per spatial
cell, excluding potential, against 9,216 in the kinetic distribution.
These ratios do not measure speedup. The [equations](../spatial/METHOD.md)
include parallel streaming, E×B, curvature and grad-B drifts,
electric and mirror forces, collisions, heating, recycling and wall losses.

We changed the spatial operator, not the velocity truncation. For the
last closed line x11 and open lines x12–35 we replaced the radial and
parallel polynomial transport with two control volumes per direction.
The inner radial layer x0–1, where [native growth starts](../autonomous/ONSET.md),
keeps full DG transport. So does y everywhere. We changed how charge
transfer and potential work couple at the interfaces and open ends.
[Local and global checks](METHOD.md) cover both species, resolutions and
orders. No floor, masking, state clipping, artificial seed or retry.

## Outcomes

Two inspected training pilots only: 00194 (NT), 00222 (PT), κ=1.7,
|δ|=0.60 and 1 MW **per species**. We use 24 and 48 binormal cells
on the same sector. The 2 µs nominal durations use actual replay
clocks. Two equal-step counts per growth interval, 1,000 and 2,000;
one for cold. No selection. **120 planned dispositions**: 88 in the
[main panel](PLAN.md), 32 in the [work comparison](WORK-PLAN.md).

| Initialization and work | Four, ns | Six, ns | Integrations |
|---|---:|---:|---:|
| Native NT | rejected | rejected | 0 |
| Native PT | 2–3 | 2–3 | 12 |
| Native PT, pressure split | 106–108 | 122–127 | 12 |
| Project second moments at the ends | 44–63 | 50–80 | 20 |
| Same end projection, pressure split | — | 122–136 | 10 |
| Flat subcell background | — | 108–160 | 10 |
| Restore measured inner density slopes | 124–163 | 108–161 | 20 |
| Restore estimated slopes | — | 108–160 | 10 |
| Restore measured slopes, pressure split | — | 156–228 | 10 |
| Cold | ≈2,000 | ≈2,000 | 8 |

Last accepted elapsed time, not the time of an interpolated crossing.
For the 52 paired growth comparisons, halving the timestep changes
accepted time by at most 1.01 ns. That is a large *relative* change
on a 2–3 ns stop. These are not converged growth measurements.

![Every numerical attempt by horizon](stops.png)

* **Native:** all eight NT growth attempts remain rejected. The initial
  DG state already has negative electron T∥ at interior Gauss points.
  Original PT starts have bad extrapolated traces. The new equal-share
  flux stops even sooner than [earlier DG](../spatial/README.md)
  (2–3 vs 6–8 ns). On the same native PT state, the pressure split
  extends the last accepted time to 106–127 ns. Four still fails
  at the upper end; six now fails at the lower end.
* **Modified starts:** the end projection changes only z-odd second
  moments at both open ends, retaining all densities and flows. It
  does not remove all invalid traces. The 50 flat, radial, rule
  and pressure-weighted radial integrations show no recorded active
  trace failure, but all still stop. They start from a binormally
  uniform correction to the within-cell background, keeping
  every lower-moment mean, nonzero y mode and charge coefficient.
  They pass the initial screen. Restoring the common density slope,
  measured or reconstructed, never makes the 2 µs endpoint reachable.
  Even with identical inputs the new six-moment flat control stops
  much sooner than the old DG contrast. The limiter change is not
  a general improvement.
* **Locations:** 50 stops at x12 z15, 50 at x12 z0 and four at x13 z0.
  All 72 six-moment seeded integrations also encounter a necessary
  fourth-moment Gram failure at x12. This tests the implied closure,
  not measured kinetic fourth moments. We report the active hybrid
  traces and retain the original full-polynomial screen separately.
* **Cold:** the previous full-DG operator completed 6/8 and passed
  0/8 strict screens. The new operator completed and passed 8/8,
  including the extrapolations not used by the hybrid flux. But
  final density fluctuations are at most 1.2 × 10⁻¹³ n₀. A symmetric
  short trajectory need not develop a seed or amplify a measured one.

## The electric energy debit

![Temperature-rate changes](thermal.png)

At the PT upper limiter (Ny24, frame 6, x12 y0 z15, node 4), the
electron parallel temperature starts at **4.85 eV**. The parallel
penalty transfers particles toward the wall across a −134.23 V drop.
Its electrical contribution alone cools this node by 4.01 eV/ns
with equal work sharing. Weighting by parallel thermal energy reduces
the wall-side share from 50% to **1.74%**, hence the debit to 0.14 eV/ns.
Other terms almost cancel part of the debit. The **net** rate changes
from −1.15 to +2.73 eV/ns. The direct sheath term is +0.19 eV/ns in
both. [Full budget](thermal.csv) · [debit](debit.csv).

How much could the [geometry error](VOLTAGE.md) matter? A post hoc
one-term calculation changes **only** the zonal drop in the electric
work of this one z penalty, holding every other rate and numerical
wave speed fixed. It uses no measured potential as an input.

| PT start | Old → reconstructed drop (V) | Net before (eV/ns) | Changing only this term |
|---|---:|---:|---:|
| Ny24 frame 6 | −134.23 → −96.40 | −1.148 | −0.018 |
| Ny48 frame 5 | −130.46 → −94.05 | −1.079 | −0.001 |
| Ny48 frame 6 | −134.38 → −96.56 | −1.156 | −0.026 |

The discrepancy in one term is comparable to the entire local
cooling rate. **This is not a prediction of the corrected solver.**
Other work terms, momentum forces, wall thresholds and later fields
must change with potential. Nor does an arbitrary redistribution
establish the right physical heat flux. It can move the failure.

## Does the two-cell density rule transfer?

**No primary endpoint result.** Every slope contrast stopped. As a
post hoc diagnostic only, compare the fine-step runs after 50 steps
(≈50 ns, 1/40 of the interval). At that clock none of the compared
flat, radial or rule trajectories had a recorded screen failure.
At ≈100 ns all matched triples already contain a flagged state.
We do not extrapolate or rank these prefixes as 2 µs successes.

![Measured and reconstructed slopes at a common early clock](slopes.png)

| Shape | Ny | k | Flat | Measured slope | Two-cell rule |
|---|---:|---:|---:|---:|---:|
| NT | 24 | 11 | .885 | .995 | .979 |
| NT | 48 | 11 | .966 | 1.050 | 1.036 |
| NT | 48 | 22 | .811 | 1.002 | .970 |
| PT | 24 | 7 | .963 | 1.013 | 1.009 |
| PT | 48 | 7 | .967 | 1.015 | 1.014 |
| PT | 48 | 22 | .699 | .877 | .869 |

Cell-mean density mode RMS relative to its own initial value. The
[two-cell rule](../spatial/EDGE.md) uses three common background
density averages only once at initialization. In **6/6** comparisons
it is closer to measured-slope **fluid** evolution than the flat
control is. The [mean absolute log distance](prefix_summary.csv)
drops from 0.123 to 0.0128. The rule still understates the
amplitude in all six. This extends an instantaneous observation to
a short fluid prefix; it is not evidence of recovered kinetic growth.

## Conservation and scope

Across 616 saved states, including origins and stopped prefixes:

| Diagnostic | Maximum absolute value |
|---|---:|
| Species number residual / initial number | 6.81 × 10⁻¹³ |
| Full energy residual / initial total | 7.14 × 10⁻⁵ |
| Integrated nonreciprocal field work / initial total | 7.17 × 10⁻⁵ |
| Energy residual after accounting for nonreciprocity | 2.11 × 10⁻⁶ |
| Absolute energy reallocated by the pressure split / initial total | 2.84 × 10⁻⁵ |

Realized net fluid core heating was 1 MW per species within
1.4 × 10⁻¹³ MW over 504 recorded intervals; not a native deposition
measurement. The field operator is not reciprocal. Do not equate
a small global energy error with correct pressure dynamics.

**Next test:** put the reconstructed geometry into a work-compatible
field and transport discretization, check both limiter ends with
the same initial states, then test growth. Do not add more velocity
moments first. No minimum order, turbulent transport, spatial
convergence or speedup follows from this panel.

Credit: Antoine C. D. Hoffmann and the Gkeyll TCV dataset team.
[Dataset](https://doi.org/10.5281/zenodo.20146930) ·
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
