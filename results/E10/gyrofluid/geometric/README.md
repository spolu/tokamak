# E10 · Better geometry does not restore autonomous growth

**Geometry reduced the initial electron cooling rate by 79–81%.
All 104 seeded runs still stopped.** The new evidence points to
the spatial distribution of parallel energy and its compatibility
with the assumed higher moments, not a shortage of energy in the
average cell.

[Pressure constraints](PRESSURE.md) · [equations and preflight](METHOD.md)
· [frozen tests](PLAN.md) · [reproduce](REPRODUCE.md)
· [previous benchmark](../limiter/README.md)

![Temperature by spatial average and higher-moment constraints](pressure.png)

## What failed

At the first bad point the electron parallel temperature was nonpositive
**all the way around the binormal ring** in every seeded integration.
Yet the same cells had positive average densities and temperatures.
At the failing x,z position the median ring temperature was −0.20 eV.
Averaging conserved moments over the whole cell gave **21.74 eV**
at the same stage, with a minimum of 7.84 eV across runs.

We [tested a local conservation constraint](PRESSURE.md) on the
recorded states, without integrating them again:

* **All 8,064 local x,z planes** at the first failing rings admit
  positive parallel temperature at fixed nodal density, momentum,
  perpendicular pressure and both sets of energy marginals. A change
  in one mixed spatial coefficient suffices mathematically. The
  infimum of displaced energy is at most 2.42% of local parallel
  thermal energy. Simply zeroing that coefficient fails in 2,064 planes.
* **48 of 72 six-moment runs** cannot also satisfy the necessary
  implied-fourth-moment test at fixed raw third moments there.
  These are the same 48 with the previous and new geometry, each
  examined at its own stop. In the other 24 runs a local solution
  exists, but an earlier violation already disqualifies the trajectory.

This is a failed-stage diagnostic. It does not repair the simulation,
establish that a single term caused the failures, or show that six
moments are insufficient in general. It identifies exactly what a
conservative numerical correction could and could not do under
these constraints.

## Matched autonomous experiment

Two already-inspected Gkeyll training pilots: 00194 (NT) and 00222
(PT), κ=1.7, δ=−0.60 and +0.60, 1 MW per species. Same 27 moment
packets, five native seeded origins, four cold origins, Ny=24 and
48, and actual elapsed times from the same kinetic replays as
[before](../limiter/PLAN.md). The fluid model evolves four or six
velocity moments per species with eight dynamic spatial coefficients
each. At every Runge–Kutta stage it solves for the electric field
from its own charge. No target potential, future fields, measured
heat flux, neural output or positivity floors.

Change the static geometry in the charge projection, polarization
tensor, moment fluxes, drift and force coefficients, time derivative
and energy accounting. Keep the limiter discretization, work
variants and velocity closure. The initial density contrasts still
preserve charge; changing the J weights need not preserve absolute
particle inventories. See [inventory.csv](inventory.csv).

| Initialization | Four moments | Six moments |
|---|---:|---:|
| Unchanged NT | rejected | rejected |
| Unchanged PT | 4–5 | 4–6 |
| Unchanged PT, weighted | 106–108 | 118–122 |
| End projection | 48–59 | 54–75 |
| End projection, weighted | — | 118–128 |
| Flat background | — | 108–143 |
| Measured density slopes | 124–150 | 108–144 |
| Three-average rule | — | 108–144 |
| Measured slopes, weighted | — | 156–199 |
| Cold | 4/4 pass | 4/4 pass |

Time ranges: last accepted ns, rounded; target ≈2,000 ns. Weighted
means sharing only the numerical penalty electric work according to
parallel pressure. A dash means not run. End projection removes
z-odd second moments at the two open ends. Flat removes the
binormally uniform part of nonconstant spatial coefficients with a
common adjustment to both densities. The two slope contrasts restore
only the common radial density term at x0–1, once at initialization.
[Initial screens](admission.csv) · [every attempt](runs.csv)
· [matched pairs](matched.csv) · [ranges](survival.csv)

![Survival by moment order and initialization](survival.png)

* **120 dispositions**: 8 unchanged NT starts rejected at Gauss
  positivity, 8 cold completions passing all recorded screens,
  104 seeded integrations stopped. The preregistered primary test
  failed: none of the six equal-work six-moment PT starts or the
  ten equal-work six-moment measured-slope starts reached the end.
  No endpoint gain for any of the [132 planned mode rows](gains.csv);
  no hits in [66 coarse/fine comparisons](refine.csv). No prefix
  substitutes for a missing endpoint.
* On **36/104** seeded integrations geometry postponed the stop.
  It brought it forward in **51** and left it unchanged in **17**.
  Unmodified PT, equal work: 2–3 ns before, 4–6 ns now.
  Pressure sharing delayed the stop in all [32 work pairs](work.csv)
  but did not eliminate it. The longest survival fell from 228 to
  199 ns. Halving the time step shifted matched last accepted times
  by at most 1.01 ns; this does not establish spatial convergence.
* [All 104 stops](stops.csv) were at the limiter, far from the
  x0–1 onset layer: x12 upper end 51, x12 lower end 49, x13 lower
  end 4. Native PT and end projections have invalid initial traces
  and are diagnostic only. The other 50 seeded runs have **no**
  recorded bad active trace but still fail inside the cell. All
  72 six-moment seeded runs flag the necessary Gram condition before
  the temperature stop. Traces are sampled, not checked at every
  substage; Gauss and mean positivity are mandatory at every stage.
* Cold final cell-mean electron density fluctuations stayed below
  2.70 × 10⁻¹³ n₀, against 2.97 × 10⁻⁹ to 1.83 × 10⁻⁸ n₀ in
  Gkeyll. A cold pass is not a reproduction of kinetic seeding.

## A corrected term, not a corrected trajectory

![Initial thermal and nonzonal field comparisons](initial.png)

The [initial thermal decomposition](initial.csv) explains why the
field is worth keeping even though it does not solve the benchmark.
At the upper wall-side node x12 y0 z15 b4 on the original PT grid,
the total T∥ rate moved from −1.148 to −0.232 eV/ns. Replacing just
the potential operator gives −0.234. Replacing only the transport
geometry gives −1.134. The other two PT starts show the same sign
and similar effect.

The full z numerical penalty contribution went from **−1.001 to
+0.127 eV/ns**. That is not the sign of its electric debit alone.
The centered z flux still contributed −1.162, the local forces
+0.507 and the direct wall term +0.186 eV/ns. Even with the net
penalty term now heating, the total still cools. This is a fixed-state
budget, not an attribution of every later stop. The independent
nonzonal [gradient check](gradient.csv) improved at five of six
target modes and worsened slightly at PT Ny=48 k22.

## Inner gradients still matter

Before any recorded trace or Gram violation in the matched triples,
at the fine step's 50th iteration (49.97–50.05 ns), the following
are **electron-density amplitude divided by initial amplitude**.

| Shape | Ny | k | Flat | Measured slope | Three-average rule |
|---|---:|---:|---:|---:|---:|
| NT | 24 | 11 | 0.879 | 1.001 | 0.983 |
| NT | 48 | 11 | 0.964 | 1.057 | 1.042 |
| NT | 48 | 22 | 0.803 | 1.007 | 0.972 |
| PT | 24 | 7 | 0.962 | 1.014 | 1.011 |
| PT | 48 | 7 | 0.964 | 1.020 | 1.019 |
| PT | 48 | 22 | 0.691 | 0.870 | 0.863 |

The [three-average rule](../spatial/EDGE.md) tracked measured-slope
**fluid** evolution more closely than the flat control in all six.
Mean absolute log distance fell from 0.131 to 0.0134. The rule still
understates amplitude in all six. At ≈100 ns the direction persists
for both step sizes but all six triples contain a flagged state.
[Matched clocks](early.csv) · [all shared samples](prefix_scores.csv).
The two refined NT modes share a trajectory. No independent case
count, kinetic gain or recovered instability follows from this result.

## Budget and limits

Across 611 recorded states, maximum absolute relative particle
residual was 9.70 × 10⁻¹³. Maximum raw energy discrepancy was
4.59 × 10⁻⁵ of initial total energy; integrated nonreciprocity
reached 4.74 × 10⁻⁵. Maximum residual after subtracting the signed
nonreciprocal term was 3.05 × 10⁻⁶. Absolute integrated dual work
reached 3.13 × 10⁻⁴; reallocated penalty work reached 2.78 × 10⁻⁵.
Net core heat was 1 MW per species within 1.4 × 10⁻¹³ MW across
499 recorded intervals. These maxima need not coincide. The budget
excludes failed substages and unsaved tails. Global balance does
not enforce positive local pressure.

Two receipt-bound reductions matched byte-for-byte. Independent
checks reproduced all 104 failures, 120 origin or completed-state
screens, 936 direct trigonometric amplitudes, 611 balance rows
and four completed six-moment Gram screens. Independent pressure
and cubic checks reproduced both panels. [Reproduction and data
dictionary](REPRODUCE.md).

**Next test:** enforce positive internal energy before an invalid stage
is accepted, conserving the radial and parallel marginals where
feasible. Test four moments first. For six, require a compatible
treatment of the third moments or their assumed fourths. Do not
silently replace an infeasible state or claim a corrected trajectory
from this diagnostic.

Credit: Antoine C. D. Hoffmann and the Gkeyll TCV team.
[Dataset](https://doi.org/10.5281/zenodo.20146930) ·
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
