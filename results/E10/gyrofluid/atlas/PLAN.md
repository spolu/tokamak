# E10 · Can the four-moment solver produce a shaping atlas?

**Matched pilot only.** Two previously inspected training cases at κ=1.7,
δ=−.60 (00194, NT) and +.60 (00222, PT), 1 MW input per species.
No new Gkeyll run, tuning, neural data, validation or sealed outcome.
The [2 µs results](../positive/README.md) cannot stand in for transport.

## One continuation from each frozen endpoint

Use the positive-stage, equal-work four-moment model unchanged at Ny24.
These are **four** independent continuations (two per shape), not a
grid scan. Load just the prior final conserved state and static geometry.
Recompute potential each stage. No kinetic forcing or resetting.

1. **Measured slopes**: the exact endpoints of the previous NT 4→5
   and PT 6→7 radial-background contrasts. These test whether the
   observed growth from real perturbations develops into transport.
   PT already has a trace failure: keep it diagnostic regardless of
   survival. NT is not the rejected unmodified trajectory.
2. **Cold control**: previous native frame 0→1 controls. Only this
   arm could support a prediction from shape, power and deck initial
   conditions alone. No artificial noise.

Use the 1,000-substep (~2 ns) endpoints, not a choice between results
at two steps. The first state is at the corresponding **replay** time;
subsequent saves are at the actual archived clocks, using exactly 1,000
SSPRK3 steps between saves. Send only timings, geometry and the four
fluid states to the worker. Use no archived outcome in the solver.
Keep the distinction between the diagnostic replay and archived run,
including archive revision changes. Retain all physical stops and
elapsed prefixes. No restarts, density fixes or extension on failure.
A flagged extrapolated trace invalidates a run physically, even when
numerical evolution remains possible. Enforce unchanged Gauss/mean
and limiter rules. Record cumulative stage and saved trace flags, source,
particle and energy balances, and limiter activity. A time cap is not
a solver failure.

## Matched profiles

| Training case | Archive frames | Final 100 frames | Time (µs) |
|---|---:|---:|---:|
| NT | 0–659 | 560–659 | 1120.03–1318.03 |
| PT | 0–534 | 435–534 | 870.02–1068.03 |

Use the same 34 interior radial cells at the outboard midplane, z8.
Average conserved moments before extracting temperature. Apply the E0
spatial drift stencil to each model's own potential, the original
Jacobian/trapezoidal weights and shaping definitions of nₑ, Tₑ, Tᵢ,
turbulent electron particle flux Γ, and conductive Qₑ, Qᵢ. Positive
flux points outward. Show signed results, never clip. Nonpositive
density of either species removes the **whole** radius-window, not
selected cells; retain counts. The preceding 100-frame window is a
sensitivity check. Match frame IDs and clocks within each pair; do not
interpret different final ages across NT/PT as a pure shaping effect.

Also expose synchronized single-frame profiles wherever possible,
including the original independent replay endpoint, and earlier
complete 100-frame blocks when available. Label single-frame
covariances over y as diagnostic, not time-averaged transport. Never
plot a stopped prefix against a later kinetic window. Display the frozen
220-case **training** archive as Gkeyll-only context. No interpolation
to absent coordinates, no proxy model values.

## Decision and cost

Report coverage before errors, each lane's first violation, and
per-profile relative L1 (sum of absolute discrepancies divided by
sum of absolute reference values) over all 34 radii only when fully
supported with nonzero denominator. Report signed values and ratios
at x12, not normalized point errors near zero. Require both cold
controls to finish with no physical flags and complete final profiles,
positive turbulent Γ within a factor two of Gkeyll at x12 and correct
heat-flux signs at x12 before even considering expansion. The
perturbed arm cannot rescue the cold test. This is a feasibility
gate, not validation of the atlas or a convergence test.

One guarded CPU pilot with a $25 additional ceiling within the
$1,000 cumulative budget. No sweep authorized. Estimate sweep cost
from timed steps with explicit extrapolation limits. Preserve private
raw outputs; publish methods, aggregate results and viewer code only.

Credit: Antoine C. D. Hoffmann and the Gkeyll TCV team.
[Dataset](https://doi.org/10.5281/zenodo.20146930) ·
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
