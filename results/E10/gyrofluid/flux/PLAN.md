# E10 · Which flux puts k11 in the second cell?

Freeze before any new evolution or measurement. One already inspected training
case: NT `00194`, 24 binormal cells, κ = 1.7, δ = −0.6, 1 MW per species.
Use only the first interval of the [measured-slope N run](../node/README.md).
At the end of that interval x0 had 23% of k11 power vs 54% in Gkeyll. The
first x0 pressure repair came later. The previous terminal state, cold
starts, PT, held-out shapes and longer clocks are not part of this test.

## Why test the face product?

The fluid central electric flux extrapolates the **product** of the
Jacobian-weighted drift A and conserved quantity U from two Gauss sites
to the face. The product of two linear polynomials can be quadratic.
Taking their traces first gives a different answer even for a continuous
potential. With near and far weights (1 ± √3)/2 the exact difference is

$$T(A)T(U)-T(AU)=\tfrac12(A_+-A_-)(U_+-U_-).$$

The radial density slope is unusually large at x0. A small change on its
outer face may matter because the radial and binormal electric terms can
cancel. Native Gkeyll evaluates phase-space transport at face quadrature
points. The test is **not** a reconstruction of its velocity-resolved
upwind flux. A competing explanation is the fluid jump penalty, which
uses a common speed for all four moments of a species.

## Fixed panel

Use the exact original N input, geometry and replay clocks, frame 4→5
(about 8→10 µs). Evolve both species and the potential at every stage.
No future measurements, altered seed, teacher forcing or neural inputs.
Keep the N field, plasma connection, pressure rule, source, loss and work
prescription. Modify only the specified fully DG internal faces, across
all y,z; no inner-wall change. Apply each change to both species and all
conserved components, with one common face transfer, opposite lifts and
the actual new number flux in the work term. Do not change the volume
terms or explicitly rescale the characteristic speed in product tests.

| Arm | Central electric product evaluated after tracing | Rusanov penalty |
|---|---|---|
| N | None, original reference | Original |
| I | x0/x1 interface only | Original |
| O | x1/x2 interface only | Original |
| X | Both radial interfaces | Original |
| Y | Binormal faces at x0 and x1 | Original |
| M | X and Y | Original |
| D | None | Half on both radial interfaces |
| B | None | Half on binormal faces at x0 and x1 |

Run all eight at 1,000 and 2,000 SSPRK3 steps, 16 attempts and at most
24,000 accepted updates. No retries or adaptive arms. Count all stops,
time caps, corrections and full vs active failures. No failed prefix can
stand in for a missing endpoint. Compare N to the archived N at each
step size: require gain within 1% and unshifted global k11 cosine ≥0.999,
full physical eligibility and no x0 repair through this interval.

## Accounting and decisions

Use the [previous sign, normalization and physical screens](../node/SCORING.md).
For the electron density means in x0 and x1, accumulate all three RHS
evaluations with weights 1/6, 1/6, 2/3. Keep the two radial faces apart.
Separate electric, streaming/magnetic and jump terms by direction, plus
inner loss, sources and volume contributions. Split the electric drive
from the variation of the field acting on the y-mean density from the
rest. Compare integrated complex k11 changes to observed endpoint changes.
Keep any direct pressure projection outside the RHS sum. Require relative
closure error ≤10⁻⁶ in each cell for attribution on untouched x0 runs.
Project onto each cell's actual final fluid wave and independently onto
the measured kinetic change, summing over all 16 z cells. These are
signed budgets, not independent causal responses. Only kinetic endpoints,
not integrated kinetic face fluxes, are available.

Primary hypothesis: **I** recovers the inner fraction. Use x0 power as a
fraction of k11 power over the whole grid. Count recovery only if absolute
x0 share error vs Gkeyll falls by at least half compared with N, and the
unshifted complex relative L2 error over x0 and x1 also falls. Require
both timesteps, clean full screens, no x0 repair and replicated controls.
Apply the same criterion to every other arm. Compare I vs O, X vs Y,
M vs X and Y, D vs B. Report interactions on share (X−I−O+N and M−X−Y+N).
No effect from a single perturbation proves a unique cause. Flag a share
movement of at least five percentage points in the same direction at both
steps as material even if it worsens the answer. Missing controls or an
ineligible comparison leave the corresponding physical decision unresolved.

Report k11 gain, amplitude by cell, location, signed phase, coherence,
whole-mode cosine and persistence independently. Retain the prior one-clock
wave test: gain within a factor two of Gkeyll, coarse/fine discrepancy at
most 10% of fine, cosine ≥0.70 and strictly better than persistence at
both steps. This does not test the subsequent clocks, transport, turbulence
or generalization. Check all balances, independent potential solutions and
field work. Publish only aggregate results and code.
