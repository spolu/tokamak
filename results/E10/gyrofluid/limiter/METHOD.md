# E10 · Limiter transport and discrete work

[Design](PLAN.md) · [work intervention](WORK-PLAN.md) ·
[continuum model](../spatial/METHOD.md) ·
[implementation](../../../../e1/gyrofluid/spatial/dg.hpp).

## Same evolution equations, different numerical fluxes

Four per species: density, parallel momentum, total kinetic energy
and perpendicular pressure. Six adds raw third moments R₃₀,R₁₁.
As before, initialize their central parts to zero and reconstruct
higher fluxes by truncating the shifted Hermite–Laguerre expansion.
No imposed heat diffusivity, kinetic distribution or neural inputs.
Keep the same Poisson operator and measure its lack of reciprocity.
The [input contrasts](PLAN.md) do not change the supplied charge
coefficients. In particular, changing a *common* density slope can
change transport without changing the initial field.

The full-DG operator remains the default. The new scheme switches at a
**fixed geometric interface**, not when a state looks difficult. Use
full tensor P1 discontinuous Galerkin (DG) transport on x0–10. On x11–35
use two equal control volumes on each x and z line through the original
two Gauss points. Use DG along y everywhere. The Gauss values are still
independent evolved states. They are **not** exact half-cell averages.
There is no smoothing after a step. The limiter is the material end of
an open field line, not a numerical slope limiter. Only x12 and above
use a sheath. The last closed cell x11 retains both fractional twist
connections with the new transport operator.

For a DG side, extrapolate the state and flux polynomials with weights
(1±√3)/2. A volume side uses weights (1,0) on its nearest and other
node. Let L,R be these row vectors. Between two states separated by an
interface normal to axis k, the common oriented transfer is

$$Q=\frac{f}{\Delta_k}\left[L F_a + R F_b-\lambda(R U_b-L U_a)\right].$$

Here f is the connected area fraction and λ the maximum local penalty
speed among the contributing nodes. The factor 2/Δ from the dual volume
cancels the half in the Rusanov flux. Lift −LᵀQ and RᵀQ, dividing by the
cell Jacobian in the final assembly. Each pair of weights sums to one.
The same rule applies between the two nodes within a volume line.
Remove the DG volume derivative along replaced axes. This is a more
diffusive treatment; it is not a positivity or convergence theorem.

## Electric work

The paired charge transfer does work σ Qₙ (Rφ_b−Lφ_a) against potential.
Add the opposite amount W to kinetic energy. Retain the old DG
volume work only in DG directions, using the same volume fluxes as
the number equation. Momentum, mirror forces and higher-moment local
forces still use the Gauss gradients. There is no assumption that this
preserves the pressure partition.

* **Mixed x10/x11:** the DG volume already covers the path to its trace.
  Assign the entire remaining work to the volume side. Equal shares
  here would heat the DG side spuriously even for uniform density in
  an affine potential, despite exact global balance. Check local
  cancellation using a constant flux perpendicular to the potential
  gradient on both sides.
* **Two volume nodes:** split W equally in the primary panel. In the
  supplementary panel give each node half of the central work and a
  fraction pᵢ/(pₐ+p_b) of the penalty work, p = n T∥. This gives
  both parallel thermal energies the same fractional change from
  penalty work alone **when J is the same**, including the featured
  within-cell pair. Across cells the two local rates are divided by
  different Jacobians. The [work plan](WORK-PLAN.md) omitted this
  qualification. The total work and the particle and momentum fluxes
  stay unchanged at fixed state. Log the integrated absolute energy
  moved from one node to the other, counted once.
* **Wall:** use the original escape threshold along the path from the
  departure point to the potential trace and grounded wall. Debit
  all outgoing moments at the same departure point. The wall
  potential affects the barrier; the charge debit uses the departure
  potential. Do not mix the kinetic and electrostatic references.
  Keep the original inner radial treatment and source normalization.

[Checks](../../../../e1/gyrofluid/limiter/check.cpp) cover individual
transfers, the two work splits, a uniform state, the affine seam test,
full-grid budgets, the derivative of diagnostic field energy without
assuming self-adjointness, and unchanged nonzonal density RHS at x0–9
when starting from identical states. The latter is not a promise that
the inner region will evolve identically after the first stage.

## Before the first step

At x12 y0 z15, Gauss node 4, compute dT∥e/dt by the
[same chain rule](../spatial/README.md) at the same native states.
At fixed state both velocity orders agree. Units eV/ns:

| PT origin | Earlier DG | Equal shares | Pressure shares |
|---|---:|---:|---:|
| 24, frame 6 | −0.737 | −1.148 | +2.732 |
| 48, frame 5 | −0.699 | −1.079 | +2.654 |
| 48, frame 6 | −0.738 | −1.156 | +2.733 |

The [supplementary intervention](WORK-PLAN.md) reversed the **initial**
rate in all three cases. On the original grid the z penalty contribution
alone changed from −1.001 to +2.868 eV/ns. This is a large numerical
effect, not evidence that the warmer rate is physically correct. Inspect
both ends and subsequent time integration before interpreting it.
[Component rates](thermal.csv), in units of 100 eV/µs; multiply by 0.1
for eV/ns. Weighted = 1 denotes the supplementary variant.

Use the same strict full-polynomial screen as the previous panel.
Also report the active hybrid trace counts: in the dual region x,z
expose positive evolved nodes, leaving only y extrapolations at the
four transverse points per face. Count those y traces as effective
corner checks there. The second count cannot waive a strict failure.
