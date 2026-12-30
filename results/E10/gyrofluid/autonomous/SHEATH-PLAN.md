# Sheath-path test · post hoc numerical variant

The [shared-work variant](PRIMARY.md) got past the primary ion failures.
As of this choice, four of its six main trajectories have since stopped
at the upper open end, z = 15, with negative electron T∥. The other
trajectories and refinement checks were still running. All stay in the
record. The four failures show a second inconsistency, not evidence that
the new variant can run for 2 ms.

The old loss integrated a **cell-centred** Maxwellian above a threshold
based only on the **face** potential relative to the grounded wall. It then
charged the exiting particle flux for the cell-to-face drop. A cold electron
could be selected even when it did not have enough parallel energy to
reach the face. The gradient here is extreme. Replay each saved first stage:

| Run | Centre / face (V) | T∥ before (eV) | Old trial (eV) | Path trial (eV) | Δt × (νee+νei) |
|---|---:|---:|---:|---:|---:|
| 00222 | +113.3 / −2.52 | .1843 | −.000241 | .0864 | .98 |
| 00254 | +102.7 / −4.25 | .1758 | −.000036 | .0763 | 1.00 |
| 00050 | +53.8 / −2.41 | .1260 | −.010754 | .0287 | 1.12 |
| 00046 | +38.5 / −3.70 | .1084 | −.001349 | .0239 | 1.15 |

Recomputed the original trial in double precision before comparing the
change, using only the preceding accepted state. The collisional relaxation
is also stiff. This check isolates a difference at one step, not the
cause of the preceding collapse. [Probe](../../../../e1/gyrofluid/sheath_check.cpp).

**One change.** Keep the shared-work split. For species charge sign σ,
require parallel energy at the cell centre above both electrostatic barriers:

$$K_{min}=\max(0,\ \sigma(\phi_{face}-\phi_{cell}),\ -\sigma\phi_{cell}).$$

Use the truncated outgoing Maxwellian and reflected momentum evaluated at
that origin. The wall receives kinetic flux plus σφ_cell times number flux.
No extra cell-to-face debit. For a stationary Maxwellian the escaping
particle fraction relative to zero cutoff is exp(−K_min/T∥). The wall energy
flux is nonnegative. Check both signs and both ends. This is a reduced
electrostatic characteristic over the unresolved last half cell, not a
kinetic sheath trace; no magnetic variation over this half-cell path.

Same six initial states, same 1 MW input and 2 ms target, 8 ns step, plus
4 ns pilot checks through 250 µs. No previous trial state, time-dependent
reference, random perturbation or clipping in the integration. Preserve all
attempts separately. No fresh holdout claim.
