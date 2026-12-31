# E10 · Conservative pressure limiting in the evolving gyrofluid model

[Baseline](../geometric/README.md) · [equations](../geometric/METHOD.md)
· [failed stages](../geometric/PRESSURE.md) · [original growth tests](../limiter/PLAN.md)

The previous geometric solver stopped in 104/104 admitted seeded
integrations. Although the first bad ring was nonphysical at every
binormal phase, every local x,z plane had enough parallel thermal
energy at that stage to permit positive temperatures without changing
the energy marginals. With the two additional raw third moments held
fixed, the closure's necessary implied-fourth test made this impossible
in 48/72 six-moment runs. No such test guarantees a stable trajectory.

## Intervention

Test a stage limiter on the same nonlinear autonomous equations.
Do not repair a saved failure and continue. Start from exactly the
previous inputs once. No reference potential, subsequent measurements,
new velocity orders, artificial perturbation, step change, or retries.

* After each of the three SSPRK3 stage proposals and **before** its
  use, enforce positive pressure in the x≥11 limiter strip. Never
  change either species' nodal density. No intervention on lower
  moments inside x0–10, including the x0–1 growth layer. Do not edit
  the initial packets or the initial screen.
* If possible, change only the mixed x,z coefficient of J times
  total kinetic energy per y branch. Require full P1 vertex
  positivity when the density allows it; otherwise count the
  uncorrectable density trace and still guard Gauss states. Do not
  conflate an admissible Gauss state with an admissible polynomial.
* If the energy-only interval is empty, relax within-cell variation
  toward a common velocity and temperatures at fixed nodal density.
  Preserve species cell integrals of J-weighted momentum and total
  kinetic energy, and perpendicular pressure if feasible. Count and
  measure any required parallel/perpendicular energy exchange
  separately. A need for relaxation beyond the mixed correction is
  **failure of the stronger marginal-preservation hypothesis**, not
  a pure mixed-mode success.
* Four moments: algebraic zero central heat flux, same as before.
  Six: evolve the same two raw third moments; when their normalized
  central values violate the elliptical Gram condition, contract
  them together toward zero central heat flux at the local lower
  moments. Apply this compatibility check everywhere. Keep the
  implied fourth-order corrections zero. This explicit numerical
  relaxation can change heat transport; it is not exact dynamics.
* Reject a nonfinite proposal, nonpositive Gauss density, or an
  irrecoverable mean. No density or temperature floors, replacement
  trajectories or hidden energy injections. Report the first
  intervention, incidence, costs in energy redistribution and
  third-moment changes, and post-limiter failures. Record distinctions
  between raw proposals and states used by the solver. Freeze the
  implementation and detailed rules before any integrations.

## Identical comparison

Two already-inspected training pilots: 00194 (NT), 00222 (PT), κ=1.7,
|δ|=.60, 1 MW **per species**. Check the entire supplied manifest,
including native interval times and static geometry, against the
previous release. Same 120 dispositions: 8 unchanged NT pre-rejections,
36 admitted four-moment jobs first, then 76 six-moment jobs. Initial
trace failures in native PT and end projections remain disqualifying.
Keep the previous equal and pressure-weighted electric work arms
distinct. Run both Ny=24 and 48; 1,000 or 2,000 fixed steps per seeded
interval (≈2 or 1 ns), 1,000 for the cold 0→1 controls. No trajectory
used to choose the next one's parameters.

1. **Survival**: primary numerical prediction is all 20 equal-share
   measured-slope runs (ten per order) reach their actual ≈2 µs
   endpoint with eight cold controls remaining physically admissible.
   Report every other arm, including unchanged native PT, rejected
   NT and all regressions. Report full polynomial and active trace
   flags, mean/Gauss positivity and the implied Gram check separately.
   Preserve the baseline physical screen. A solver completion is not
   an instability hit.
2. **Growth**: electron density cell-mean binormal RMS, at the same
   target k, not whichever grows fastest. Both steps must be physical
   and hit the band; gains must agree within 10% relative to the finer
   step. Ny=24: NT k11 gain 74–295; PT k7 16.6–66. Ny=48:
   within a factor two of each original kinetic gain (NT k11,22
   from frame 4; PT k7 from frame 6, k22 from frame 5). Preserve
   vector phase and y-odd density/field comparisons. No endpoint gain
   for a stopped trajectory. No substitutions from a different start.
3. **Costs of limiting**: compare first contact with the unmodified
   trajectory, measure how often the mixed-mode constraint suffices,
   where and when the other interventions occur, total energy moved,
   compatibility corrections and all balance residuals. Report any
   terminal passes requiring a change of perpendicular energy integral
   separately. Report core heating and nonreciprocal field work.
4. **Slope control**: flat, measured and three-average rule. Repeat
   the 50 and 100 ns shared-step comparisons, then compare actual
   endpoints if available. No ranking by elapsed prefixes of
   different lengths. Compare to the [previous solver](../geometric/README.md)
   and the same kinetic references, never a new holdout.

This short panel tests whether the autonomous model can amplify
existing perturbations. Not a transport, 2 ms, speedup or minimum
moment demonstration.

Credit: Antoine C. D. Hoffmann and the Gkeyll TCV team.
[Dataset](https://doi.org/10.5281/zenodo.20146930) ·
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
