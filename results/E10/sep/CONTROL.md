# E10-SEP · A discriminating boundary control

**Original proposal.** [E10-SEP-B](phase/README.md) tested A versus B in one matched pair, reusing two verified NT controls. [E10-SEP-C](turn/PLAN.md) compares twice the displacement with A; its [operator gate](turn/OPERATOR.md) passed. A wider sector and long equilibrated runs remain proposals. The [face reconstruction](TRACE.md) establishes the applied translation. The [even–odd result](README.md#a-prediction-from-that-shift) suggests a way to distinguish a boundary response from a radial pattern that merely coincides with it.

## Ask first

In the published scan the lower callback appears to use the displacement from the midplane to one end (about 1.5q periods). Matching coordinates from one end to the other gives twice that (3q). An independent projection of archived potential traces agrees with the former. **Is that half-turn identification intentional?** Is there a convention or symmetry that accounts for the difference? Confirm the exact production deck and the intended identification with the authors before calling either choice a correction. No correspondence sent to the authors.

## A phase control that does not change the shear

A direct comparison of 1.5q with 3q changes both phase and its radial derivative. A simpler diagnostic perturbation is to translate by **another half sector period**, constant in radius. This is an artificial numerical control, not a proposed physical boundary for TCV.

For a mode with k cycles in y, the extra translation multiplies the boundary factor by $e^{i\pi k}=(-1)^k$. It reverses the imposed phase for **k=3 and 5** while leaving **k=4 unchanged**. This changes neither radial shear nor grid spacing. On the existing 24-cell grid the extra displacement is exactly 12 cells.

| Test | Lower donor in periods | Direct boundary prediction at integer m=3kq |
|---|---|---|
| A · published | s ≈ 1.5q | Same phase at even m; opposite at odd m |
| B · phase control | s + ½ | Opposite preference for k=3,5; unchanged factor for k=4 |
| C · geometric comparison | 2s ≈ 3q | Same phase at both parities; doubled shift gradient |

**First verify the operator without evolving the plasma.** Use the actual revision's DG translation on single synthetic harmonics and known potential traces. Confirm inverse upper and lower conventions, identical shift for both species and potential, 12-cell permutation for B, and round-trip projection error. Translation followed by its inverse need not be exact on a truncated DG basis. Audit the LCFS corner constraint and distinguish radial interpolation from the change in shear. Do not initialize a kinetic solve with the reduced moments.

**Then test the dynamics.** Use a fixed pair with both signs at the same age, power and final revision. Fork the same verified native kinetic state within each sign into unchanged, independently repeated unchanged, and changed branches. Match solver build, hardware, grid, timestep policy, limiter, sources and output times. Check recomputed initial fields, parallel discontinuities, adaptive step history, particle and energy balance, limiter losses and invalid states. Switching a boundary mid-run can itself generate a pulse. A short restart can test prompt sensitivity, not equilibrated transport. Do not subtract nonlinear restart errors from the response.

- For B, predict a decline of the original parity score for k=3 and 5 relative to k=4 in the interior. An actual reversal of the preference would be stronger evidence. Nonlinear coupling can also change k=4; the exact prediction concerns the boundary **factor**, not unchanged plasma dynamics.
- For C, test whether the interior preference for even m weakens. Compare the NT − PT crossover separately using the original bands, two-point statistic and smooth split. If parity changes but the crossover persists, one is not sufficient to explain the other.
- Compare branch differences with the identical-restart spread on the same support. Freeze tolerances, duration and analysis windows before execution. If still evolving at the end, report an unresolved transient. Require independent states and long runs from consistent initial conditions for a stationary claim.
- Subsequent checks: vary sector width at fixed cell spacing, then resolution, then timestep. Compare matched projected distances and physical toroidal harmonics, not identical sector indices. A 360° domain at the same y spacing has 72 cells; allow symmetry-breaking perturbations with matched controls. Tiling the same 120° solution three times cannot by itself test the missing harmonics.

## Scale of work

The [historical L40S restarts](../../E3/restart-errors.md) took **4.63–8.10 GPU-hours per 32 µs branch** in two NT states. At the [historical rate](../../E3/paired-restarts.md) of €1.46988/h:

| Illustrative scope · one pair, 32 µs | GPU-hours | Compute only |
|---|---:|---:|
| A, repeat A, and one alternative per sign | 28–49 | €41–71 |
| A, repeat A, B and C per sign | 37–65 | €54–95 |

These extrapolations are **not caps, quotes or evidence of affordability**. PT and modified branches are unbenchmarked. Thirty-two microseconds is far shorter than the 400 µs analysis windows. A 400 µs observation alone at unchanged throughput would multiply these figures by 12.5, before equilibration. Require a fresh cumulative budget, separate authorization and provision for staging, guard machines, tax, idle time, storage and transfer before any remote work.
