# What changes immediately, before the state responds?

Supplementary static analysis. Written after launch and after seeing
frame-1 progress for some C controls, before seeing outcomes of any
new contrast. Only the [prior panel's](../buffer/README.md) archived
signed full states at frame 1 enter this calculation. No time steps.

- Evaluate the same fluid RHS on those exact states using each of the
  seven planned maps. At fixed state, project the signed electron-density
  derivative onto the signed electron-density mode. Positive values
  increase its amplitude at that instant. Use unweighted cell means,
  all x,z, no shifts. Report per µs, with both resolution and amplitude
  checks. Separate the real rate from the imaginary phase rate.
- Split the rate algebraically. In each direction x,y,z use the same DG
  or dual volume and face lifts for (a) electric drift n(E × ∇φ),
  (b) streaming and magnetic drifts, (c) the wave-speed penalty. Retain
  the actual state jump and wave speed in (c). E denotes the code's
  fixed magnetic geometry coefficient, **not** the electric field.
  Keep imposed losses, reinjection and any residual separately. Require
  the projected pieces to recover the full rate. A fixed-state change
  in the field alone cannot change (b).
- Split (a) further to identify the contribution of the multivalued
  potential trace. At each internal shared radial endpoint on each
  closed end plane take half the left-minus-right potential difference
  on the left and its negative on the right, zero elsewhere. Call the
  corresponding Q1 field the *jump part*. Subtracting it leaves the
  arithmetic mean on each side. Apply only the linear n(E × ∇φ)
  operator to this part, with the original state and edge weights.
  Report it as a subset, never add it to (a) a second time. No pressure,
  field solve or time evolution uses a modified state. This split is
  not unique and does not include feedback via the penalty or the
  other moments. In particular it need not equal C minus N.
- Compare instantaneous effects to finite-time changes separately.
  Replacing the receiver can change subsequent momentum and charge
  even if the initial density rate barely changes. No tendency or
  particular decomposition changes the preregistered tests.
