# Scoring the inner-cell budget

Supplement to the [plan](PLAN.md), fixed during setup before reading any
trajectory results. The origin-only consistency checks in [START](START.md)
were already complete. No new arms or changes to the decision rules.

Use nonzero electron density k11 of the 24 binormal cell means with
forward normalization and negative exponent. Multiply by √2 for the
one-sided amplitude. A ring has 16 complex z entries. Use unweighted
norms, conjugate the left argument, and no fitted offset, rotation or
rescaling. Power shares use the full domain except where explicitly
labeled *two rings*. The x01 error is the norm of the complex model
minus kinetic endpoint at x0 and x1 together, divided by the norm of that
kinetic slice. Gains use each run's own initial mode. Compare N against
the authenticated N at the same timestep, not against the other N step.

For each ring let u, v be the initial and final model wave and d the
kinetic endpoint minus the kinetic start. For an integrated RHS term h,
report both complex projections

$$F(h)=v^*h/\|v\|^2,\qquad K(h)=d^*h/\|d\|^2.$$

A value of one is one final fluid wave or one observed kinetic change
along its own direction. These terms are signed and can cancel. Closure
uses the norm of the residual divided by the norm of v−u. Test both
component sum and independently sampled full RHS. Exclude direct x0
corrections, rejected updates and incomplete or flagged intervals from
physical attribution. The initial density RHS, separate from integration,
uses the instantaneous wave and rates per µs.

Two supplemental identities separate cause from accounting:

1. Sum RHS terms to reconstruct the fluid k11 trajectory at ten equal
   subdivisions, starting at u. Compare with the recorded full density
   change at the endpoint. Within each subdivision let a and b denote
   the two consecutive wave vectors. Ring power increment from term h is
   the real part of (a+b)*h, where * denotes conjugate transpose. Let S
   be the initial share at x0 among the two rings, and P the sum of their
   **end** powers. The contribution to the change in this share is
   ((1−S) ΔP₀ − S ΔP₁)/P. Sum across subdivisions. This exact additive
   allocation depends on the subdivision convention, not a transfer
   of conserved power. No intermediate kinetic trajectory is inferred.
2. For a paired arm v and reference n, write b for the kinetic endpoint
   over both rings. The decrease in squared relative error attributable
   to a **difference of integrated terms** hᵥ−hₙ is
   Re[(2b−v−n)*(hᵥ−hₙ)]/‖b‖². Positive improves the error. This includes
   responses of the evolving plasma, not just the changed expression.
   Sum to recover the full paired change. A term's sign need not predict
   the effect of modifying it. Only whole-run contrasts test that effect.

Do not treat a failed screen as a negative scientific decision. Mark
physical contrasts unresolved if required runs or controls are ineligible.
Retain separate numerical scores. A gain/phase pass at this clock is not
survival or a later-interval pass.
