# E10 · Numerical conventions for the paired tests

Written after dispatch, before inspecting any new scientific outputs.
These expand the [frozen scoring rules](PLAN.md); they add no trials.

- The time of an event is the start of its accepted RK update. A save
  at step j includes a correction first logged at i only if j > i.
  Treat any accepted B radial change or any accepted change in the
  previous outer pressure hierarchy as an intervention. Screen both
  signs *and* the exact cold trajectory at the same step count.
- For control agreement use |gain / primary gain − 1|, with the
  full-strength, 1,000-step probe as primary. Use the actual signed
  half-difference per pair, not the prescribed amplitude. Both gain
  controls must pass independently for each mode, as must the
  unshifted mode-vector cosines. Frame 3 only decides the test.
  Publish all matched frames and identify any missingness, nonlinearity,
  leakage, poor conditioning or intervention. No mode is realigned.
- For extra context compare the spatial distribution of each response
  to that mode in the unperturbed fluid, when resolved. Also show its
  complex coherence (invariant to a common phase) and signed cosine.
  Suppress overlap when either amplitude ≤10⁻¹³ n₀. These descriptive
  diagnostics cannot rescue the primary decision.
- For B versus V, compare only shared clocks at the same step count.
  Report pre/post-action distinction, both cumulative screens and
  complete nonzero-y cosine. Use full accepted clocks, not rounded
  labels, to judge extension. Prefix comparisons are not validation.
