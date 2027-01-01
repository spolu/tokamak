# Scoring conventions · twist isolation

Supplement to the [plan](PLAN.md), written after dispatch but before
inspecting new trajectory measurements. No additional runs or changes
to the planned comparisons.

- Use the shape's same two intervals for every contrast. Compare C to
  archived signed B/P pairs at the **same** amplitude, timestep and
  clock for both frame 1 and frame 2. Require the previous isolation
  checks there as well as C's reproduction tolerance. A failed control
  invalidates the affected mode and shape, not the other mode. Keep the
  frame-1 comparison separate from the primary frame-2 outcome. Use
  the archived baseline only to check replication, not as the denominator
  of any new ratio.
- To score a gain contrast, require eligibility of **all** involved arms
  and all three settings. Compute ratios per setting before giving the
  range. Include raw ratios when ineligible, mark decisions unresolved.
  For direct C comparisons also give the signed cosine and coherence
  to C without rotating a vector. Suppress these when either amplitude
  is ≤10⁻¹³ n₀. The interaction equals (Z/T)/(F/C), not the sum or
  difference of gains.
- The first affected accepted step index i refers to the update starting
  at i. A save j includes that action only if j > i. Include all accepted
  inner and outer changes. A refusal advances neither clock nor budget.
  Report all signs, cold controls, cumulative flags and missing data.
  Keep extra quarter-interval samples descriptive. They cannot establish
  complete screens or replace primary scores.
- At each save reconstruct unmodified potential traces by an independent
  real-space solve on the actual charge in that lane. Transform the
  difference of the two signs, divided by two, at the injected k.
  Compare both ends to the free solutions at their own ends. Report
  RMS of the radial jump at each end over the eleven shared x vertices
  (x1…11), using the lower y corner of each cell once. Normalize by
  the RMS of **both free end traces** on those nodes. A small normalized
  jump does not ensure the right connection phase. Report the two end
  density shares separately. Marginals sum over the other coordinate,
  unweighted. No spatial realignment in a decision.
- An additional static diagnostic may evaluate the instantaneous
  time derivative at the already archived original frame-1 signed
  states with each of the seven operators. Use the same state on both
  sides of any operator comparison. Report the projection of the rate
  onto the signed electron density mode per µs, i.e. Re⟨a,ȧ⟩/‖a‖².
  This is not a step or a replacement for the finite-time experiment.
  It measures a density tendency, not an energy source or eigenvalue.
