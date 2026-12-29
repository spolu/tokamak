# E10 · Gyrofluid balance and closure tests

29 December 2026 · separate from the C8 and boundary experiments. No new kinetic
runs. This is a reduced-equation investigation, not another FAFT training arm.

**Question.** How much of the observed *change* can the instantaneous eight
moments and potential explain, without the distribution or the neural operator?
Does a correction from the previous observation carry information that is not
in the instantaneous equation? Does Deep XL obey the same balances?

1. Start with the particle continuity equation (no third-moment closure
   required) and the perpendicular magnetic-moment equation (needs a parallel
   third moment and magnetic-drift fourth moments). Keep both species and
   pressure anisotropy. Test the electric drift, streaming, curvature and
   grad-B separately. Use the actual geometry and raw moments; never clip or
   impute. Use a linearization around each instantaneous binormal ring for
   ratios, not individual low-density divisions. Control with measured M3
   where available. Investigate local vs field-line heat flow.
2. Distinguish **centered balances** (both sides observed) from **causal
   predictions** of the next 2 µs (no future observations). Compare to no
   change, previous changes alone, and instantaneous physics with and without
   lagged terms. Fit shared linear coefficients on eight E0 pilots only.
   Report residual sum of squares divided by change sum of squares per run,
   not the error relative to the much larger state. Report the two species,
   closed and open regions, and radial averages separately. Only claim the
   support actually measured. A good one-step balance is not a closed solver.
3. Freeze candidates after pilot analysis, before scoring 16 validation tails.
   Use the last 100 frames on the same clock in Gkeyll and stored terminal
   Deep XL MSE warm predictions (within each trajectory, no mixture).
   The four 1 MW validation cases also have third moments. Validation has
   been used in prior work; this is not a sealed test. Retain all runs.
4. Separately test a radial transport law on the finer 15 × 17 × 4
   shaping map. Learn coefficients from Gkeyll training data only, compare
   matched windows before comparing to all 1,020 model cases at 2 ms.
   Report missing support, sign, power and triangularity dependence. Only
   six averaged observables are in the atlas; it cannot measure an
   instantaneous kinetic closure. No test trajectories, outcomes or tuning.

A finding must beat a meaningful control outside the calibration geometry,
survive a change in discretization or independent check, and state what would
falsify it. Do not equate spatial and temporal samples with independent runs.
Do not infer a kinetic mechanism from a coefficient or neural imitation alone.
