# E9 · What predicts separatrix ion particle transport?

**First pass, 23 December 2026.** The [E10 XL study](../E10/xl/README.md) found that a slowly varying ion anisotropy profile and a fast turbulent ion particle flux described the magnitude of opposing heat contributions. Supplying an old flux lost most of that skill. Here we ask what predicts the flux itself. This is a reduced-data probe, not a closed transport solver.

## Fixed support

Use the verified final 200 frames (400 µs) of each of the eight E0 pilots for discovery and fitting. Transfer unchanged to all 16 validation tails. No raw downloads, new simulations, test data or changes to the nine-field fits. We inspected pilot signals, support and correlation scales before this plan. The validation simulations are familiar from model development, including E10. No validation tuning. Origin counts do **not** count independent cases: one training geometry group, two validation groups, four powers and both signs of triangularity per group.

At the outboard midplane, cell x = 12, z = 8, predict **G = cov(ni, vE,x)** over the next 5, 10 and 25 frames (10, 20 and 50 µs). Also predict mean signed ion particle flux including grad-B and signed conductive ion heat. Compute all three from native moments, potential and geometry with E0's velocity stencil, Jacobian/trapezoidal weights and joint time–binormal centering. Independently check against stored E0 cuts. No low-density masks, repaired values, dropped runs or time wrap. These are late-time direct flux probes, not frame-1 field training. Do not mix startup or solver switches into this matched late window.

Index each tail 0–199. Every view uses the same last observed frames t = 49…174 inclusive. Score t+1…t+h. The first 50 frames support causal averaging and lag controls. Report all 126 rolling origins per run, plus the six origins 49, 74, …, 174 with non-overlapping target windows. The latter can share histories. Measure profile drift and flux autocorrelation; do not assume saturation implies stationarity. Pilot radial half-correlation distances are about 1.44 cells for density fluctuations and 2.52 for radial velocity. One cell = 3.33 mm.

## Information and controls

| View | Available inputs, in addition to geometry |
|---|---|
| A | Current ion/electron density and temperature means at x = 12 and their centered radial gradients |
| B | A plus current mean profiles at x = 1…34 |
| C | A at t−3…t |
| D | A plus current fluctuation RMS of both densities, both temperatures, potential and radial E×B velocity |
| E | A plus directional temperatures, binormal E×B flow and its shear, and parallel flow shears |
| F0, F | A + D + E at t only, then over four frames. Radial stencil reaches ±2 cells. |
| F2, F4, F8, Fall, Ffar | F plus mean profiles at distances 1…2, 1…4, 1…8, all other interior radii, or only 6…10 on either side |
| R0, R | F plus current G; then four instantaneous G values and G averaged over the last 10, 20 and 50 µs |
| R10, R14 | R plus four frames of radial velocity RMS at x = 10 or 14 |
| Near, Far, Both | R plus all profile, amplitude, directional and instantaneous G measurements at distances 1–2, 6–10, or both |
| Stale | Both but with the far rings delayed 80 µs within the same run |
| Power | R plus prescribed power. No dynamic source or feedback data in the matched tail cache. |
| G3D | Four full native moment9 frames in coordinates spanning the pilot inputs. No supervised compression. |

Train the same small causal transformer with the same input slots, initializations, minibatch draws and update count for each view. Four slots, 32 channels, four heads, two blocks, physical batch four, 512 AdamW updates, seeds 17–19. Predict all nine standardized scalar targets jointly with equal loss weights. No checkpoint search. Fit scales and the full-field basis on pilots only. Include a linear ridge control with a fixed penalty of 0.05 times training count after normalizing mean squared feature norm to one. Compare with the training mean, repeating the preceding equal-duration window and a trailing 100 µs mean.

**Primary contrasts at 20 µs:** F vs F0 and R vs R0 (history), Fall vs F (profiles), Both vs Near and Stale (current distant signals after local information). Check 10 and 50 µs as well. Report paired MSE, MAE, within-run skill, both geometry groups and signs, seed spread, upper-tail errors above the training 90th percentile and reversals. Score each run equally, average losses across seeds, not predictions. A model must beat the training mean and have positive within-run skill to claim useful temporal prediction. Treat apparent gains as fragile if geometry groups, seeds or the non-overlapping check disagree. No mechanistic claim from prediction alone.

## A candidate signal and the FAFT check

On the pilots, the strongest current radial-velocity RMS correlation with future 20 µs G occurs at x = 10 (mean within-run Pearson r ≈ 0.42), two cells inward. Freeze this location. Compare affine pilot-only rules using this amplitude, mean ion density times this amplitude, the colocated x = 12 and mirrored x = 14 controls, and observed flux. Compare the same measurements after adding local information. Test a delayed amplitude as a timing control. This separation is within one velocity correlation length, not evidence for long-range physics.

Return to the [original XL 400k](../E10/xl/README.md) on the same histories. Compare predicted G at the existing E3 warm origin and trace the response to changing potential fluctuations at individual radii, with norm-matched controls. Check the first Fourier DC map and temporal head 2.9 identified independently by E10. Distinguish forecast skill, response of the network and physical causality. FAFT had 32 training cases and access to power; it is not an equal-budget eighth ablation. Any kinetic intervention belongs to E11.

## Follow-up · which side leads? (exploratory)

Added after the forecast comparisons. The validation associations with *future block means* are already known. On the pilots only, scan instantaneous turbulent flux against binormal RMS at each radius for ±48 µs. Define lag τ positive when the ring signal follows flux: `corr(ring[t], G12[t−τ])` on the same t = 49…174 as above, never wrapping. The pilot maxima suggest checking velocity RMS at x = 10, 16, 19, 26 with τ = −8, +14, +30, +40 µs respectively and ion density RMS at x = 16, 19, 26 with τ = +12, +16, +22 µs. Compare those exact lags against their time reversals on validation16; also repeat with the flux time held fixed. The other 24 train32 runs have E0 cuts at x = 12 and 26 only for this comparison. Use them as a separate transfer check for the outermost ring. These cases were in FAFT training but not the E9 fits. Signed lags describe time ordering, not physical propagation or causal direction.
