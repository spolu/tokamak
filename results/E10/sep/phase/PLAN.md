# E10-SEP-B · Change the phase of the parallel connection

**27 December 2026 · short sensitivity test, not a steady-state scan.** [Motivation](../README.md) · [Control design](../CONTROL.md) · [Surface mapping](../TRACE.md). The authors have not confirmed whether the published connection is intentional. B is a diagnostic perturbation, not a correction.

## What changes?

Keep the [E3-2b driver](../../../../e1/freerun/twins_loop.c), solver revision `6362e2a19fa52eb7fc095023a14a2939504ecacc`, grid, powers, source feedback, limiter, warm kinetic checkpoints, timestamp caps and SM89 GPU library. Change only the two shift callbacks. Subtract half a binormal period from the lower callback and add it to the upper. The lower donor therefore moves by another **12 cells**, the upper by −12. Both species use these callbacks; the potential uses the lower one. No change of radial shear, sector size, x or z grid, bias plane, limiter position, field-line pitch or source. No smoothing, state repair or projection of the initial kinetic distributions onto a new equilibrium.

| Shape · κ=1.8, 0.5 MW | A and repeat A | B · half-period offset |
|---|---|---|
| NT, δ=−0.60, `00225` | Reuse both verified [E3-2b](../../../E3/restart-errors.md) high D0 and D1 trajectories | New |
| PT, δ=+0.60, `00253` | Two new identical starts | New |

Four new single-rank L40S continuations, not six. Selection uses available verified controls and a strong-shaping matched pair. Both species have native kinetic frame **505** on both signs at 1010.0268 and 1010.0302 µs respectively. Use each run’s actual 16 subsequent archived clocks through frame 521 (nominal +32 µs). Retain initial fields, step histories and every failure. No sealed tests, neural fits or extrapolation to stationary transport. Compare every start with native moments. Require relative RMS <10⁻⁵ per moment and <0.1 for potential at restart. Recompute potential under the assigned boundary. Check B's changed boundary directly; the offset should not preserve the old lower trace. No rerun of an accepted branch.

## Frozen readout

Primary window +18 to +32 µs (last eight observations), secondary +2 to +16 µs and all 16. Origin separately. Use the same [signed parity scores](../PARITY.md) on z=2…13. For each shape, mode k and observable write P for the closed-region parity score. Compare the odd modes to mode 4 using

$$U=(P_3+P_5)/2-P_4.$$

A direct boundary phase change reverses the factors for 3 and 5, not 4. **Prediction:** relative to mean A, B reduces U in the interior, first in potential coherence. Test ion density coherence and signed turbulent ion transport separately. Require a decline in both shapes greater than the full A-repeat gap for each shape plus numerical tolerance (10⁻⁶ in coherence, 10⁻⁴ in 10²⁰ ions/s). Show individual modes, A repeats, early/late, the open comparison and the direct change in the odd-mode average. A decline driven only by larger mode 4 does not establish odd-mode suppression. Call an odd preference reversal only if mean-A odd score is positive and B odd score is negative. Do not select the best lead. A branch comparison needs the full six-trajectory panel.

Separately measure NT − PT changes in [D, the 20 mm covariance and smooth 80 mm split](../../../../e10/SEP.md) at x=11/12 and across both regions. Use each branch's actual shift for the closed z derivative; check using only z=2…13 as well. Show the range of all four NT/PT A-repeat combinations. If controls lack consistent signs there is no crossover retention claim. Check nonpositive densities and directional temperatures, moment particle and kinetic energy inventories, and accessible limiter flux diagnostics. The saved E3 observation set does not include complete time-integrated source or boundary budgets. Do not infer net exhaust, resolved energy balance or confinement. A short response can reflect an initial mismatch; one state per sign is not a generalization test.

## Operator gate

Before plasma evolution, built the pinned Gkeyll CPU twist-shift kernels and tested all 12 sector harmonics for both shapes, edges and both configuration and 3x2v hybrid bases. B matches a 12-cell permutation of A and the predicted sign to **1.1×10⁻¹³** relative to the input. Their forward–reverse maps agree to 1.1×10⁻¹³; neither is an identity (up to 0.69 relative error for synthetic arbitrary subcell slopes). The independent P1 integration agrees to 1.1×10⁻¹³. Applying A to archived upper potential traces on pilot 00193 reproduces all 131 evolved lower faces within 10⁻⁶; B reproduces none. This is a fixed-state operator check, not an evolving transport result.

[Operator checks](operator.csv) · [Trace checks](operator-faces.csv) · [Native harness](../../../../e10/sep_twist.c) · [CPU build](../../../../e10/sep_twist.sh) · [Checks](../../../../e10/sep_operator.py) · [Matched driver](../../../../e10/sep_phase.py)

## Execution

Stage only the needed PT members after verifying its private archive in Paris, not on the laptop. Reuse unchanged NT native distributions and both archived controls. Hash and verify all private runtime parts and results, with create-only off-host readback before each next interval. Stop on mismatched support, identity, hold, timeout or inability to verify. Use independent provider and guest deadlines. Fully retire dedicated compute, disks, IPs, groups and temporary watchdog access. No change to E0 or the concurrent training campaign.

[Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff) · [TCV ensemble](https://doi.org/10.5281/zenodo.20146930). Research notes; no author endorsement implied.
