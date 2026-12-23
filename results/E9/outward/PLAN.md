# E9 · Can earlier separatrix transport predict outer turbulence?

Frozen before scoring these forecasts. [Original time-order study](../README.md#2--which-side-leads) already inspected these simulations. Earlier–later asymmetry is known; incremental forecast skill is not. This is development evidence, not a blind test.

## Fixed support and observables

Use the verified E9 final 200 frames per run at the outboard midplane, z = 8. Fit on eight pilot simulations only. Evaluate once on the same two validation geometry groups, 16 runs. At x = 26 also transfer those fits without changes to the other 24 train32 runs (three more geometry groups), using the authenticated E0 reference cuts. Their time ordering is known; they are outside these fits, not outside FAFT training. No sealed tests, new archives, restarts or infrastructure.

At each original E9 origin t = 49…174 forecast one **future snapshot** of binormal RMS, not a window average or an aligned event. Freeze the six [pilot lags](../PLAN.md#follow-up--which-side-leads-exploratory):

| Cell | Grid distance from x = 12 | Ion density RMS | Radial E×B velocity RMS |
|---|---:|---:|---:|
| 16 | +13.3 mm | +12 µs | +14 µs |
| 19 | +23.3 mm | +16 µs | +30 µs |
| 26 | +46.7 mm | +22 µs | +40 µs |

Use the original E0 normalized binormal weights and a separate center per snapshot. Let G = cov(ni, vE,x) at x = 12, H = σn σv and ρ = G/H. G is turbulent ion flux, not full signed particle flux. Only t or earlier is observed. No wrapped shifts or interpolation.

## Information available at the same origin

| View | Inputs |
|---|---|
| A | Outer cell only: means and RMS of both densities and temperatures, potential and radial velocity RMS, local turbulent ion flux, H and ρ. Four snapshots through t and trailing 100 µs means. Include signed triangularity and prescribed power in all views; elongation is constant in pilot fits. |
| B | A plus four simultaneous separatrix histories of six RMS amplitudes and H. Giving the product explicitly prevents credit for multiplication alone. |
| C | B plus four separatrix G values. **Primary: C vs B.** |
| D | C with the entire separatrix history 80 µs older, within run. |
| OldG | B plus G alone delayed 80 µs. |
| Rho | B plus ρ instead of G. Same information when H is nonzero, different parameterization. |

Pair histories, training draws and target scaling across views. Forecast both targets jointly per ring with an unpenalized-intercept ridge and a small causal transformer (two 32-channel blocks, four heads, no dropout). Direct physical targets, fitted scales on pilot origins only. Fixed feature slots, standardized zeros for unused channels, unchanged regularization on shared columns. Ridge penalty 0.05 × training count × number of active flattened columns in A after standardizing each column. Transformer: original E9 512 AdamW updates, batch four, seeds 17–19, same draws and schedule. No validation tuning. Baselines: pilot mean, last observation, trailing 100 µs mean.

## Readout and decision

Report RMSE and MAE, skill over pilot mean, within-run skill after subtracting each run's mean forecast and target, and paired MSE reductions. Average squared losses before taking roots or comparing seeds. Primary summary: equal mean of the six fractional MSE reductions and of the six fractional centered-error reductions, not a sum across units. Also show per-task contrasts, wins by simulation, variation by geometry, power and triangularity sign, transformer seed range and a sparse check at t = 49, 74, …, 174. Repeated origins and six tasks do not give independent simulations.

Compare C against A, B and both stale controls. Separate the value of amplitudes (B vs A) from flux given amplitudes (C vs B). Look for reductions in both raw and centered loss, both estimators and both geometries, not one winning radius or seed. Examine upper-tail MAE and detection at ≤5% empirical false-positive rate for targets above the pilot 90th percentile. Thresholding the forecast by a validation ROC is a ranking diagnostic, not a deployable alarm. Report unavailable comparisons rather than imputing them.

If gains fail to transfer, keep the time asymmetry as a descriptive finding. No inference of propagation speed, causal direction or nonlocality from a lead–lag correlation or a forecast advantage alone. A robust result would motivate a separately frozen distance/geometry study on fresh cases.