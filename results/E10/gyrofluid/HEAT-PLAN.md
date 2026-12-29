# E10 gyrofluid · which way is downhill?

**Exploration.** The paper's effective heat diffusivity (Eqs. 10–12) uses a
long gradient from the edge to the separatrix. On the Gkeyll training atlas
and neural scan we inspected several differences, including cells 5→12,
11→13 and 12→13. Ion heat at 12 tracks the last two much better. We also
tried several linear regressions including offsets, densities, electron and
ion temperatures, particle and electron heat flux. Treat all atlas fits,
matched comparisons and 1,020-point neural maps as exploratory.

**Freeze here.** Test the following one-cell rule on the 16 Gkeyll validation
trajectories and their 16 warm Deep XL counterparts, without tuning on them.
Also check the preceding 200 µs Gkeyll window A, and A predictors versus B
outcomes. The primary outcome is final-window **signed net conductive ion
heat flux** at cell 12 (not the difference of directional components, not
total heat). This is a new contrast on previously studied simulations,
not blind validation of the scan, and not a prediction of heat from initial
conditions.

Let Γ be turbulent electron E×B particle flux, n electron density, T scalar ion
temperature in eV, all at cell 12, z=8. Δ denotes the inside sample minus
the outside sample. Motivated by shared radial displacement of n and T,
compare

* sign only, Q ΔT > 0, for 5→12, 11→13, 12→13. Use 12→14 for range.
* zero flux; the training median and training median within power;
* Q₀ = e Γ n ΔT / Δn and **Q₁ = e Γ (n ΔT / Δn − T/40)**, Δ at 12→13;
* the same two estimates for 11→13 and 5→12 as stencil controls.

The factor 1 and 1/40 were rounded after fitting two coefficients on Gkeyll's
220 matched training windows. No claim they are fundamental. Never divide
by zero, discard a reversal, or suppress extreme errors. Count unsupported
cases. Report raw gradient agreement separately from model predictions:
Γ can be inward, Δn negative. Primary check: Q₁ should reduce validation
MAE vs zero, power and the broad-gradient rule, and recover the sign better
than always inward. Check its increment over Q₀ and report failures too.
Evaluate A→B against B with A heat persistence as the temporal control.

**Why three gradients?** Cell 12 is the first open cell. 5→12 is the scan's
long baseline; 11→13 is centered but crosses the boundary; 12→13 remains
in the SOL but is centered half a cell outside 12. Positive sign agreement
on one stencil is not proof of local diffusion. Repeat sign checks using
nonoverlapping A and B, not just shared noise in the same average. Compare
the change of the local slope between matched model and Gkeyll windows to
the change of flux. Count both signs and report power/triangularity effects.
Preserve timing, drift, short-sampling and support flags in the original data.
