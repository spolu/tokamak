# E10-C8-D · Does a pressure-gradient drift explain the phase residual?

**27 December 2026.** The [phase study](../phase/README.md) found that increasing observed E×B displacement by 25% helped in the closed region and hurt in the SOL. Test pressure-gradient corrections and numerical alternatives on the same frozen checkpoint and existing simulations. This is exploratory validation, not a new independent dataset. Fits are small auxiliary regressions on eight pilots, never updates to FAFT. No new solver, cloud resources, test access or change to the original scorecards.

## Signed profiles

Use the y-mean binormal flow that performed well in [E10-C8-P](../phase/MEAN.md). Average over y at each native radial and parallel coordinate. For species s let `p⊥s = m_s M2⊥s / 2` and form

```
v*sʸ = b_z/(JB) · ∂x mean_y(p⊥s) / [q_s mean_y(n_s)]
v_modelʸ = γ mean_y(v_Eʸ) + α v*eʸ + β v*iʸ
```

Use the signed solver charges (electron negative), physical spacings, cell-centered differences with one-sided ends and the same metric and 2 µs conversion as before. Compute the native-ring ratios **before** averaging the 2 × 2 x,z sites per patch. The support check found nonpositive point densities but strictly positive binormal means at forecast and edit origins. Verify this again and fail for a nonpositive denominator. Keep every cell, without clipping. A scalar perpendicular-pressure drift is a candidate wave-phase term, not net particle motion or the complete anisotropic force law.

## Primary test

Predict the complex pair’s rotation at +2 µs by a periodic shift in y only. Use the same 152 training and 304 validation origins, [pair](../values/README.md) and amplitude-weighted circular loss as E10-C8-P. Score the whole grid, closed region and SOL, pooling within a run before ratios. Compare:

- Measured E alone, 1.25 E, E plus each full signed species term separately.
- Pilot-fit E gain, **two independent E gains** (closed and SOL), E plus either one signed coefficient, and **E + α e + β i** (primary hypothesis). Also test nonnegative species coefficients, and joint fit γ, α, β. The two-gain E model is a matched-parameter regional control.
- Preserve the fitted primary coefficients but replace the species profiles by a shared training mean or by profiles from 8 µs earlier. Fit each family on pilots only. Measure coefficient stability leaving out one power (both signs) at a time and the cosine of the two species predictors. A successful combination with unstable coefficients does not identify a species.

Calibrate in modes 1–5 on the 12-patch y axis using the exact amplitude-weighted **modal** phase loss (both signs), normalized by stationary modal loss per simulation and averaged equally over pilot simulations. Optimize bounded coefficients (γ in [0,2], signed α and β in [−2,2], nonnegative check [0,2]) with deterministic multiple starts, no unwrapping. Keep the primary **spatial** phase score separate. Report the originally proposed γ=1 result even if the free-γ model is better. Do not select formulas on validation.

For the previously specified 64 [phase interventions](../phase/PLAN.md), substitute the predicted rotation of the preceding pair, retaining its amplitude and all other paths. Report error against the true next density and recovery relative to removing rotation. To call the primary correction an improvement over speed calibration, require lower median paired losses and wins in a majority of runs versus both 1.25 E and the pilot-fit global E gain, for spatial phase loss and density forecast MSE. Also show the comparison with regional gains. This does not establish a physical mechanism.

## Cadence and spatial checks

1. Re-encode the observed +4 µs endpoint and transport for double the interval at the **original** velocity. No future velocities or changes to coefficients. Compare +2 and +4 µs on identical origins. Test 1–5 individually by direct Fourier rotation, and the analytic density and potential signals as non-neural controls.
2. Repeat the +2 µs score with fourth-order radial differences and with gradients taken after radial coarsening. Compare real density phases at native 24 y cells and after two-cell averaging, keeping the same x,z averaging. Keep the original scaling of metres per cell.
3. Manufacture a **known pure E×B translation** of each actual native density snapshot by its native mean E displacement, separately at every x,z using a periodic Fourier shift. Compare at 2 and 4 µs after averaging to the patch grid, and at native y resolution. Quantify any apparent improvement from pressure or increased speed in this null. Also test an exact resolved Fourier phase on the patch grid. These are sampling and postprocessing checks; archived snapshots cannot establish solver convergence, resolve sub-2 µs motion or exclude boundary effects such as the [E10-SEP observation](../../sep/README.md).
