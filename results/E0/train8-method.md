# Train8 · reference method

**Exploratory training diagnostic, not validation.** The eight runs share one (κ, |δ|) block. Their median and 90th percentile describe these runs only. The official E3 reference uses the same 16 validation runs as the later models. Neither comparison is an independent-repeat noise floor.

## Forecast state and comparison

The [protocol](../../PROTOCOL.md#forecast-state--eight-native-moments-and-potential) uses `moment9`: `M0`, `M1`, `M2par`, `M2perp` (electron then ion in each pair) and potential. [Select the eight native moments](../../e0/moment9.py) from `extended` by name, component and unit, plus `phi` from `core`. Check alignment and checksums before computing a reference. There is no additional training export.

The table reports `moment9` first and the original diagnostic fields separately. Use identical time support and independent training means, variances and A-window thresholds. A difference in MSE across these states is not a forecast improvement: the targets differ. Compare the concentration of the squared copy errors and the agreement of physical observables.

For `moment9`, count nonpositive densities directly. At positive density, flag nonpositive directional temperatures via `M0 × M2par ≤ M1²` or `M2perp ≤ 0` in float64. No division in the score or normalization. Reconstruct ratios only for the paired midplane samples. Any nonpositive density there blocks the moment-based A/B aggregate and review; persistence still includes every eligible cell. Do not repair a failed division with the original diagnostics.

The [review](../../e0/review.py) records full-grid relative RMS for the two density checks and both `M2 = M2par + M2perp` identities. For each run compare reconstructed midplane values against the original diagnostics, including signed particle and conductive heat fluxes and both energy spectra by radius and window. The same potential and geometry determine both drift calculations; differences in the energy proxy can also reflect density.

## Support and averaging

- Accept exactly 00192–00195 and 00220–00223. Pair the final 200 consecutive configuration frames per run: A = the first 100 and B = the last 100. Nominally (−400, −200] and (−200, 0] µs relative to the final saved frame. Log native seconds, reject non-monotone times, missing support and clock deviations over 0.1 µs. Do not equate the last saved frame with convergence.
- Require a single solver revision across A and B. [Pilot headers](pilot-checks.md) show changes inside trajectories. Flag a pair that spans a change for review; do not move the windows, silently omit a run or change its split.
- Follow the [authors' gather script](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/gather_metadata.py) and [PyGkyl slicing](https://github.com/Antoinehoff/personal_gkyl_scripts/blob/f8320cb183adfc5eba520c997cc7bf8ef679bfe5/pygkyl/pygkyl/classes/frame.py). At r/a = 0.9, 1.0, 1.2 and z = 0 select the nearest grid-edge index in the cell-mean arrays. For 36 × 24 × 16 the analysis configuration and input-deck normalizations both select x = 5, 12, 26 and z = 8, zero-based. These are resolved grid samples, not interpolation to the exact physical surfaces.
- Average profiles and fluxes with the configuration Jacobian and trapezoidal weights over the binormal cell centers, then equal weights over time. Do not mask an unfavorable sign or clip values. Store signed means and edge-to-separatrix finite differences. Report the absolute A–B difference **after** averaging.
- For the exploratory persistence column, pool train8 frame cells to fit a mean and population standard deviation per field. Score only targets preceded by eight consecutive true frames, including windows across processing batches but never over a missing frame. Divide squared copy errors by field variance, average over eligible targets and cells within each run, average the eight runs equally, then average the nine fields. Keep all adjacent increments and revision-switch contributions separately for diagnosis. This is an in-sample check, **not** E1 validation.
- [Rare native cells](pilot-checks.md#rare-native-cells-dominate-the-one-step-error) can dominate the MSE. Report the ten largest cell transitions’ share of each field’s squared copy error per run. Separately sum the share at cells with any nonpositive density or directional temperature in either species at either transition endpoint. Count each transition once. Report nonpositive counts on the whole grid and the paired midplane samples separately. These checks do not change normalization, weights, or which transitions enter the score.
- Keep native input, exported arrays, cutouts, per-run statistics and hashes private. For precision, store M3par and M3perp in units of 10³⁰ s⁻³ to avoid float32 overflow. All other field labels and units live in the per-run indices.

## Observables

- T = (T∥ + 2T⊥)/3. Γ = n(vE×B + v∇B)ˣ, signed separately for each species. In W/m², Q = (3/2)e cov(T, Γ) for T in eV, as in [Hoffmann et al.](https://arxiv.org/abs/2605.01117v3), Eq. 12. Check Q against both the parallel/perpendicular split and mean transported thermal energy minus (3/2)e⟨T⟩⟨Γ⟩. The instantaneous energy channel is not conductive heat.
- Subtract each window's local time/binormal mean for fluctuation RMS, weighted Wasserstein-1 distance in physical units and extreme-event fractions. Count both tails beyond three times the median A-window RMS of the eight pilot runs per field and radius. This is a preliminary training-only scale, not a validation-dependent threshold.
- Correlation scales: interpolate the first 0.5 crossing. Use normalized overlapping temporal pairs without wraparound, and periodic binormal lags in simulation y coordinates. Search to half the window or half the domain. Never substitute zero for a missing crossing.
- Energy proxy: E×B kinetic energy density, not total gyrokinetic free energy. Transform contravariant drift through the covariant metric, take one-sided Parseval-normalized FFT power along y or t, sum vector components, average over the other coordinate, multiply by half the window-mean mass density. Exclude DC. Report mean absolute bin differences, separately for both axes and their low/middle/high thirds.
- Report median signed A and B fluxes separately; the discrepancy is the absolute within-run difference before aggregation, not the difference of those medians. Use one paired discrepancy per run and radius. Report median / P90 only on complete matched support. Never replace a failed pair. Keep the two sides, diagnostics and additional fields in private JSON.
- Estimate uncertainty on scalar time series with five contiguous 40 µs blocks per window. Report block-mean SE only if a block exceeds the initial-positive-sequence autocorrelation estimate. Flag drift when the first two and last two block means differ by more than twice their estimated combined SE. Flag sparse extremes (<3 occupied blocks) and unresolved correlation scales. These are screening diagnostics; small samples, residual drift or slow correlations preclude a definitive tolerance.

## Reproduction

After checking each private capture, export and bundle manifest:

```sh
uv run --locked python -m e0.reference EXPORT_DIR/00192 PRIVATE/00192.npz
# Repeat for the other seven pilot IDs. No generic directory glob over other cohorts.
uv run --locked python -m e0.floor PRIVATE/{00192,00193,00194,00195,00220,00221,00222,00223}.npz \
  --out PRIVATE/train8.json > PRIVATE/train8.md
```

[Cutouts and independent flux check](../../e0/reference.py) · [Paired reference](../../e0/floor.py) · [Data terms](README.md)
