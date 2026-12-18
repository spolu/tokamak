# E0 · Train32 and validation

18 December 2026 · [Public exports](EXTRACT.md) · [Training scales](train32-scales.json) · [Complete scorecards](validation.md) · [Reproduce](exports.md#reproduce-the-e0-baselines) · [Costs](cost.md)

**All 48 runs passed extraction and storage checks.** The +2 µs `moment9` persistence loss to beat is **0.15904347**. The two validation geometry groups have nearly identical total loss, but not identical physics. At the separatrix, median density RMS differences between adjacent windows are four times larger in the higher-elongation group. A single loss cannot establish transport fidelity.

## E1 handoff

| Geometry split | Runs | 3D frames | Eligible targets | Kinetic pairs | Three bundles, GB |
|---|---:|---:|---:|---:|---:|
| Train32, including train8 | 32 | 27,126 | 26,870 | 5,438 | 120.79 |
| Validation · κ = 1.2, abs δ = 0.15 | 8 | 7,972 | 7,908 | 1,598 | 35.49 |
| Validation · κ = 1.8, abs δ = 0.60 | 8 | 4,684 | 4,620 | 939 | 20.87 |
| **Total** | **48** | **39,782** | **39,398** | **7,975** | **177.15** |

Use the [frozen split](splits.json) and verify each [completion marker and file](exports.md). From `extended`, take electron then ion `M0`, `M1`, `M2par`, `M2perp` in that pair order; append `phi` from `core`. The [loader](../../e0/moment9.py) checks labels and units. Arrays are float32 `[time, channel, 36, 24, 16]`. The selected nine channels represent 19.80 GB, not another stored copy. No kinetic input, future diagnostic or source feedback enters the forecast state.

Use **`train32-scales.json → moment9`** in the recorded field order. We pooled 374,989,824 training frame cells per field for the mean and population standard deviation. Extreme thresholds use only the 32 training A windows. The [training reference rule](PLAN.md#training-references-for-later-comparisons) fixes the flux scales and treatment of near-zero denominators. We froze these statistics before loading validation for scoring. No model or sealed test data were used.

Every target has eight consecutive true inputs from its own run. Copy the last frame, divide each field’s squared increment by its training variance, average cells and targets within a run, then weight the 16 runs and nine fields equally. The two groups contribute equally despite different lengths. All eligible targets count, including solver transitions. This is not a free rollout.

| Validation | Persistence MSE | Electron M1 share of error | Potential MSE |
|---|---:|---:|---:|
| κ = 1.2 | 0.15906822 | 79.36% | 0.02586 |
| κ = 1.8 | 0.15901872 | 77.63% | 0.04830 |
| **Both** | **0.15904347** | **78.50%** | **0.03708** |

**[What dominates the loss?](m1.md)** Electron M1, not a few extreme cells. Binormal fluctuations inside the separatrix in that one channel account for 75.39% of all-field persistence loss. Across validation runs and moment fields, the largest share attributable to ten individual cell transitions was 0.0713%. For the native electron parallel temperature, the *median* share was 99.986%. Native diagnostic persistence was 21.4624, dominated by ion parallel temperature. Those targets and scales differ from `moment9`; the difference is not a model improvement.

We retained all nonpositive states. On validation, 2,073,691 of 173,187,072 cell transitions (1.20%) had a nonpositive moment density or inferred directional temperature at either endpoint. None occurred in the paired midplane samples. Training A/B contained one nonpositive inferred ion parallel temperature, but no nonpositive density. See the [full counts and error shares](validation.md). Never mask, clip or substitute a diagnostic.

## E3 reference · Gkeyll vs Gkeyll

A = preceding 100 frames; B = final 100 frames. Both span nominally 200 µs and use the final solver revision in every validation run. At the [three midplane samples](train8-method.md#support-and-averaging), reconstruct ratios from cell means, then compute signed particle flux and conductive heat flux from the temperature–particle-flux covariance. Apply the same diagnostics to a future C rollout. Compare absolute differences within each run before taking quantiles across runs.

| Separatrix, median / P90 absolute A–B difference | κ = 1.2 | κ = 1.8 | Both |
|---|---:|---:|---:|
| Electron density RMS, 10¹⁷ m⁻³ | 0.520 / 1.745 | 2.100 / 3.745 | 1.082 / 3.605 |
| Electron conductive heat flux, kW/m² | 2.109 / 4.642 | 2.719 / 5.014 | 2.288 / 5.042 |

The [full tables](validation.md) show both representations, all radii, signed means, gradients, spectra, correlations, distributions, tails and support flags. At the separatrix the median signed ion heat flux is **negative** in A and B (−1.501 and −1.216 kW/m²). The median of absolute differences is 0.415 kW/m², not the difference of those two medians.

**Not a stationary noise floor.** The six consecutive late 100 µs windows per run all use the final revision. Across those windows the validation median separatrix electron density RMS ranges from 2.42 to 2.52 × 10¹⁸ m⁻³, and electron heat flux from 16.07 to 17.63 kW/m². These pooled values hide drift: the 40 µs block check flags 7/16 density RMS pairs and 11/16 electron heat-flux pairs. Eight density-extreme pairs have inadequate support. The edge potential correlation length has a resolved half-height crossing in only 8/16 pairs; no partial aggregate is reported.

| Separatrix time series | Median estimated autocorrelation time | Windows with block SE / 32 | Median available block SE |
|---|---:|---:|---:|
| Electron density | 14.73 µs | 32 | 1.77 × 10¹⁷ m⁻³ |
| Electron temperature | 17.78 µs | 30 | 1.50 eV |
| Electron conductive heat flux | 4.93 µs | 32 | 1.59 kW/m² |
| Ion conductive heat flux | 4.24 µs | 32 | 0.342 kW/m² |
| Electron particle flux | 3.61 µs | 32 | 9.44 × 10¹⁹ m⁻² s⁻¹ |
| Ion particle flux | 3.38 µs | 32 | 9.61 × 10¹⁹ m⁻² s⁻¹ |

We estimate SE from five contiguous block means only when 40 µs exceeds the initial-positive-sequence autocorrelation estimate. These are screening errors, not independent-run confidence intervals. The first 100 µs is a separate transient check on the earlier revision: 12/16 startup cutouts contain nonpositive density, so no complete moment-based startup comparison is possible. We did not move any window.

## Numerical and physical checks

- All 14.705 TB matched sender SHA-256 and disk readback. The 48 records contain 521–1,058 frames each. Saved intervals range from 1.961 to 2.011 µs for 3D fields and 9.963 to 10.010 µs for kinetic pairs. No missing core frames, extended channels or paired kinetic outputs. All runs contain both solver revisions. The [00255 MPI restart](exports.md#validation-00255--mpi-restart) required an archive-reader exception, not different physics.
- Preserved all 18 integrated series per run, including 75,694,302 original rows and masks selecting 71,538,336 latest-branch rows. No latest-branch gaps. Never treat restart duplicates as independent samples.
- Worst DG reconstruction RMS divided by peak component RMS: 6.79 × 10⁻¹⁰ or less. Full-grid M0 and M2 identity discrepancies were below 3.26 × 10⁻¹¹ and 3.27 × 10⁻⁸ respectively. Independent midplane drift and transport checks agreed within 6.26 × 10⁻⁷ relative RMS. Independent covariance calculations agreed within 1.28 × 10⁻¹⁷ of the peak product scale.
- Ratios of cell averages differ from native weak division. Worst validation run RMS error relative to native RMS over the paired cuts: 7.45% flow, 0.905% scalar temperature, 0.0387% instantaneous particle flux. Over the 96 run × radius × window means, relative RMS differences in conductive heat flux were 1.59% for electrons and 1.91% for ions. **Two near-zero ion heat fluxes changed sign** at the separatrix. Both moment values were below 22 W/m² in magnitude, both native values below 73 W/m². Neither representation replaces the other.

## Existing kinetic restart comparisons

We rescored the [nine continuations](../E0-noise-floor/draft/report.md) of training run `00193` at frames 25, 125 and 550. These A/B/C labels are restart branches, not the statistical windows above. We verified all 108 original field MSEs, then checked the new values against analytic rescaling. No new simulations.

| Matched +2 µs comparison | Train32-standardized MSE | Fraction of matched persistence | Binormal-mean share |
|---|---:|---:|---:|
| Persistence | 0.103781 | 100% | 4.44% |
| Full restart A vs archive | 0.006500 | 6.26% | 99.40% |
| A vs tiny perturbation B | 0.002781 | 2.68% | 99.05% |
| A vs hidden change C | 0.001367 | 1.32% | 99.63% |

Keep the 125-A and 550-A control warnings. The denominator is persistence on the **same three starts**, not the held-out 0.15904347. Restart fidelity and sensitivity are empirical comparisons; neither gives an irreducible model loss. The [clock and ω_H audit](../E0-noise-floor/clock.md) finds a closely matching spatial mode but no timestep-convergence proof.

## Reproduction

The [scorecard and stability commands](exports.md#reproduce-the-e0-baselines) reproduced the calibration, scores and late-window checks byte for byte. A separate calculation reproduced pooled means and variances, A-only thresholds, equal-run loss, group quantiles and signed transport. All 1,680 public objects matched the inventory, all 48 anonymous completion markers matched the verified copies, and all extraction workers, disks and temporary IPs were removed. The [other 208 originals](upload-208.md) are a separate storage-only transfer.

[Hoffmann et al. · source](https://doi.org/10.5281/zenodo.20146930) · [Simulation study](https://doi.org/10.1088/1741-4326/ae4eff) · [Scientific non-commercial use and co-authorship](README.md)
