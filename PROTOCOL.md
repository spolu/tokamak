# Gkeyll: Learning turbulent plasma dynamics with neural operators

Experimental research plan · 14 December 2026

***Can a neural operator accurately approximate the short-term evolution and long-term statistical behavior of a turbulent gyrokinetic plasma, at a fraction of the computational cost?***

## Success criteria

| Result | Test |
| --- | --- |
| **Minimum · Forecast** | On held-out runs, beat both persistence and Local-T on E1’s nine-field next-frame MSE at +2 µs. |
| **Good · Simulate** | On unseen geometries, reproduce transport, spectra and fluctuation distributions within Gkeyll’s measured variability, even after individual eddies diverge. |
| **Excellent · Accelerate** | Pass both tests at **1% of Gkeyll’s end-to-end compute**, including initialization. |

## Forecast state · eight native moments and potential

**Predict the moments Gkeyll writes, not the flow and temperature ratios it derives from them.** Use the following nine 3D cell averages (`moment9`) for history, targets and rollout feedback. [E4-B](#e4--autoregressive-higher-moments) adds four third-order moments to all three. Within each pair, electrons come first, then ions.

| Channels | Native field | Native units | Physical interpretation for species s |
| --- | --- | --- | --- |
| 1–2 | `M0` | m⁻³ | Number density |
| 3–4 | `M1` | m⁻² s⁻¹ | Parallel momentum density = mₛ M1 |
| 5–6 | `M2par` | m⁻¹ s⁻² | Parallel kinetic energy density = ½ mₛ M2par, including bulk flow |
| 7–8 | `M2perp` | m⁻¹ s⁻² | Perpendicular kinetic energy density = ½ mₛ M2perp, both perpendicular directions combined |
| 9 | `phi` | V | Electrostatic potential |

Use the native units. The positive mass factors cancel under per-field standardization. Keep the two energy components separate to retain anisotropy. These are moments of the 5D distribution, not the distribution itself.

**Why change?** [Hoffmann et al., pp. 6–7](https://arxiv.org/pdf/2605.01117v3#page=6) describe how dividing by low density in the far SOL can produce temperature artifacts. In [two partial pilot archives](results/E0/pilot-checks.md#rare-native-cells-dominate-the-one-step-error), the ten largest cell transitions accounted for **99.97% and 96.09%** of squared electron parallel-temperature persistence error. Reintegrating the native 5D snapshots reproduced the spikes before conversion to `float32`. E0 must measure how much concentration remains in the moments.

## Shared training objective

**[E5 decision · 25 December 2026](results/E5/norms/decision.md): use per-field relative L2 for new FAFT scale-up fits.** For each example and each of the nine standardized `moment9` fields, compute `‖prediction − target‖₂ / (‖target‖₂ + 1e−6)` over all spatial cells in FP32. Average the 4 × 9 ratios equally. The denominator uses the standardized target field, not its change from the previous frame. Use [the same implementation as fit C](e1/forecast/relative.py) for preflight and optimization.

**Keep standardized MSE for evaluation.** Monitor training and validation on matched origins. Use full validation reset MSE for checkpoint selection and early stopping. Do not compare raw optimizer losses across objectives. The historical E1–E2 mixer comparisons and original E5 size and duration fits optimized this same MSE. For each forecast origin:

$$\\mathcal{L}\_{H}(\\theta) = \\frac{1}{9HN}\\sum\_{h=1}^{H}\\sum\_{c=1}^{9}\\sum\_{i=1}^{N}\\left(\\frac{\\hat{x}\_{t+h,c,i}(\\theta)-x\_{t+h,c,i}}{\\sigma\_{c}}\\right)^2$$

Here `t` indexes saved frames 2 µs apart, `H` is the number of predicted frames, `N` is the number of spatial cells, and `σc` is field `c`’s standard deviation fitted on training data only. The formula uses predictions and targets in physical units. If both are already standardized, take their MSE directly.

**E1 decision: train at H=1 only.** Optimize one next-frame prediction from the observed history available so far, [including startup](#dataset-preparation-for-new-fits). No horizon curriculum or H>1 training. In the [matched 200k comparison](results/E1/closeout.md#why-h1-only), direct H=1 won on reset and four-step mean error. The curriculum improved the fourth lead alone, not enough to change the decision.

Longer rollouts are **evaluation only**. Start once from four observations (warm) or `[0,0,0,I]` (cold). Keep these results separate. Repeating frame zero was an [E3B control](#e3b--shaping-trends), not the cold-start default. Feed back predicted moments and potential directly, without dividing by density or converting through temperature. Score every lead against Gkeyll; weight fields and cells equally. Do not clip or mask low-density cells. Report one-step reset separately. Transport statistics and physical consistency are evaluation criteria, not loss terms.

## 1. Architecture at a glance

Start with **Axial-T at fixed resolution**. Each model uses six transformer blocks and about 3.5M weights.

```text
+--> 4 frames x 9 fields (2 us apart)
|                  |
|        2x2x2 patch encoder <--- geometry + power
|                  |
|      +------------------------+
|      | Spatial mixer (varies) |
|      | Causal time attention  | x 6
|      | Feed-forward layer     |
|      +------------------------+
|                  |
|           Linear decoder
|                  |
|        9 fields at t + 2 us
|                  |
+--- Drop oldest, append prediction
```

| Model | Spatial mixing within one frame | Comparison |
| --- | --- | --- |
| **Axial-T** · E1 | Attend along the radial, binormal and parallel axes in sequence. | Whole-grid reference. |
| **Local-T** · E2a | Use the same attention but only immediate neighbors on each axis. | Does direct access to distant patches help? |
| **FNO-T** · E2b | Learn a distinct map for each retained Fourier mode. | Is wavelength-specific mixing more efficient? |
| **AFNO-T** · E2c | Share a nonlinear map across modes within each channel group. | Can the same budget cover more frequencies? |
| **[FAFT zero-shift](results/E2d/FAFT.md)** · E2d | Combine radial attention, a binormal Fourier mixer and field-aligned attention. | Connect closed endpoints at the same binormal coordinate. Leave open lines unconnected. |

On the verified 36 × 24 × 16 grid, Axial-T uses 65,664 attention scores per head per frame versus 2,985,984 for full spatial attention on the 18 × 12 × 8 patches. That is **45× fewer scores**, not a measured speedup.

## Data classes

**Extract three datasets per run. Keep the originals separately.** E0 targets the 220 available training runs and all 16 validation runs. The 16 test runs stay sealed.

| Class | What we keep | Purpose | Estimate for 236 runs |
| --- | --- | --- | ---: |
| `core` | Density, parallel flow and two directional temperatures per species, plus electrostatic potential. Geometry, prescribed controls and timestamps. | Potential and conditioning for forecasting; independent diagnostic checks and original persistence baseline. | 86–97 GB |
| `extended` | Native velocity moments, radial velocities, particle and thermal energy fluxes, source terms and integrated diagnostics. | Eight forecast channels, additional moments for E4, reference diagnostics and E9 flux targets. | 174–195 GB |
| `kinetic` | Electron and ion distributions, reduced to one `float32` cell average per species per 5D cell. | Reserved for the parked velocity-space comparison. | 183–411 GB |
| `full` | Original `.gkyl` archives with native discontinuous Galerkin (DG) coefficients and metadata. | Cold storage for verification and re-extraction. Not a fourth training input. | 72.04 TB |

**No change to the exports.** Assemble `moment9` at load time from `extended` (`M0`, `M1`, `M2par`, `M2perp` for each species) and `core` (`phi`). Select channels by name. Require matching run, grid, frame, native time and solver revision. Flag missing channels; never infer them by multiplying cell-averaged density, flow and temperature. No fourth export or archive replay is needed for this change.

The three exports are additive, not copies of one another. **Budget 1 TB of fast storage** for the estimated 442–703 GB of uncompressed exports. The original archives and temporary extraction space are separate.

### Dataset preparation for new fits

**Decision after [E4b](results/E4b/README.md): train from frame 1.** Make the initial transient part of every new four-frame forecast dataset, across data and model sizes, seeds and matched controls. Preserve [E7’s independent pre-registration](#e7--power-jump). This changes which examples the optimizer sees, not the exported fields, network, loss or scoring windows. Retain the old sampler only for reproductions or an explicitly labeled ablation.

1. **Keep the entire native sequence.** For a run with `N` frames require IDs `0…N−1` on the matched clocks. Keep transients and revision transitions. Fail on missing frame zero, duplicates or gaps. Never invent frames at a restart, cross a run boundary or use the end of another run as history.
2. **Fit scales before padding.** Use only real frames from the designated training cohort, including frame zero. Standardize the dynamic fields, then fill slots **before frame zero** with literal zeros in every dynamic channel. Padding is not a physical zero passed through the transform or a repeated initial state. Never store it in the exports or include it in normalization. Keep the run’s real geometry and prescribed controls in every example.
3. **Draw a run uniformly, then a target uniformly from `1…N−1`.** Use the four preceding slots, oldest first. Train on observed frames, never on future frames or predictions. No extra startup weighting. Frame zero is an input, never a target. Let `I = G₀` denote the standardized initial state:

| Target | Dynamic history for training |
| --- | --- |
| G₁ | `[0, 0, 0, I]` |
| G₂ | `[0, 0, I, G₁]` |
| G₃ | `[0, I, G₁, G₂]` |
| G₄ | `[I, G₁, G₂, G₃]` |
| Gₖ, k ≥ 5 | `[Gₖ₋₄, Gₖ₋₃, Gₖ₋₂, Gₖ₋₁]` |

**Audit training and scoring separately.** The [shared sampler](e1/forecast/startup.py) gives `Σ(N−1)` distinct targets. On train32 this is **27,094**, up from 26,102: 96 padded targets and 896 unpadded targets at frames 4–31. Recompute counts for each cohort. Record the policy, ordered draw digest and sampled counts by target range. Compare models on the same roster with the same sampler seed and budget. Do not mix historical and startup-trained fits on a scaling curve.

**Keep comparable scores.** The 32-frame eligibility rule still defines the unpadded reset and four-step scorecards, monitors, persistence and checkpoint selection, not optimizer eligibility. Only the last four observations enter the model. Validation16 retains **12,144 reset** and **12,096 four-step** origins. In cold free runs, replace G₁ onward with predictions only; G₅ is the first forecast with no observed dynamic input. Report cold and warm statistics separately, including numerical failures and physical violations. Never fold cold starts into the matched reset score.

## 2. Reference data and first experiment

Use Hoffmann et al.’s *Gkeyll TCV Miller Geometry Parameter Scan Dataset* (Zenodo, DOI 10.5281/zenodo.20146930) and *High-throughput full-f gyrokinetics of the tokamak boundary* (arXiv:2605.01117v3). The scan covers the confined plasma edge and scrape-off layer (SOL). We forecast nine 3D fields, not the full 5D distributions.

Related work: GyroSwin (arXiv:2510.07314) forecasts 5D gyrokinetic dynamics. GKFieldFlow (arXiv:2601.02614) predicts 3D potential fields and transport.

| Property | Reference campaign |
| --- | --- |
| Parameter grid | 8 elongations κ from 1.1 to 1.8 × 8 triangularities δ (±0.15, ±0.30, ±0.45, ±0.60) × 4 powers (0.1, 0.5, 1, 5 MW) |
| Physical duration | 1.04–2.11 ms per run; mean solver steps of 2.2–4.5 ns across cases |
| Saved states | 3D moments every 2 µs; lower-frequency 5D distributions; integrated diagnostics |
| Archive | 256 files, 77.64 TB from the listed byte counts |
| Original compute | 17,000 four-GPU node-hours, about 68,000 A100 GPU-hours in total |

**Run manifest:** [256 Gkeyll runs, archive locations and experimental splits](Gkeyll%20TCV%20run%20splits.json)

### Train / validation / test

**220 / 16 / 16 available runs · 252 total.** The [frozen manifest](Gkeyll%20TCV%20run%20splits.json) assigns 224 / 16 / 16. Four training archives are [unavailable](results/E0/README.md): `00054`, `00111`, `00179`, `00241`. Exclude exactly those four from E5; never replace them, infer availability from arrival order or move a holdout. Keep all available frames, restarts and derived examples from each (κ, |δ|) group together. The original grid has two signs and four powers per group.

| Split | Runs | Shape groups | Use |
| --- | ---: | --- | --- |
| Train | 220 | All 28 training groups: 24 × 8 runs and 4 × 7 | Fit models and normalization statistics. |
| Validation | 16 | (1.2, 0.15) and (1.8, 0.60) | Choose architecture, history, width and checkpoint. |
| Test | 16 | (1.1, 0.30) and (1.7, 0.45) | Score frozen models once. |

Each holdout covers both triangularity signs and every power, but only **two independent shape groups**. Report both separately. If model rankings disagree, cross-validate within training rather than consulting the test set.

### E0 · Ground Truth

**Extract `core`, `extended` and `kinetic` for every training and validation run. No training or new simulations.**

1. **Validate eight training runs first.** Use κ = 1.7 and both signs of δ = 0.60 (`00192`–`00195` and `00220`–`00223`) at all four powers. Expect 1.78 TB of archives and 15–24 GB across the three exports. Check the grid, cadence, diagnostic reconstruction and actual bytes before continuing.
2. **Process the other 228 available runs.** Apply the same extractor to 212 more training runs and all 16 validation runs. Write separate `core`, `extended` and `kinetic` outputs keyed by run ID and physical time. Record units, grids, checksums, missing frames and bytes per class. A late archive requires a new roster decision, not a change to an ongoing comparison.
3. **Freeze the extraction recipe.** Preserve real frame zero and the full 2 µs sequence for [training from startup](#dataset-preparation-for-new-fits). Do not trim or pad archives. Fit normalization on training runs only. Keep the 16 test archives out of E0. Apply the frozen recipe when the test protocol opens.

#### Estimated disk use after extraction

| Export | Train · 220 | Validation · 16 | Combined · 236 |
| --- | ---: | ---: | ---: |
| `core` | 80.0–90.0 GB | 5.8–6.5 GB | 85.8–96.5 GB |
| `extended` | 161.9–181.9 GB | 11.8–13.2 GB | 173.7–195.1 GB |
| `kinetic` at 20 µs | 170.2–191.5 GB | 12.4–13.9 GB | 182.6–205.5 GB |
| `kinetic` at 10 µs | 340.5–383.1 GB | 24.8–27.9 GB | 365.3–410.9 GB |
| **Total at 20 µs** | **412–463 GB** | **30–34 GB** | **442–497 GB** |
| **Total at 10 µs** | **582–655 GB** | **42–48 GB** | **625–703 GB** |

**Use one kinetic row, not both.** The release reports two cadences. Each row spans the two reported radial grid sizes. These are planning estimates, not measured file sizes. Replace them with the eight-run measurements before scaling.

Assume 1.64 ms per run, 820 3D frames and 82 or 164 kinetic frames. Use decimal GB, uncompressed `float32` grids and both species. Budget 16 static geometry arrays per run in `core`. For `extended`, allow the equivalent of 18 extra 3D channels per frame plus 16 integrated `float64` series at 0.02 µs. The diagnostic counts are sizing assumptions. File overhead, scratch space and `full` are excluded.

#### What each archive contains

| Data type | Available quantities | Sampling | Use |
| --- | --- | --- | --- |
| 3D fields | 9 moment diagnostics per species (18 total), including density, flow and directional energy moments, plus electrostatic potential | Every 2 µs, roughly 520–1,055 frames per run | E1–E3: select the eight moments and potential. E9: derive signed heat and particle fluxes. |
| 5D kinetic state | 2 distribution functions (electrons and ions), each with 12 parallel-velocity × 8 magnetic-moment cells per spatial cell, 48 coefficients per phase-space cell | Every 10 or 20 µs, roughly 52–211 frames per run | E4: test how much information the 3D fields discard. |
| Integrated time series | Particle inventory, energy, boundary losses and sources | Every 0.02 µs, roughly 52,000–105,500 samples per run | Check timing, energy balance and turbulence onset. |
| Geometry and controls | Coordinate maps, Jacobians, magnetic geometry, κ, δ and prescribed power | 64 distinct shapes × 4 powers | Encode static inputs once per run, not once per frame. |

The [input deck](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c) specifies 36 × 24 × 16 spatial cells; the paper reports 32 × 24 × 16. The [release notes](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/SCANDATA.md) give both 10 and 20 µs for 5D output. Verify the grid, timestamps and native numeric precision in the first binary files.

#### Reference sizes for raw archives and the nine fields alone

The manifest gives **listed archive bytes**. The training sizes below are **estimates**, assuming 820 frames per run (1.64 ms), one value per spatial cell and nine uncompressed `float32` channels. One frame takes 432–486 KiB. The range reflects the two reported radial grids, not run-duration variability.

| Dataset | Runs | Raw download | Estimated 3D frames | `moment9` payload |
| --- | ---: | ---: | ---: | ---: |
| E0 · Pilot only | 8 | 1.78 TB | 6,560 | 2.9–3.3 GB |
| E1–E2 · First models and E3 evaluation | 32 | 10.08 TB | 26,240 | 11.6–13.1 GB |
| Intermediate inventory · no E5 fit | 64 | 19.43 TB | 52,480 | 23.2–26.1 GB |
| Available from train160 · no E5 fit | 157 | 48.00 TB | 128,740 | 57.0–64.1 GB |
| E5 · train220 | 220 | 67.42 TB | 180,400 | 79.8–89.8 GB |
| Validation | 16 | 4.63 TB | 13,120 | 5.8–6.5 GB |
| Locked test | 16 | 4.83 TB | 13,120 | 5.8–6.5 GB |
| **Available scan including sealed tests** | **252** | **76.87 TB** | **206,640** | **91.4–102.8 GB** |

Training subsets are nested selections from E0, not additional downloads. **E1 including validation** uses 17.4–19.6 GB of selected field values for 48 runs. This is the size of the nine channels alone, not additional storage or total disk I/O. Store frames once and construct overlapping windows at load time. The test and available-scan rows are for later planning only.

For comparison, the final 200 µs across the 252 available runs give **25,200 frames** (11.1–12.5 GB). A reduced E9 export of 10 radial quantities at every 3D timestamp would occupy **264–298 MB**. Neither count represents independent experiments.

#### Reference checks before training

1. **Verify the native moments.** Decode with `postgkyl`. Check units, coordinates and gaps. Reintegrate simultaneous 5D snapshots using the full DG coefficients and mapped velocities, not the reduced `kinetic` averages. Compare all four moments per species with the saved 3D diagnostics. Check `M2 ≈ M2par + M2perp` and agreement of `M0` with `core` density.
2. **Audit the change on train8.** Compute +2 µs persistence for both `moment9` and the original `core` fields on identical eight-frame histories and targets. Fit each representation’s scales on train8. Report per-field MSE, nonpositive densities and inferred temperatures, and the fraction of squared error from the ten largest cell transitions per run. Keep every eligible cell. This is a training-set diagnostic, not the validation scorecard.
3. **Check the physics recovered from cell means.** Compare reconstructed flow and temperatures with `core`, and spectra and signed fluxes with the native-diagnostic reference. Report discrepancies separately from forecast error. Freeze the diagnostic procedure and tolerances on training data before validation. Mark observables that cannot be recovered reliably as inconclusive.

**Gkeyll vs Gkeyll.** There is one run per geometry and power, not independent repeats. Use two non-overlapping windows of the same run. No new simulations are needed.

| Window | Data | Role |
| --- | --- | --- |
| A | Gkeyll, 400 to 200 µs before the end | Earlier reference |
| B | Gkeyll, final 200 µs | Common target |
| C | Model, initialized with the four true frames immediately before B | In E3, predict the same 100 frames as B without resets |

At the outboard midplane, compare the edge, separatrix and SOL at r/a = 0.9, 1.0 and 1.2. Use the authors’ binormal and time averages for profiles and fluxes. Keep the fluctuations for spectra and distributions.

**E0 deliverables:** fill two baseline columns before training. For E1, copy the last true `moment9` frame and measure its error against the next frame 2 µs later (**persistence**). For E3, compare A vs B (**Gkeyll vs Gkeyll**). Use the same validation runs as the models, with normalization fitted on training runs only. Check saturation and drift per observable. Estimate uncertainty using blocks longer than its autocorrelation time. Separate transients and mark under-sampled metrics inconclusive. Freeze scales and tolerances on training runs only, separately for E7.

Hoffmann et al. (section IV) report a **4% median** change in individual fluctuation levels and **12% at the 90th percentile**. Their below-3% change concerns ensemble medians, not individual-run tolerances.

**Use and attribution.** The release specifies scientific, non-commercial use. The authors’ notes also request co-authorship for work using the dataset. Confirm terms with the authors before publication, presentation or derivative release.

## 3. Learn the 3D dynamics

> [!DECISION]
> Train on mean squared error of standardized future `moment9` fields only. Use transport and physical consistency to evaluate models, never as training constraints.

### E1 · First Forecast with Axial-T

**Closed 19 December 2026 · [Axial-T reference](results/E1/closeout.md) · [Frozen configuration](results/E1/reference.json).** Use context 4 and physical batch 4. Train on 32 runs and keep the same 16 validation runs through E3. The selected H=1 fit saw 200,000 next-frame targets in 50,000 updates. The [E2 comparison](results/E2/README.md) found 18.05% lower reset MSE for Axial-T than Local-T.

1. **Encode.** Take four consecutive `moment9` frames from t − 6 µs through t. Project each 2 × 2 × 2 patch (72 values) to 192 channels. Add learned position embeddings, geometry and prescribed power.
2. **Mix.** In each block, share projections across the three spatial axes. At each patch, six causal heads attend over time with rotary embeddings. Use a 192 → 768 → 192 feed-forward layer, pre-normalization and skip connections.
3. **Decode.** Project each latest token to 72 values. Predict all nine fields at t + 2 µs in parallel. Never supply future measurements, source feedback or boundary losses.

#### Next-frame loss scorecard

**Objective: minimize the error on the next saved Gkeyll frame (2 µs ahead).** Require 32 consecutive frames through the forecast origin plus the relevant targets, matching the context scan. Give the model only the last four true frames, predict the next, then reset. Use the same origins for every model. This is a direct field-by-field comparison, independent of the E3 free run.

Standardize each field with its training mean and standard deviation. Report mean squared error (MSE) over cells and forecast origins within each run, then average runs equally. **Next-frame loss** is the equally weighted mean of the nine field MSEs.

[Frozen scorecard](results/E1/closeout.md): **12,144 reset origins in 16 validation runs**. All columns use 32-frame eligibility, with only four observations visible. The [E2 columns](results/E2/fields.csv) use the matched 200k endpoints. Persistence is 0.15843675 for (κ, |δ|) = (1.2, 0.15) and 0.16307650 for (1.8, 0.60). The [E0 reference](results/E0/validation.md) used 12,528 eight-frame origins; do not mix the panels. Keep the same [train32 scales](results/E0/train32-scales.json).

| Standardized MSE at +2 µs | Persistence | Axial-T | FNO-T | Local-T | AFNO-T | FAFT | FAFT zero-shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Electron density · `M0` | 0.02525315 | 0.00172741 | 0.00371786 | 0.00224304 | 0.00203920 | 0.00130758 | 0.00130622 |
| Ion density · `M0` | 0.03772177 | 0.00328699 | 0.00647323 | 0.00400065 | 0.00377309 | 0.00261047 | 0.00262144 |
| Electron parallel momentum density · `M1` | 1.13377342 | 0.10752998 | 0.18520260 | 0.13228374 | 0.11123129 | 0.07275076 | 0.07283572 |
| Ion parallel momentum density · `M1` | 0.10531081 | 0.01274214 | 0.02583002 | 0.01535601 | 0.01588716 | 0.01041898 | 0.01044805 |
| Electron parallel kinetic energy density · `M2par` | 0.01484478 | 0.00114027 | 0.00221818 | 0.00152313 | 0.00132605 | 0.00087623 | 0.00087362 |
| Ion parallel kinetic energy density · `M2par` | 0.03748662 | 0.00330217 | 0.00649375 | 0.00419569 | 0.00386791 | 0.00266343 | 0.00267123 |
| Electron perpendicular kinetic energy density · `M2perp` | 0.02085475 | 0.00140083 | 0.00298567 | 0.00195378 | 0.00162317 | 0.00106235 | 0.00105228 |
| Ion perpendicular kinetic energy density · `M2perp` | 0.03449480 | 0.00304367 | 0.00602844 | 0.00377292 | 0.00350747 | 0.00241378 | 0.00241110 |
| Electrostatic potential | 0.03706953 | 0.00895385 | 0.01075999 | 0.00931507 | 0.00923461 | 0.00802161 | 0.00802932 |
| **Next-frame loss** | **0.16075663** | **0.01590303** | **0.02774553** | **0.01940489** | **0.01694333** | **0.01134724** | **0.01136100** |
| **Loss relative to persistence** | **1.00×** | **0.09893×** | **0.17259×** | **0.12071×** | **0.10540×** | **0.07059×** | **0.07067×** |

**Target:** lower next-frame loss than both copying the last frame (persistence) and Local-T. Divide each model’s loss by persistence loss. A ratio of 0.70× means 30% less squared error, not 30% less RMSE.

Log training and validation next-frame loss at each checkpoint. This table compares H=1 fits. Score the actual E3 checkpoints separately on the same validation origins; do not overwrite the H=1 reference. Report per-field fluctuation correlation, peak GPU memory and examples per second alongside each scorecard. Repeat on locked cases only in E6–E7.

### E2 · Fourier vs Attention

**Closed 20 December 2026 · [Results and decision](results/E2/README.md) · [Frozen checkpoints](results/E2/checkpoints.json).** E2 compared spatial mixers, model sizes and training budgets on train32. It measured next-frame forecasts and four free steps through +8 µs. It did not select a transport model.

The [200k spatial comparison](results/E2/PLAN.md) fixed the inputs, encoder, temporal transformer, decoder, target order and loss. It compared mixers at similar parameter counts and common training-time budgets. A separate Axial-T comparison varied width. All fits used H=1, C=4 and physical B=4.

- **E2a · Local-T.** Restrict each axis to the patch and its immediate neighbors. Axial-T reduced reset MSE by 18.05% versus Local-T. This tests direct long-range connections, not physical nonlocality.
- **E2b · FNO-T.** Project 192 channels to 32, mix 64 retained modes per frame (real DC and one complex matrix per retained conjugate pair), then project back. Never Fourier-transform time.
- **E2c · AFNO-T.** Share a nonlinear spectral network (48 → 192 → 48) across frequencies within each of four channel groups.
- **E2d · [FAFT zero-shift](results/E2d/FAFT.md).** Combine radial attention, Fourier mixing along periodic y and field-aligned attention. Connect closed endpoints at the same y (Δ = 0); keep open lines unconnected. The historical shifted `faft` improved reset by only 0.12% versus `faft-zero` and worsened fourth-step error by 1.02%. Use `faft-zero` going forward.

**Handoff.** All six M/L/XL fits on the [400k](results/E2d/double/README.md) and [1M](results/E2d/big/README.md) schedules selected their final checkpoints. Freeze **FAFT zero-shift XL 1M** as the forecast reference and **L 1M** as the cheaper alternative. Full validation reset MSE: 0.004933 and 0.005408 respectively. E3 tests whether this ranking survives free evolution.

### E3 · Free Run

**[Closed · 22 December 2026](results/E3/README.md).** All 224 warm starts reached 200 µs. Only 13 passed the frozen physical stability checks. No checkpoint qualified for confirmation. Tests remain sealed.

[Task dependencies and parallel work](results/E3/PLAN.md#task-dependencies)

- **[`E3-1-setup`](results/E3/setup.md) · complete** — Verified inputs, tested the replay runner and froze diagnostics, scales, tolerances and selection rules before model evaluation.
- **[`E3-2-free-runs`](results/E3/free-runs.md) · complete** — Reproduced Gkeyll's A vs B baseline. All 224 free trajectories reached 100 steps (200 µs) without numerical stops. Initialized once with the four observed `moment9` frames immediately before B, then used only model predictions, static geometry and prescribed controls. At +10 µs all four dynamic inputs are predictions. Numerical completion alone does not establish physical fidelity.
- **[`E3-2b-paired-restarts`](results/E3/restart-errors.md) · complete** — All eight Gkeyll continuations reached 32 µs. Two unchanged controls and two opposite tiny perturbations per 0.5 MW state. [Restart correlations](results/E3/restart-correlations.md) stayed high. Matched field errors distinguish binormal means from fluctuations. The original A/B windows and E3-2 trajectories are unchanged.
- **[`E3-3-physical-fidelity`](results/E3/README.md) · complete** — [Full scorecards](results/E3/fidelity/) cover the 14 train32 checkpoints. Compare field error, fluctuation correlation, retained RMS, both radial boundaries, small-scale power and signed transport. [Radial turbulence](results/E3/fig11.md) and [shaping contrasts](results/E3/shaping.md) give additional detail for FAFT zero-shift XL 1M.
- **[`E3-4-confirmation`](results/E3/fidelity/selection.json) · closed, no finalists** — All 14 beat persistence but none passed physical stability in every run. No transport ranking, train64 fits, seed comparisons or finalist stress tests. Preserve the [selection rules](results/E3/setup.md#selection) and distinguish the E2 short-forecast reference from a physical simulator.

**Recover physics for evaluation only.** Apply the same diagnostics to the cell-averaged moments in A, B and C. For positive density, with species mass mₛ and elementary charge e, compute:

- Parallel velocity: `u∥ = M1 / M0`.
- Directional temperatures in eV: `T∥ = (mₛ/e) (M2par/M0 − u∥²)`, `T⊥ = (mₛ/2e) M2perp/M0`.
- Scalar temperature: `T = (T∥ + 2T⊥)/3`. Use the same signed drift and [conductive heat flux calculation](results/E0/train8-method.md#observables) for all three windows.

Dividing cell averages is not Gkeyll’s weak DG division. Keep the original Gkeyll diagnostics as a separate E0 cross-check. Report invalid states and affected support; never silently floor a denominator, drop a failed prediction or use a true future field to repair it.

#### Statistical fidelity scorecard

**Gkeyll vs Gkeyll** is E0 A vs B. Model columns are E3 C vs B, with one seed (17). Axial-T M, FNO-T, Local-T and AFNO-T use 200k targets; FAFT zero-shift uses XL 1M. Each cell reports the **median / 90th percentile** absolute discrepancy across the 16 matched runs. A dash shows incomplete support (resolved runs / 16), never a median of the remainder. Nonpositive density at the three sites blocks the physical comparison for that run. [Full panel and both geometry groups](results/E3/fidelity/physics.csv).

[E0 validation · all radii, species, bands, signs and both geometry groups](results/E0/validation.md). Below, each Gkeyll cell gives **edge, separatrix and SOL on separate lines**, in that order. Each line is median / P90. † Under-sampled in at least one pair; ‡ possible drift. The compact table uses electron temperature RMS, electron particle flux, the binormal spectrum and electron density for the correlation, PDF and extreme metrics.

| Metric | Gkeyll vs Gkeyll | Axial-T vs Gkeyll | FNO-T vs Gkeyll | Local-T vs Gkeyll | AFNO-T vs Gkeyll | FAFT zero-shift vs Gkeyll |
| --- | --- | --- | --- | --- | --- | --- |
| Mean electron temperature (eV) | 3.145 / 6.016†‡<br>3.508 / 7.027†‡<br>2.26 / 7.486†‡ | — (14/16)<br>— (14/16)<br>— (14/16) | 47.84 / 120.8†‡<br>28.71 / 55.06†‡<br>17.55 / 24.07†‡ | — (7/16)<br>— (7/16)<br>— (7/16) | 30.27 / 45.15†‡<br>15.95 / 38.51†‡<br>18.92 / 35.82†‡ | 3.052 / 10.42†‡<br>5.789 / 11.03†‡<br>2.695 / 6.815†‡ |
| Mean ion temperature (eV) | 1.517 / 6.337†‡<br>2.171 / 7.099†‡<br>2.044 / 6.973†‡ | — (14/16)<br>— (14/16)<br>— (14/16) | 27.81 / 56.67†‡<br>29.52 / 67.43†‡<br>14.51 / 31.77†‡ | — (7/16)<br>— (7/16)<br>— (7/16) | 23.79 / 50.74†‡<br>22.25 / 37.05†‡<br>20.36 / 40.33†‡ | 4.835 / 9.658†‡<br>5.216 / 15.6†‡<br>7.008 / 35.15†‡ |
| Mean electron density (10¹⁹ m⁻³) | 0.04649 / 0.1081†‡<br>0.01227 / 0.04138‡<br>0.009423 / 0.01995†‡ | — (14/16)<br>— (14/16)<br>— (14/16) | 0.1426 / 0.7015†‡<br>0.08335 / 0.4213†‡<br>0.07137 / 0.1003†‡ | — (7/16)<br>— (7/16)<br>— (7/16) | 0.1739 / 0.4166†‡<br>0.2184 / 0.4993†‡<br>0.05834 / 0.1494†‡ | 0.05147 / 0.1834†‡<br>0.0344 / 0.06832†‡<br>0.03577 / 0.05834†‡ |
| Temperature fluctuation RMS (eV) | 0.6448 / 1.413†‡<br>1.237 / 3.881‡<br>1.345 / 4.755‡ | — (14/16)<br>— (14/16)<br>— (14/16) | 22.28 / 173.2†‡<br>8.819 / 57.13†‡<br>2.568 / 20.45†‡ | — (7/16)<br>— (7/16)<br>— (7/16) | 6.036 / 12.43‡<br>8.562 / 15.22‡<br>4.961 / 16.51†‡ | 0.7454 / 1.816†‡<br>1.553 / 4.087‡<br>1.313 / 2.159‡ |
| Density fluctuation RMS (10¹⁹ m⁻³) | 0.02257 / 0.05758‡<br>0.01082 / 0.03605‡<br>0.009254 / 0.01786‡ | — (14/16)<br>— (14/16)<br>— (14/16) | 0.1092 / 0.6484†‡<br>0.1402 / 0.3029‡<br>0.007035 / 0.02543†‡ | — (7/16)<br>— (7/16)<br>— (7/16) | 0.08843 / 0.1525‡<br>0.09928 / 0.2602†‡<br>0.03864 / 0.09826†‡ | 0.01852 / 0.04347‡<br>0.02259 / 0.04968‡<br>0.01307 / 0.02215‡ |
| Electron conductive heat flux (MW/m²) | 0.00295 / 0.009986‡<br>0.002288 / 0.005042‡<br>0.001537 / 0.004947‡ | — (14/16)<br>— (14/16)<br>— (14/16) | 0.0241 / 0.03603†‡<br>0.0158 / 0.01802‡<br>0.002377 / 0.006406†‡ | — (7/16)<br>— (7/16)<br>— (7/16) | 0.01462 / 0.03675‡<br>0.01466 / 0.01798‡<br>0.004144 / 0.008549†‡ | 0.00333 / 0.01173‡<br>0.004504 / 0.008018‡<br>0.001273 / 0.002703‡ |
| Ion conductive heat flux (MW/m²) | 0.001366 / 0.004093‡<br>0.000415 / 0.001423‡<br>0.0004848 / 0.001403‡ | — (14/16)<br>— (14/16)<br>— (14/16) | 0.006078 / 0.02356‡<br>0.001368 / 0.005692‡<br>0.001254 / 0.002972†‡ | — (7/16)<br>— (7/16)<br>— (7/16) | 0.004504 / 0.02205‡<br>0.002034 / 0.005319‡<br>0.00118 / 0.003718†‡ | 0.001316 / 0.00538‡<br>0.001071 / 0.00183‡<br>0.0007059 / 0.002425‡ |
| Particle flux (10²² m⁻² s⁻¹) | 0.01271 / 0.03617‡<br>0.01194 / 0.02467‡<br>0.01088 / 0.02126‡ | — (14/16)<br>— (14/16)<br>— (14/16) | 0.07993 / 0.1569†‡<br>0.07455 / 0.0947†‡<br>0.01592 / 0.04232†‡ | — (7/16)<br>— (7/16)<br>— (7/16) | 0.08999 / 0.1679†‡<br>0.06682 / 0.1077†‡<br>0.02948 / 0.06172†‡ | 0.00716 / 0.03547‡<br>0.02307 / 0.04386‡<br>0.01165 / 0.01685‡ |
| Turbulence energy spectrum (J/m³ per bin) | 0.006363 / 0.01296‡<br>0.004148 / 0.008753‡<br>0.0008947 / 0.001792†‡ | — (14/16)<br>— (14/16)<br>— (14/16) | 0.01854 / 0.03228†‡<br>0.01661 / 0.0221†‡<br>0.002445 / 0.004121†‡ | — (7/16)<br>— (7/16)<br>— (7/16) | 0.01671 / 0.02839†‡<br>0.01311 / 0.01831†‡<br>0.002998 / 0.004154†‡ | 0.006156 / 0.01029‡<br>0.006266 / 0.01085‡<br>0.001105 / 0.002083†‡ |
| Temporal correlation scale (µs) | 0.06804 / 0.1723‡<br>0.1359 / 0.3061‡<br>0.7084 / 1.972‡ | — (14/16)<br>— (14/16)<br>— (14/16) | 7.279 / 41.53†‡<br>6.847 / 39.94‡<br>13.92 / 34.06†‡ | — (7/16)<br>— (7/16)<br>— (7/16) | 2.153 / 34.81‡<br>9.301 / 22.74†‡<br>13.94 / 34.31†‡ | 0.06953 / 0.1675‡<br>0.2076 / 0.4692‡<br>1.772 / 4.586‡ |
| Spatial correlation length (mm) | 0.8404 / 1.425‡<br>0.4724 / 0.9152‡<br>1.097 / 2.587‡ | — (1/16)<br>— (4/16)<br>— (2/16) | — (9/16)<br>— (9/16)<br>— (12/16) | — (4/16)<br>— (4/16)<br>— (6/16) | — (8/16)<br>— (10/16)<br>— (8/16) | 0.5636 / 1.543‡<br>0.2844 / 0.9002‡<br>1.577 / 4.26‡ |
| Fluctuation PDF distance (10¹⁹ m⁻³) | 0.02127 / 0.04776‡<br>0.01477 / 0.03098‡<br>0.008994 / 0.01536‡ | — (14/16)<br>— (14/16)<br>— (14/16) | 0.0991 / 0.5092†‡<br>0.1175 / 0.2717‡<br>0.01627 / 0.02478†‡ | — (7/16)<br>— (7/16)<br>— (7/16) | 0.07566 / 0.1552‡<br>0.07694 / 0.1852†‡<br>0.04244 / 0.07823†‡ | 0.02261 / 0.03669‡<br>0.01853 / 0.03972‡<br>0.01208 / 0.01783‡ |
| Extreme-event frequency (percentage points) | 0.2391 / 0.837†‡<br>0.3152 / 0.6848†‡<br>0.3913 / 1.283†‡ | — (14/16)<br>— (14/16)<br>— (14/16) | 0.4239 / 33.5†‡<br>0.5978 / 16.07†‡<br>0.8804 / 1.576†‡ | — (7/16)<br>— (7/16)<br>— (7/16) | 0.2283 / 3.467†‡<br>0.6413 / 6.587†‡<br>1.185 / 6.283†‡ | 0.1196 / 0.7609†‡<br>0.2283 / 0.6848†‡<br>0.5217 / 1.457†‡ |

Preserve the sign of mean fluxes. Break out species, profile gradients, spatial and temporal spectral bands, and distribution tails where applicable. Label each checkpoint by size, training budget and seed. Report the full panel separately; the compact FAFT column is the zero-shift XL 1M reference, not a pooled result.

Use absolute differences for scalars, mean absolute differences across profile or spectral bins, and Wasserstein distance for distributions. Report the median and 90th percentile across matched runs. For each metric, divide the median C vs B discrepancy by the median A vs B discrepancy. **1× means the typical error matches Gkeyll’s own window-to-window variability.** It is a reference, not a lower bound. For near-zero fluxes, use a fixed training scale. If reference variability is near zero, report absolute error against the E0 tolerance instead of a ratio.

**Future scorecards:** add the [ion-temperature hole test](#ion-temperature-hole-test) alongside stability, fluctuation power and signed transport. This does not change the frozen E3 results or eligibility rules.

**Conditional stress test (not triggered):** extend finalists to 500 µs and 1 ms where the record permits. Compare matched subwindows for drift in profiles, fluxes and particle and energy balances. The separate E3B startup study is not a confirmation run.

### E3B · Shaping trends

**[Complete · 48/48 reached their endpoints; 0/48 met the whole-grid physical limits](results/E3B/README.md).** Cold starts lost edge turbulence. A 6 µs bootstrap largely restored edge fluctuation amplitude, not reliable shaping or transport fidelity. [Startup and validity](results/E3B/edge.png) · [Shape pairs](results/E3B/pairs.png).

**Can FAFT develop the right turbulence and radial profiles on unseen shapes without inheriting a turbulent state?** The [E3 warm-start comparison](results/E3/shaping.md) already shows shaping differences in the four input frames. [E3B](results/E3B/PLAN.md) tests how much Gkeyll startup is needed. Use frozen FAFT zero-shift XL 1M on all 16 validation runs, without retraining or opening the test set.

| Initialization | Four `moment9` inputs (nominal µs) | First prediction |
| --- | --- | ---: |
| Cold start | 0, 0, 0, 0 — repeat the archived initial state | 2 µs |
| Short bootstrap | 0, 2, 4, 6 | 8 µs |
| Longer bootstrap | 94, 96, 98, 100 | 102 µs |

Run all 48 trajectories freely to 1 ms, then to 2 ms where the archive permits. Track turbulence onset, saturation and failures. Compare matched 200 µs windows at the same simulation age, ending just before the κ = 1.2 runs change solver revision at 1 ms. At the outboard midplane, measure mean density and temperature profiles, fluctuation amplitudes, density and turbulent flux skewness, and signed particle and heat transport.

**Test the change, not just the profiles.** Compare positive minus negative triangularity at fixed elongation, |δ| and heating power. For all eight pairs, assess direction and magnitude against Gkeyll, its window-to-window variability, repeating the four inputs and predicting no shape effect. Report both geometry groups separately. Distinguish cold-start success from bootstrap-only skill and count initialization cost in E8. [Full design and interpretation](results/E3B/PLAN.md).

## 4. Find the smallest useful state

### E4 · Autoregressive higher moments

**[E4-B · moment13](results/E4/PLAN.md).** Do four additional third-order moments improve the common nine-field forecast and free-run physics? Compare one new FAFT zero-shift XL 400k fit against the completed [XL 400k moment9 control](results/E2d/double/README.md). Keep four frames, physical batch four, H=1 and seed 17. Use the same train32 and validation16 runs and every matched 3D origin. No kinetic snapshot restriction.

| State | Four-frame input | Next-frame prediction and feedback |
| --- | --- | --- |
| Control | `moment9` plus fixed geometry and controls | Nine fields |
| B · Higher moments | Same plus electron and ion `M3par` and `M3perp` at **each** frame | All 13 fields, including all four M3 channels |

For B replace 9 by 13 in both the channel sum and normalization of the historical H=1 MSE objective. Fit the four extra scales on train32 only. Select by full validation reset MSE on the **original nine fields**, and compare actual endpoints separately. Report auxiliary M3 errors separately. Never supply future moments, distributions, fluxes or solver corrections. This tests the joint effect of extra inputs, targets and feedback, not initialization alone.

**E4-A retired.** [E1 already compared context lengths](results/E1/context-scan.md). Four frames remain fixed. **E4-C parked.** No distribution inputs or additional runs. If resumed, compare a reduced electron/ion velocity snapshot at initialization on simultaneous 3D/5D origins with matched controls. A null result would apply to cell averages, not all 48 native DG coefficients.

### E4b · Learning from frame zero

**[Startup data engineering](results/E4b/PLAN.md).** Compare one new nine-field FAFT zero-shift XL 400k fit to the original XL 400k. Keep the 32 training simulations, four input slots, physical batch four and one-step objective. Admit every target starting at frame 1. Fill only missing pre-start history with zeros **after normalization**. The first three histories are `[0,0,0,I]`, `[0,0,I,G₁]` and `[0,I,G₁,G₂]`. From target 4 onward use four actual frames. This restores 992 training targets previously excluded by the 32-frame eligibility rule. Keep the original short-forecast score support.

At evaluation, both models start from `[0,0,0,I]` and feed back predictions only. Compare the [E3 shaping statistics](results/E3/shaping.md) at matched simulation ages and on the original final windows, with a separate warm-start control. This is independent of E4-B (`moment13`).

**Closed 23 December 2026.** [Results](results/E4b/README.md) · [Per-case comparison](results/E4b/cases.png). The startup-trained model recovered at least half the archived separatrix turbulent particle flux in 10/16 runs at 800–998 µs and 8/16 in the final window, versus 0/16 for the original at both times. Neither cold model passed the whole-grid checks. The half-flux comparison is descriptive, not a selection rule.

**Adopt the [dataset preparation](#dataset-preparation-for-new-fits), not a claim of physical validity.** At 800–998 µs, median separatrix density RMS reached 27.01% versus 27.73% in Gkeyll and 5.77% for the original fit. Reset MSE rose 1.25%. Cold-start transport remained unreliable, especially at positive triangularity, and nonpositive densities increased. This comparison tested early transient coverage and padding together.

#### Kinetic compression (parked with E4-C)

Only reconsider if a future C comparison consistently improves on both matched alternatives.

A velocity-space transformer compresses the two local `kinetic` distributions into 4, 8, 16, 32, 64 or 128 latent channels at initialization. At every step, the same causal temporal transformer predicts the next latent channels alongside the nine fields. Feed both back. Train only on future field error.

Give a control model the same latent capacity initialized from 3D fields alone. A gain over this control isolates the value of kinetic information from the benefit of extra memory.

**Deliverable:** prediction error, memory and GPU-hours versus latent width. Keep the smallest representation that retains the kinetic gain. A latent model that outputs only 3D fields is not a 5D solver replacement.

### E5 · Model size versus training duration

**[Plan](results/E5/PLAN.md) · [eight-H100 benchmark passed](results/E5/README.md) · [train220 verified](results/E0/train220.md).** On the same [220 training](e1/forecast/e5_panel.py) and 16 validation runs, does doubling training duration or widening FAFT yield more useful physics per GPU-hour? Three independent scratch fits only. No dataset ladder, train64 calibration or M/L sweep.

| FAFT zero-shift | Parameters | Sampled targets | AdamW updates | Approx. passes |
|---|---:|---:|---:|---:|
| XL · anchor | 28,049,704 | 1.6M | 400k | 8.9 |
| XL · duration | 28,049,704 | 3.2M | 800k | 17.7 |
| XXL · capacity | 95,958,088 | 1.6M | 400k | 8.9 |

Use the [frame-1 sampler](#dataset-preparation-for-new-fits), train220-only scales, seed 17, four frames, physical batch four and H=1. Keep the 36 × 24 × 16 grid and 2 µs cadence. Match draws through the common budget. Give each fit a complete 2% warmup and cosine schedule; the XL long run’s midpoint is not the short run. Divide sampled targets by **180,783** eligible targets (181,003 real frames minus 220 initial states). All 660 padded targets must appear in the full-budget draw streams.

**Execution:** use [one eight-GPU H100 SXM node](results/E5/PLAN.md#one-eight-gpu-node) with three independent distributed jobs: GPUs 0–1 for XL 1.6M, 2–3 for XL 3.2M, 4–7 for XXL 1.6M. Split each global draw of four across ranks (2, 2 and 1 targets per rank respectively); average gradients only within a fit. No change to learning rate, update count or scoring. The disposable train32 probe verified numerical parity, same-layout recovery and concurrent throughput. Repeat a bounded preflight on the actual train220 data path. Budget the whole node through the last verified completion, including idle GPUs. Require explicit budget approval before either a benchmark or production.

**Evaluation:** retain the matched short forecasts, E3 warm continuations and physical checks. Report [E4b cold starts](results/E4b/PLAN.md#matched-evaluation) at 800–998 µs and in each run’s last 100 frames. Compare the [positive/negative triangularity split](results/E4b/triangularity.png), sustained separatrix flux and failures per run. Require the [ion-temperature hole test](#ion-temperature-hole-test) on **every fit**, separately for warm, common-age cold and final-window cold forecasts. No physical diagnostic enters the loss.

**Decision:** compare both changes to the anchor on forecast error, useful horizon, transport, hole recovery and physical validity against measured GPU-hours. These are not equal-compute trials. Report the actual endpoints and the minimum full validation reset checkpoints separately. Freeze evaluation code and thresholds before validation scoring, and freeze the candidate before opening either test panel.

#### Ion-temperature hole test

**Does the model reproduce the dip just inside the separatrix and the recovery outside it, without inventing a dip elsewhere?** [Figure 2 of our report](results/E3/report/FAFT-TCV.pdf#page=2) motivated this test. Hoffmann et al. discuss [hot eddies](https://arxiv.org/pdf/2510.11874v2#page=10) and [trapped ions and recycling](https://arxiv.org/pdf/2605.01117v3#page=11). Matching the profile does not identify the mechanism. Use this test for evaluation only, not as a loss or a substitute for the [E3 physical checks](results/E3/setup.md#selection).

**Measure the same radii in every run.** Reproduce the [one-page hole report](results/E3/hole/ion-temperature-hole.pdf) in the warm comparison: earlier Gkeyll A, final Gkeyll B, aligned 200 µs free forecast C and baseline I repeating the four input frames 25 times. For cold runs use the [same two E5 windows](results/E5/PLAN.md#physics-scorecard--every-fit-all-16-validation-runs) with their own A/B pair and continuous forecast C. Hold only the real initial frame for I. Repeating an input adds no independent samples. Reconstruct ion temperatures from each window’s own moments before averaging over 100 frames and 24 binormal cells with the [Figure 2 weights](results/E3/fig11.md#what-the-plots-measure). At the outboard midplane (`z = 8`, zero-based), define two signed differences in eV:

| Observable | Fixed radial cells | Positive means |
| --- | --- | --- |
| Inner drop `D = Ti[5] − Ti[10]` | −2.17 cm to −0.50 cm | Temperature falls approaching the separatrix. |
| Outer recovery `H = Ti[15] − Ti[10]` | −0.50 cm to +1.17 cm | Temperature rises into the SOL. |

Never move the cells to fit a model’s extrema. Report `H∥` and `H⊥` at the same two cells and check `H = (H∥ + 2H⊥)/3`. A correct total can hide compensating directional errors.

**Classify each run.** For B and C separately, apply the [E0 block check](e0/floor.py) to the per-frame binormal means of each radial difference using five 40 µs blocks. A sign is unresolved if under-sampled, drifting or within two block standard errors of zero. Two resolved positive signs (`D > 0` and `H > 0`) mean a hole is present; either resolved negative sign means absent. Otherwise mark inconclusive. Compare C against B and count hits, misses, false positives, correct absences and inconclusive cases. Report numerical stops, incomplete windows and nonpositive ion density at any required cell separately as missing support. Never clip, shift windows or drop runs.

**Classify each model.** Report signed `D`, `H`, `H∥` and `H⊥` per run and the median and P90 absolute errors against B for C, I and A. For each observable, give two labels:

- **Better than / tied with / worse than input repetition:** compare the median absolute error of C with that of I. This tests whether forecasting adds skill beyond preserving the initial profile.
- **Within / above Gkeyll variability:** is C’s median absolute error at most A’s? Adjacent-window variation is a reference, not a noise floor.

Keep finite estimates with uncertainty flags. With missing support, report coverage instead of a partial aggregate. Show all 16 validation runs, both geometry groups and matched ±δ pairs at every power. At κ = 1.8, δ = +0.60, show both 1 MW (`00254`, drifting +13.1 eV rebound) and 0.1 MW (`00252`, resolved +7.9 eV rebound) with the five time blocks. These historical values refer to the final Gkeyll window, not the common-age window. Never classify a model from the examples alone. [Evaluator](e1/freerun/hole.py).

### E5 follow-up · Shorter XXL schedule

[One new fit](results/E5/short/README.md) at 1M sampled targets (250k updates, 5k warmup) on two H100 SXMs. Keep batch four, seed 17, native one-step MSE and the train220 controls. Compare with XXL 1.6M at matched exposure and at termination. This is separate from the original three-fit comparison. Diagnose candidate losses retrospectively on the original XXL 1.6M run; do not introduce them in the shorter fit.

### E5 follow-up · Training loss

**[Closed](results/E5/norms/README.md).** Scale with relative L2. At XXL 1.6M it reduced +8 µs MSE by 25.3% and passed the warm screen (16/16 stable, 21/21 power checks). Keep the archived MSE fit as the cold transport benchmark: it recovered at least half the final separatrix flux in 16/16 cases versus 9/16 for relative L2. Neither beat a zero triangularity effect on median contrast error. Keep cold transport, shaping and physical checks unchanged. Revisit the loss only if scale-up falls short. E7 still requires independent pre-registration.

### E5 follow-up · XL relative L2 at matched updates

[Two XL fits](results/E5/batch/README.md) with the same six blocks, four input frames, startup rules, seed 17 and relative L2 objective C. Compare physical B4 at 1.6M targets with B8 at 3.2M. Each gets 400,000 AdamW updates; multiply B8's learning-rate schedule by √2. Form each B8 batch from two consecutive B4 draws before a single optimizer step. Use four H100 SXMs per fit on one eight-GPU host. Evaluate both with the original MSE metrics and terminal cold and warm physics. This changes batch, exposure and LR together, not depth.

**Closed 26 December 2026.** [Batch comparison](results/E5/batch/README.md) · [Terminal physics](results/E5/batch/physics/README.md). B8 reduced +8 µs MSE by 18.5% at 400k updates, using 48% more optimizer time. At 1.6M examples it had 32.1% higher +8 µs MSE. B4 passed warm stability in 7/16 cases and B8 in 0/16. They reversed cold final flux in 7/16 and 8/16 cases respectively. Neither qualified. Do not interpret the joint batch, LR and exposure comparison as an isolated batch effect.

## 5. Test generalization

### E6 · New Shapes

Apply the frozen E1, E3, [cold-start](results/E4b/PLAN.md#matched-evaluation) and [ion-temperature hole](#ion-temperature-hole-test) tests to all 16 unseen-geometry runs. Report each shape group, power and triangularity sign. Separate seed variability from physical variability. Frames are not independent runs.

### E7 · Power Jump

Keep the independent `power_challenge_role` assignments. Of 156 nominal training runs below 5 MW, 154 are available (`00054`, `00241` missing). Confirm the roster at pre-registration. Train from scratch and select on the unchanged 16 at 1 MW. Independently pre-register the [startup policy](#dataset-preparation-for-new-fits) on that lower-power split before comparing models. E4b included 5 MW, so do not import its model, scales, thresholds or results to choose E7 settings. Apply the frozen short-forecast, warm and cold tests to 16 runs at 5 MW. Report 12 familiar shapes and four new ones separately.

Keep all 68 unused assignments excluded from E7 (66 available; `00111` and `00179` missing). No 5 MW data or choices from the all-power experiment enter fitting, normalization, tuning or reference calibration. Open E6 and E7 only after both protocols are frozen.

## 6. Measure the speedup

### E8 · The 100× Test

**Can we generate the same duration of 3D turbulence at 1% of the compute?** Require both one-step accuracy and long-run statistical fidelity on the held-out cases. Otherwise report throughput only.

Match hardware, duration, resolution, output cadence and fields. Report elapsed time and GPU-hours separately. The campaign mean of 266 A100 GPU-hours suggests a target of 2.66 GPU-hours. Use matched runs for the actual ratio.

| Measurement | Include |
| --- | --- |
| Warm start | Load a turbulent state, encode, roll forward, decode and write diagnostics. |
| Cold start | Start from the same initial conditions. Give the network `[0,0,0,I]`. Count initialization and all spin-up. Report any solver-assisted history generation separately and include its cost. |
| Break-even | Divide preprocessing and training cost by savings per new run. |

Only the cold start establishes end-to-end speedup. If Gkeyll supplies the first 800 µs of a 1 ms run, the maximum is 1.25× at uniform solver cost.

## 7. Future work: what did the model learn?

**Can we turn a learned dependency into a transport rule?** This is a separate project. A transport closure predicts averaged turbulent fluxes from averaged profiles. First check that the runs cover many post-saturation fluctuations while the profiles still evolve. A working closure must keep profiles and balances accurate inside a reduced solver without resets.

### E9 · How local is transport?

Start with the eight E0 pilot runs and the signed radial heat and particle fluxes in `extended`. Compare seven views with the same causal transformer. Predict average flux over the next 10, 20 and 50 µs directly. These targets never enter E1–E8.

| View | Information at forecast time |
| --- | --- |
| A · Local gradients | Local temperature, density and radial gradients |
| B · Radial context | A plus temperature and density profiles across radii |
| C · Memory | A plus local history |
| D · Turbulence | A plus local fluctuation amplitudes |
| E · Anisotropy and shear | A plus directional temperatures and flow shear |
| F · Combined | A + C + D + E, with and without B |
| G · Full 3D | `moment9` and its history |

Match geometry, prescribed power, origins and budget across comparisons, but withhold power, source rates and feedback from the inputs. Add them back as a control. Sweep radial context from local gradients to several measured correlation lengths at each horizon. Use only present and past data. Score the same reversals and bursts.

**Compare F with and without distant measurements.** If their advantage disappears, missing local variables may explain the apparent nonlocality. If it persists, identify the radii and delays that matter. Wider context alone cannot prove a nonlocal closure: even local diffusion couples distant radii over time.

**[E9 pilot results](results/E9/README.md):** on 16 validation simulations, adding local fluctuation amplitudes to density, temperature and their gradients cut MSE for the next 20 µs of separatrix turbulent ion particle flux by 9.5% for the transformer and 5.1% for ridge. History and distant rings did not help consistently. Outer fluctuation amplitudes correlated more with earlier than later separatrix flux at six pilot-selected delays. Warm FAFT XL reproduced the average time ordering, not necessarily the events. This is a late-window pilot, not a closed solver or causal test.

**[Outward forecast test](results/E9/outward/README.md):** across the six frozen radius–delay pairs, adding separatrix fluctuation amplitudes to the outer ring’s local history cut MSE by 6.2% for ridge and 12.6% for a small transformer. Adding signed turbulent ion flux afterward gave only 0.2–0.4%, with no consistent within-run benefit. Far-SOL skill remained weak.

### E10 · Extract a rule

**E10-C8 · Reverse-engineer the eight-frame FAFT XL.** [Weights and physics](results/E10/c8/README.md) → [temporal heads](results/E10/c8/heads/README.md) → [B2.H11 two-token rule](results/E10/c8/stencil/README.md) → [E10-C8-V · interpret the value vector](results/E10/c8/values/README.md) → [E10-C8-P · phase dynamics](results/E10/c8/phase/README.md) → [E10-C8-D · diamagnetic drift](results/E10/c8/diamagnetic/README.md). These are frozen-model probes of the startup-reweighted C8 B8 relative-L2 checkpoint, distinct from the transport-channel and surface studies below.

**Pressure-rule follow-up:** [E10-C8-T · theory](results/E10/c8/theory/README.md) · [E10-C8-I · identify temporal contributions](results/E10/c8/identification/README.md) · [E10-C8-R · replicate on train220 density](results/E10/c8/replication/README.md). Half the electron pressure drift improves whole-grid phase vs E×B in 212/212 non-calibration runs, but only 53/212 on open surfaces. The tested drift-wave limits do not derive ½. The signed ion proxy better predicts changes on closed surfaces in 193/212. No new solver runs, training or sealed cases.

**Pressure controls:** [E10-C8-B · transfer under the parallel-boundary change](results/E10/c8/boundary/README.md) failed on the six E10-SEP-B branches. Mode 5 flips from benefit to loss in both shapes; 3 and 4 remain positive. [E10-C8-X0](results/E10/c8/x0/README.md) verified eight native ±5% pressure-gradient perturbations at the same two origins. Charge inputs changed at roundoff. [E10-C8-X1](results/E10/c8/x1/README.md) verified all eight native initializations and advanced each to +2 µs. Zero separation beats the corresponding fixed pressure rule in all four signed pairs. The electron rule passes the weaker pooled direction test on both shapes; the ion rule does not. This tests immediate response, not steady-state propagation.

**[E10-C8-X2 · Delayed pressure response](results/E10/c8/x2/README.md) — C8 paused 28 December.** Electron edits and controls share seven intervals through +14 µs. Adding the pressure term helped in two intervals for negative triangularity and one for positive, never both at once. Ion edits passed initialization only. The [planned](results/E10/c8/x2/PLAN.md) +18…32 µs test remains unresolved. All dedicated X2 resources were released.

Hoffmann et al. report negative effective ion heat diffusivity at the separatrix in 77% of runs and opposing parallel and perpendicular contributions in 99%. This concerns conductive heat flux, not net energy flow. Can anisotropy or shear predict the cancellation 20 µs ahead at matched gradients?

Inspect spectral weights and attention heads for candidate scales. Perturb one input, radius, lag or mode at a time and compare the response with matched random perturbations. Keep effects that recur across seeds and architectures. Test how much predictive skill a threshold, memory timescale or spatial response curve retains.

**Exploratory results:** [Axial-T electric drift](results/E10/README.md) · [FAFT XL 400k ion heat](results/E10/xl/README.md). At the separatrix, a local displacement estimate using the ratio of ion temperature-anisotropy and density gradients plus the turbulent ion particle flux described the opposing heat contributions with 9.2% normalized error in the same 20 µs block. It did not beat persistence in the next block. Neither the sign of the net heat nor a causal closure follows. Test independent seeds, architectures and matched gradient interventions before adopting a rule.

**[Alignment follow-up](results/E10/alignment/README.md):** over the 48 cached runs, weighted binormal modes 1–2 account for most of the mean positive-minus-negative triangularity difference in separatrix turbulent ion flux. Modes 3–5 account for more of the temporal variation in density–velocity correlation. Adding density–potential cross-spectra improved +2 µs correlation forecasts, not the next 20 µs mean. Replicate on fresh geometry groups and matched simulation ages before using this scale separation.

**[Negative triangularity and transport channels](results/E10/channels/README.md):** on the 92 additional pairs at matched ages, the standard separatrix sample gave higher signed ion particle and thermal fluxes together for negative triangularity in all 92. In the 12 pairs with adjacent rings cached, both contrasts reversed across the midplane over the final 400 µs. The grad-B contribution is strongly position dependent. Do not infer net particle exhaust, heat loss or global confinement from one ring. The low-mode contrast in turbulent ion flux replicated (84/92).

**[Poloidal pilot](results/E10/surface/README.md):** in 12 matched pairs with full fields, negative triangularity had higher shell-integrated turbulent ion transport in 11/12 pairs just inside the last closed surface and 11/12 just outside. The low band contributed 28% and 52% of the respective mean differences; modes 3–5 contributed 82% and 50%. [Radial crossover](results/E10/surface/radial.png). Single invalid cells dominate some thermal estimates. No energy-balance claim.

**[E10-SEP · Triangularity and the separatrix scale crossover](results/E10/sep/README.md).** [Radial crossover replicated](results/E10/replication/README.md) → [physical scale and boundary tests](results/E10/sep/PLAN.md) → [native potential check](results/E10/sep/TRACE.md) → [even–odd prediction](results/E10/sep/PARITY.md). For 104 additional matched pairs the mean NT − PT turbulent ion rate difference was larger in modes 3–5 at all eleven sampled closed radii and in modes 1–2 at all 23 sampled open radii. The same regional ordering held in 93/104 pairs, 102/116 pooled. Both time halves, normalization by each shell’s dV/dx and a spectral y derivative preserved the mean crossover. Only 5/104 pairs reproduced all 34 signs individually. The regional result also holds in 108/116 pairs for a 20 mm two-point measurement. The deck connects the two parallel ends with approximately half the shift implied by the coordinate map. The predicted preference for even windings in modes 3–5 was positive and larger on closed lines in 232/232 simulations, measured away from the ends. That is not a test of what causes the NT − PT difference. [Challenge the connection](results/E10/sep/CONTROL.md), sector width and resolution separately.

**[E10-SEP-B · Half-period boundary intervention](results/E10/sep/phase/README.md).** [Fixed plan](results/E10/sep/phase/PLAN.md) · [Methods](e10/PHASE.md). For one matched pair, shift the connection by 12 cells without changing its radial shear. Compare the same native state per shape against two unchanged starts over 32 µs. In the fixed +18–32 µs window the interior winding preference of modes 3 and 5 relative to mode 4 fell beyond repeat variation in potential coherence, density coherence and turbulent ion rate for both shapes. The odd-mode mean coherence preference reversed in both. All three regional crossover measures kept their signs, but their values at the last closed cell changed sign. No steady-state conclusion.

**[E10-SEP-T · Temporal robustness](results/E10/sep/time/README.md).** [Fixed plan](results/E10/sep/time/PLAN.md) · [Methods](e10/TIME.md). All 193 aligned 16 µs and 185 aligned 32 µs starts reproduce the crossover in the 116-pair mean. Only 54.8% and 61.5% of individual pair windows do. Every pair shows at least one hit → miss → hit sequence at 16 µs. The E10-SEP-B pair is unusually consistent (170/185 at 32 µs). Cached fields only.

**[E10-SEP-C · Full-turn connection](results/E10/sep/turn/PLAN.md).** Compare twice the published shift against the four unchanged trajectories at the same two kinetic origins. Test the mean winding preference across modes 3–5 and the regional crossover separately. This changes the shift gradient as well as the phase. It is not a proposed correction or a steady-state test.

### E11 · Try to break the rule

Freeze the predicted sign, delay and range of validity. If E6 or E7 informed the hypothesis, use fresh Gkeyll runs. Fork identical turbulent states and compare against unchanged restarts.

**Missing local state:** vary ion anisotropy at fixed density, flow and thermal energy. **Distant influence:** apply equal-energy pulses at different radii and record adaptive source feedback. The fixed-power scan cannot establish causality.

Repeat across independent states. Reject rules that consistently miss the sign or timing. Check surviving predictions against [TCV discharges #65125 and #65130](https://iopscience.iop.org/article/10.1088/1741-4326/ae4eff/meta) where diagnostics overlap.
