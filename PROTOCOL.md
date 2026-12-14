# Gkeyll: Learning turbulent plasma dynamics with neural operators

Experimental research plan · 14 December 2026

***Can a neural operator accurately approximate the short-term evolution and long-term statistical behavior of a turbulent gyrokinetic plasma, at a fraction of the computational cost?***

## Success criteria

| Result | Test |
| --- | --- |
| **Minimum · Forecast** | On held-out runs, beat both persistence and Local-T on E1’s nine-field next-frame MSE at +2 µs. |
| **Good · Simulate** | On unseen geometries, reproduce transport, spectra and fluctuation distributions within Gkeyll’s measured variability, even after individual eddies diverge. |
| **Excellent · Accelerate** | Pass both tests at **1% of Gkeyll’s end-to-end compute**, including initialization. |

## Shared training objective

**Axial-T, Local-T, FNO-T and AFNO-T minimize the same mean squared error on the nine standardized `core` fields.** Keep the causal temporal transformer design and training schedule fixed. Train each model independently so only the spatial mixer varies in E1–E2.

For each forecast origin, the loss is:

$$\\mathcal{L}\_{H}(\\theta) = \\frac{1}{9HN}\\sum\_{h=1}^{H}\\sum\_{c=1}^{9}\\sum\_{i=1}^{N}\\left(\\frac{\\hat{x}\_{t+h,c,i}(\\theta)-x\_{t+h,c,i}}{\\sigma\_{c}}\\right)^2$$

Here `t` indexes saved frames 2 µs apart, `H` is the number of predicted frames, `N` is the number of spatial cells, and `σc` is field `c`’s standard deviation fitted on training data only. The formula uses predictions and targets in physical units. If both are already standardized, take their MSE directly.

**Train through 1, 4, 16, then 64 steps.** Start each rollout from true history, feed back predictions, and score every predicted frame against Gkeyll. Give each step, field and cell equal weight. Always report the one-step loss separately. Transport statistics and physical consistency are evaluation criteria, not loss terms.

## 1. Architecture at a glance

Start with **Axial-T at fixed resolution**. Each model uses six transformer blocks and about 3.5M weights.

```text
+--> 8 frames x 9 fields (2 us apart)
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
| **AFNO-T** · E2c, optional | Share a nonlinear map across modes within each channel group. | Can the same budget cover more frequencies? |

On a 32 × 24 × 16 grid, Axial-T uses 55,296 attention scores per head per frame versus 2,359,296 for full spatial attention. That is **43× fewer scores**, not a measured speedup.

## Data classes

**Extract three datasets per run. Keep the originals separately.** E0 covers 224 training and 16 validation runs. The 16 test runs stay sealed.

| Class | What we keep | Purpose | Size for 240 runs |
| --- | --- | --- | ---: |
| `core` | Nine 3D fields: density, parallel flow and two directional temperatures per species, plus electrostatic potential. Geometry, prescribed controls and timestamps. | Standard forecast inputs and targets. | 87–98 GB |
| `extended` | Higher velocity moments, radial velocities, particle and heat fluxes, source terms and integrated diagnostics. | Extra inputs for E4, reference measurements for scoring, flux targets for E9. | 177–198 GB |
| `kinetic` | Electron and ion distributions, reduced to one `float32` cell average per species per 5D cell. | Test velocity-space information in E4 and E4b. | 186–418 GB |
| `full` | Original `.gkyl` archives with native discontinuous Galerkin (DG) coefficients and metadata. | Cold storage for verification and re-extraction. Not a fourth training input. | 72.81 TB |

The three exports are additive, not copies of one another. **Budget 1 TB of fast storage** for the estimated 450–714 GB of uncompressed exports. The original archives and temporary extraction space are separate.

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

**Run manifest:** :preview_file{path="Gkeyll TCV run splits.json" title="256 Gkeyll runs, archive locations and experimental splits" contentType="application/json"}

### Train / validation / test

**224 / 16 / 16 runs.** Each shape group contains both signs of triangularity and all four heating powers at a fixed elongation κ and absolute triangularity magnitude. Keep all frames, restarts and derived examples from a group together.

| Split | Runs | Shape groups | Use |
| --- | ---: | --- | --- |
| Train | 224 | 28 remaining groups | Fit models and normalization statistics. |
| Validation | 16 | (1.2, 0.15) and (1.8, 0.60) | Choose architecture, history, width and checkpoint. |
| Test | 16 | (1.1, 0.30) and (1.7, 0.45) | Score frozen models once. |

Each holdout covers both triangularity signs and every power, but only **two independent shape groups**. Report both separately. If model rankings disagree, cross-validate within training rather than consulting the test set.

### E0 · Ground Truth

**Extract `core`, `extended` and `kinetic` for every training and validation run. No training or new simulations.**

1. **Validate eight training runs first.** Use κ = 1.7 and both signs of δ = 0.60 (`00192`–`00195` and `00220`–`00223`) at all four powers. Expect 1.78 TB of archives and 15–24 GB across the three exports. Check the grid, cadence, diagnostic reconstruction and actual bytes before continuing.
2. **Process the remaining 232 runs.** Apply the same extractor to 216 more training runs and all 16 validation runs. Write separate `core`, `extended` and `kinetic` outputs keyed by run ID and physical time. Record units, grids, checksums, missing frames and bytes per class. Inspect `00179` for completeness: its listed size is unusually small. Never silently replace a run.
3. **Freeze the extraction recipe.** Fit normalization on training runs only. Keep the 16 test archives out of E0. Apply the frozen recipe when the test protocol opens.

#### Estimated disk use after extraction

| Export | Train · 224 | Validation · 16 | Combined · 240 |
| --- | ---: | ---: | ---: |
| `core` | 81.4–91.6 GB | 5.8–6.5 GB | 87.2–98.2 GB |
| `extended` | 164.9–185.2 GB | 11.8–13.2 GB | 176.6–198.4 GB |
| `kinetic` at 20 µs | 173.3–195.0 GB | 12.4–13.9 GB | 185.7–208.9 GB |
| `kinetic` at 10 µs | 346.7–390.0 GB | 24.8–27.9 GB | 371.4–417.9 GB |
| **Total at 20 µs** | **420–472 GB** | **30–34 GB** | **450–505 GB** |
| **Total at 10 µs** | **593–667 GB** | **42–48 GB** | **635–714 GB** |

**Use one kinetic row, not both.** The release reports two cadences. Each row spans the two reported radial grid sizes. These are planning estimates, not measured file sizes. Replace them with the eight-run measurements before scaling.

Assume 1.64 ms per run, 820 3D frames and 82 or 164 kinetic frames. Use decimal GB, uncompressed `float32` grids and both species. Budget 16 static geometry arrays per run in `core`. For `extended`, allow the equivalent of 18 extra 3D channels per frame plus 16 integrated `float64` series at 0.02 µs. The diagnostic counts are sizing assumptions. File overhead, scratch space and `full` are excluded.

#### What each archive contains

| Data type | Available quantities | Sampling | Use |
| --- | --- | --- | --- |
| 3D fields | 9 moment diagnostics per species (18 total), including density, flow and directional energy moments, plus electrostatic potential | Every 2 µs, roughly 520–1,055 frames per run | E1–E3: extract 9 scalar fields. E9: derive signed heat and particle fluxes. |
| 5D kinetic state | 2 distribution functions (electrons and ions), each with 12 parallel-velocity × 8 magnetic-moment cells per spatial cell, 48 coefficients per phase-space cell | Every 10 or 20 µs, roughly 52–211 frames per run | E4: test how much information the 3D fields discard. |
| Integrated time series | Particle inventory, energy, boundary losses and sources | Every 0.02 µs, roughly 52,000–105,500 samples per run | Check timing, energy balance and turbulence onset. |
| Geometry and controls | Coordinate maps, Jacobians, magnetic geometry, κ, δ and prescribed power | 64 distinct shapes × 4 powers | Encode static inputs once per run, not once per frame. |

The [input deck](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c) specifies 36 × 24 × 16 spatial cells; the paper reports 32 × 24 × 16. The [release notes](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/SCANDATA.md) give both 10 and 20 µs for 5D output. Verify the grid, timestamps and native numeric precision in the first binary files.

#### Reference sizes for raw archives and the nine fields alone

The manifest gives **listed archive bytes**. The training sizes below are **estimates**, assuming 820 frames per run (1.64 ms), one value per spatial cell and nine uncompressed `float32` channels. One frame takes 432–486 KiB. The range reflects the two reported radial grids, not run-duration variability.

| Dataset | Runs | Raw download | Estimated 3D frames | Nine-field export |
| --- | ---: | ---: | ---: | ---: |
| E0 · Pilot only | 8 | 1.78 TB | 6,560 | 2.9–3.3 GB |
| E1–E2 · First models | 32 | 10.08 TB | 26,240 | 11.6–13.1 GB |
| E3 · Free runs | 64 | 19.43 TB | 52,480 | 23.2–26.1 GB |
| E5 · Intermediate scale | 160 | 48.56 TB | 131,200 | 58.0–65.3 GB |
| Full training split | 224 | 68.18 TB | 183,680 | 81.3–91.4 GB |
| Validation | 16 | 4.63 TB | 13,120 | 5.8–6.5 GB |
| Locked test | 16 | 4.83 TB | 13,120 | 5.8–6.5 GB |
| **Full scan** | **256** | **77.64 TB** | **209,920** | **92.9–104.5 GB** |

Training subsets are nested selections from E0, not additional downloads. **E1 including validation** reads the nine fields for 48 runs (17.4–19.6 GB). Store frames once and construct overlapping windows at load time. This table excludes geometry, `extended` and `kinetic`. The test and full-scan rows are for later planning only.

For comparison, the final 200 µs across all runs give about **25,600 frames** (11.3–12.7 GB). A reduced E9 export of 10 radial quantities at every 3D timestamp would occupy **269–302 MB**. Neither count represents independent experiments.

#### Reference checks before training

Decode with `postgkyl`. Check units, coordinates and gaps. Reconstruct moments from simultaneous 5D snapshots. Verify that the nine-field export reproduces spectra and signed fluxes from `extended`. Flag diagnostics that cannot be recovered from those fields.

**Gkeyll vs Gkeyll.** There is one run per geometry and power, not independent repeats. Use two non-overlapping windows of the same run. No new simulations are needed.

| Window | Data | Role |
| --- | --- | --- |
| A | Gkeyll, 400 to 200 µs before the end | Earlier reference |
| B | Gkeyll, final 200 µs | Common target |
| C | Model, initialized with the eight true frames immediately before B | Predict the same 100 frames as B without resets, starting in E2 |

At the outboard midplane, compare the edge, separatrix and SOL at r/a = 0.9, 1.0 and 1.2. Use the authors’ binormal and time averages for profiles and fluxes. Keep the fluctuations for spectra and distributions.

**E0 deliverables:** fill two baseline columns before training. For E1, copy each last true frame and measure its error against the next frame 2 µs later (**persistence**). For E3, compare A vs B (**Gkeyll vs Gkeyll**). Use the same validation runs as the models, with normalization fitted on training runs only. Check saturation and drift per observable. Estimate uncertainty using blocks longer than its autocorrelation time. Separate transients and mark under-sampled metrics inconclusive. Freeze scales and tolerances on training runs only, separately for E7.

Hoffmann et al. (section IV) report a **4% median** change in individual fluctuation levels and **12% at the 90th percentile**. Their below-3% change concerns ensemble medians, not individual-run tolerances.

**Use and attribution.** The release specifies scientific, non-commercial use. The authors’ notes also request co-authorship for work using the dataset. Confirm terms with the authors before publication, presentation or derivative release.

## 3. Learn the 3D dynamics

> [!DECISION]
> Train on mean squared error of standardized future fields only. Use transport and physical consistency to evaluate models, never as training constraints.

### E1 · First Forecast with Axial-T

Train on 32 runs. Keep the same 16 validation runs through E3. Use the native grid verified in E0.

1. **Encode.** Take eight frames from t − 14 µs through t. Project each 2 × 2 × 2 patch (72 values) to 192 channels. Add learned position embeddings, geometry and prescribed power.
2. **Mix.** In each block, share projections across the three spatial axes. At each patch, six causal heads attend over time with rotary embeddings. Use a 192 → 768 → 192 feed-forward layer, pre-normalization and skip connections.
3. **Decode.** Project each latest token to 72 values. Predict all nine fields at t + 2 µs in parallel. Never supply future measurements, source feedback or boundary losses.

#### Next-frame loss scorecard

**Objective: minimize the error on the next saved Gkeyll frame (2 µs ahead).** At every eligible forecast origin, give the model eight true frames, predict the ninth, then reset to true history. Use the same origins for every model. This is a direct field-by-field comparison, independent of the E3 free run.

Standardize each field with its training mean and standard deviation. Report mean squared error (MSE) over cells and forecast origins within each run, then average runs equally. **Next-frame loss** is the equally weighted mean of the nine field MSEs.

| Standardized MSE at +2 µs | Persistence | Axial-T | FNO-T | Local-T |
| --- | ---: | ---: | ---: | ---: |
| Electron density | TBD | TBD | TBD | TBD |
| Ion density | TBD | TBD | TBD | TBD |
| Electron parallel velocity | TBD | TBD | TBD | TBD |
| Ion parallel velocity | TBD | TBD | TBD | TBD |
| Electron parallel temperature | TBD | TBD | TBD | TBD |
| Ion parallel temperature | TBD | TBD | TBD | TBD |
| Electron perpendicular temperature | TBD | TBD | TBD | TBD |
| Ion perpendicular temperature | TBD | TBD | TBD | TBD |
| Electrostatic potential | TBD | TBD | TBD | TBD |
| **Next-frame loss** | **TBD** | **TBD** | **TBD** | **TBD** |
| **Loss relative to persistence** | **1.00×** | **TBD** | **TBD** | **TBD** |

**Target:** lower next-frame loss than both copying the last frame (persistence) and Local-T. Divide each model’s loss by persistence loss. A ratio of 0.70× means 30% less squared error, not 30% less RMSE.

Log training and validation next-frame loss at each checkpoint, including after multi-step training. Fill this table on validation runs for the same checkpoint used in E3. Report per-field fluctuation correlation, peak GPU memory and examples per second alongside it. Add AFNO-T if E2c runs. Repeat on locked cases only in E6–E7.

### E2 · Fourier vs Attention

Keep the E1 inputs, origins, encoder, temporal transformer, decoder and loss fixed. Compare at matched parameter count, then at equal GPU-hours. Train through 1, 4, 16 and 64 predictions, feeding back the model’s own outputs.

**E2a · Local-T.** Reuse Axial-T and change only its spatial attention mask. On each axis a patch can see itself and one neighbor on either side. Information can still travel farther across six blocks. This tests the value of direct long-range connections, not physical nonlocality.

**E2b · FNO-T.** Replace spatial attention with a 3D Fourier transform on each frame. Project 192 channels to 32 before the transform, apply a distinct learned complex matrix to each of 64 retained modes, transform back and project to 192 channels. Inspect small-eddy spectra and errors near radial boundaries. Never Fourier-transform time.

**E2c · AFNO-T (optional).** Run this second round if FNO-T is competitive but retaining more modes makes it too expensive or it loses fine structure. Split the 192 channels into four groups. Within each group, apply the same nonlinear spectral network (48 → 192 → 48) at every frequency.

**:comment-start{id=c5c6fb5b-8047-4646-9ceb-1971072c0c4e}Two tests.** Repeat E1’s one-step test for every model. Then seed once and run freely. At 2, 4, 8, 16, 32, 64 and 128 µs, record field error and the correlation of fluctuations after subtracting mean profiles. Compare the first lead below 0.5 correlation with Gkeyll’s own decorrelation time. At 32 µs the entire input history is already model-generated.:comment-end{id=c5c6fb5b-8047-4646-9ceb-1971072c0c4e}

**:comment-start{id=a588291e-02b5-41db-95d2-b9bce17668cd}Selection.** Run the 200 µs E3 comparison on every candidate. Require one-step skill over persistence, stable rollouts and realistic fluctuation power. Advance up to two models with the lowest validation error in mean signed heat and particle fluxes, scaled per observable using training data. Repeat with three seeds. Never rank by late pointwise error: predicting the mean can beat realistic but decorrelated eddies.:comment-end{id=a588291e-02b5-41db-95d2-b9bce17668cd}

### E3 · Free Run

**:comment-start{id=b3f92463-3aa4-4351-a3bd-0822ba9426e3}Does the model sustain the right turbulence?** Train the finalists on 64 runs. Generate C from the history before B. Compute the same diagnostics from predicted fields alone. Compare C vs B with Gkeyll’s A vs B, separately for each radius.:comment-end{id=b3f92463-3aa4-4351-a3bd-0822ba9426e3}

#### Statistical fidelity scorecard

Fill **Gkeyll vs Gkeyll** in E0 (A vs B), then each model column in E2–E3 (C vs B). Each cell reports the **median / 90th percentile** discrepancy across the same runs and matched 200 µs windows. Report the edge, separatrix and SOL separately.

| Metric | Gkeyll vs Gkeyll | Axial-T vs Gkeyll | FNO-T vs Gkeyll | Local-T vs Gkeyll |
| --- | --- | --- | --- | --- |
| Mean electron temperature | TBD | TBD | TBD | TBD |
| Mean ion temperature | TBD | TBD | TBD | TBD |
| Mean electron density | TBD | TBD | TBD | TBD |
| Temperature fluctuation RMS | TBD | TBD | TBD | TBD |
| Density fluctuation RMS | TBD | TBD | TBD | TBD |
| Electron conductive heat flux | TBD | TBD | TBD | TBD |
| Ion conductive heat flux | TBD | TBD | TBD | TBD |
| Particle flux | TBD | TBD | TBD | TBD |
| Turbulence energy spectrum | TBD | TBD | TBD | TBD |
| Temporal correlation scale | TBD | TBD | TBD | TBD |
| Spatial correlation length | TBD | TBD | TBD | TBD |
| Fluctuation PDF distance | TBD | TBD | TBD | TBD |
| Extreme-event frequency | TBD | TBD | TBD | TBD |

Preserve the sign of mean fluxes. Break out species, profile gradients, spatial and temporal spectral bands, and distribution tails where applicable. Add AFNO-T only if E2c runs.

:comment-start{id=6f0ad4d8-4bf5-48c6-8207-67f6ea2fff3a}Use absolute differences for scalars, mean absolute differences across profile or spectral bins, and Wasserstein distance for distributions. Report the median and 90th percentile across matched runs. For each metric, divide the median C vs B discrepancy by the median A vs B discrepancy. **1× means the typical error matches Gkeyll’s own window-to-window variability.** It is a reference, not a lower bound. For near-zero fluxes, use a fixed training scale. If reference variability is near zero, report absolute error against the E0 tolerance instead of a ratio.:comment-end{id=6f0ad4d8-4bf5-48c6-8207-67f6ea2fff3a}

**Stress test:** extend to 500 µs and 1 ms where the record permits. Compare matched subwindows for drift in profiles, fluxes and particle and energy balances. Report invalid states and every failure. A model that suppresses turbulence can pass E1, not E3.

## 4. Find the smallest useful state

### E4 · Memory vs Kinetics

**Can history replace velocity-space information?** E4 uses the three E0 exports, not `full`. Keep the winning spatial mixer and causal transformer. Predict the same nine future `core` fields in every comparison.

| Comparison | Inputs | What it isolates |
| --- | --- | --- |
| A · Memory | `core` with 1, 8 or 32 frames (0, 14 or 62 µs of history) | How much of the hidden state recent history recovers. |
| B · Higher moments | Best A context plus selected `extended` moments at initialization | Whether a few additional local measurements help. |
| C · Velocity distribution | Same A context plus `kinetic` at initialization, without the B moments | Whether the reduced velocity distribution beats history or higher moments. |

Use only forecast origins with simultaneous 3D and 5D snapshots. Match lead times, seeds and compute. Recompute each history without stale cached tokens. Never supply future moments, fluxes, feedback or distributions.

**Decision:** if C consistently improves on A and B, run E4b. Otherwise prefer the simplest competitive model. A null result applies to the reduced `kinetic` export only. Before making a claim about the native state, compare a subset against a richer reconstruction from `full`: one cell average discards structure represented by 48 DG coefficients per cell.

### E4b · Kinetic Compression (conditional)

A velocity-space transformer compresses the two local `kinetic` distributions into 4, 8, 16, 32, 64 or 128 latent channels at initialization. At every step, the same causal temporal transformer predicts the next latent channels alongside the nine fields. Feed both back. Train only on future field error.

Give a control model the same latent capacity initialized from 3D fields alone. A gain over this control isolates the value of kinetic information from the benefit of extra memory.

**Deliverable:** prediction error, memory and GPU-hours versus latent width. Keep the smallest representation that retains the kinetic gain. A latent model that outputs only 3D fields is not a 5D solver replacement.

### E5 · Data and model scaling at fixed resolution

**Does the E3 winner need more trajectories or more parameters?** Keep the spatial grid and 2 µs output interval fixed. Use the nested 8, 32, 64, 160 and 224 training runs at fixed update count. Then hold the corpus fixed and compare the roughly 3.5M-parameter reference size with 10M, 30M and, if justified, 100M parameters. Keep the same 16 validation runs throughout.

**Decision:** plot forecast error, useful horizon and transport fidelity against GPU-hours. Run 100M only if the smaller models still improve with capacity. Freeze the candidate, evaluation code and thresholds before opening either test panel.

## 5. Test generalization

### E6 · New Shapes

Apply the frozen E1 and E3 tests to all 16 unseen-geometry runs. Report each shape group, power and triangularity sign. Separate seed variability from physical variability. Frames are not independent runs.

### E7 · Power Jump

Pre-register E7 before the all-power comparisons. Use `power_challenge_role` to train from scratch on 156 runs below 5 MW and select on 16 at 1 MW. Apply both tests to 16 runs at 5 MW. Report 12 familiar shapes and four new ones separately.

Exclude the remaining 68 runs from E7. No 5 MW data or choices from the all-power experiment enter fitting, normalization, tuning or reference calibration. Open E6 and E7 only after both protocols are frozen.

## 6. Measure the speedup

### E8 · The 100× Test

**:comment-start{id=0503aa75-7185-40cd-b90e-240ae266f5d7}Can we generate the same duration of 3D turbulence at 1% of the compute?:comment-end{id=0503aa75-7185-40cd-b90e-240ae266f5d7}** Require both one-step accuracy and long-run statistical fidelity on the held-out cases. Otherwise report throughput only.

Match hardware, duration, resolution, output cadence and fields. Report elapsed time and GPU-hours separately. The campaign mean of 266 A100 GPU-hours suggests a target of 2.66 GPU-hours. Use matched runs for the actual ratio.

| Measurement | Include |
| --- | --- |
| Warm start | Load a turbulent state, encode, roll forward, decode and write diagnostics. |
| Cold start | Start from the same initial conditions. Count solver spin-up and history generation. |
| Break-even | Divide preprocessing and training cost by savings per new run. |

Only the cold start establishes end-to-end speedup. If Gkeyll supplies the first 800 µs of a 1 ms run, the maximum is 1.25× at uniform solver cost.

## 7. Future work: what did the model learn?

**:comment-start{id=d1ed5151-9c83-4c05-ba3c-569e6d3af315}Can we turn a learned dependency into a transport rule?** This is a separate project. A transport closure predicts averaged turbulent fluxes from averaged profiles. First check that the runs cover many post-saturation fluctuations while the profiles still evolve. A working closure must keep profiles and balances accurate inside a reduced solver without resets.:comment-end{id=d1ed5151-9c83-4c05-ba3c-569e6d3af315}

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
| G · Full 3D | Nine fields and their history |

:comment-start{id=2979b995-f116-407c-ae25-6953c52e05a3}Match geometry, prescribed power, origins and budget across comparisons, but withhold power, source rates and feedback from the inputs. Add them back as a control. Sweep radial context from local gradients to several measured correlation lengths at each horizon. Use only present and past data. Score the same reversals and bursts.:comment-end{id=2979b995-f116-407c-ae25-6953c52e05a3}

**Compare F with and without distant measurements.** If their advantage disappears, missing local variables may explain the apparent nonlocality. If it persists, identify the radii and delays that matter. Wider context alone cannot prove a nonlocal closure: even local diffusion couples distant radii over time.

### E10 · Extract a rule

Hoffmann et al. report negative effective ion heat diffusivity at the separatrix in 77% of runs and opposing parallel and perpendicular contributions in 99%. This concerns conductive heat flux, not net energy flow. Can anisotropy or shear predict the cancellation 20 µs ahead at matched gradients?

Inspect spectral weights and attention heads for candidate scales. Perturb one input, radius, lag or mode at a time and compare the response with matched random perturbations. Keep effects that recur across seeds and architectures. Test how much predictive skill a threshold, memory timescale or spatial response curve retains.

### E11 · Try to break the rule

Freeze the predicted sign, delay and range of validity. If E6 or E7 informed the hypothesis, use fresh Gkeyll runs. Fork identical turbulent states and compare against unchanged restarts.

**Missing local state:** vary ion anisotropy at fixed density, flow and thermal energy. **Distant influence:** apply equal-energy pulses at different radii and record adaptive source feedback. The fixed-power scan cannot establish causality.

Repeat across independent states. Reject rules that consistently miss the sign or timing. Check surviving predictions against [TCV discharges #65125 and #65130](https://iopscience.iop.org/article/10.1088/1741-4326/ae4eff/meta) where diagnostics overlap.

:::annotations
::comment{id=c5c6fb5b-8047-4646-9ceb-1971072c0c4e status=resolved}

::message{author=agent:dust name="@Dust" at=2026-12-14T13:19:48.636Z sig=6355I15yJu01awThxfpvwmBBvyu0v3P11idrvrCxxIxD6unqrDv4HaS-3hpVt5gfRFeESrQRCVR3dao3-Br2Bg conversation=l8SFDquDn7 agentMessage=7GDRn7RoOW linkSig=WXAOYF_JQvS74M7WyANGqzJNTRgkpZyPGo75lHqchI8qM48s_nOXVZfXlYRz5Kr1Z4P-JWjMPQqMHDTQNUNMBQ}

Separate errors made from a correct history from errors accumulated during free evolution. The plasma’s own correlation time and the model’s useful forecast horizon are different measurements.

````suggestion
**Scoring.** Keep the 1, 4, 16 and 64-step training schedule. Run two evaluations. **One step:** at each validation origin, supply eight true Gkeyll frames and predict the next 2 µs. Report normalized RMSE per field against persistence and Local-T. **Free run:** seed once, then feed back predictions only. At 2, 4, 8, 16, 32, 64 and 128 µs, track error and correlation of fluctuations after removing the mean profile. Report the first lead at which model–reference correlation falls below 0.5 alongside Gkeyll’s own autocorrelation time. Do not assume these times coincide.
````

::message{author=agent:dust name="@Dust" at=2026-12-14T13:31:58.059Z sig=UeYuBNrRjaMLLzmkDbVica7yzrIJsqBJzwGkl7OUkuQ3jRMg4nqAJejf5dSkDQVnbujZ9AhXrfl2lGaQffVyBw conversation=l8SFDquDn7 agentMessage=SfGDqKWLad linkSig=7BNYtbO6dVIOlyyuoHfngrVgU4fEkyby1Bfte8gACb402E2xbNz7V-4mQkj9C9QJuLEuBceL-LIcMfGGvqrFAg}

Separated the true-history 2 µs test from the autonomous rollout and its predictability horizon.

::comment{id=a588291e-02b5-41db-95d2-b9bce17668cd status=resolved}

::message{author=agent:dust name="@Dust" at=2026-12-14T13:19:57.097Z sig=fLC5AA80iAZnav_9qDO5nM4QURp8rEdK2VXdK5Fqa_IudoQh6e8p1YafIPRIcYpO01yh50nnaLpuCNyIZtMxDg conversation=l8SFDquDn7 agentMessage=7GDRn7RoOW linkSig=ZNCXqNdnHfg96aiPEKU9zPJ4_pvlBz-4uypuvIISMP_ld9YkFK8fZGQ9GkZoaca7GsTCSHI8dC4Q9LbSUqT9BQ}

Highest priority. Once phases decorrelate, a flat prediction of a zero-mean, unit-variance fluctuation has expected squared error 1. An uncorrelated simulation with the correct mean and variance scores 2. Averaging across leads can reward the model that erases the turbulence.

````suggestion
**Decision:** do not rank by mean pointwise error across leads. Give every candidate a short E3 screen on the same 200 µs validation windows before increasing the training set. Require one-step skill over persistence, stable rollouts and credible fluctuation power. Among qualifying models, advance up to two with the lowest error in signed mean heat and particle fluxes, normalized by fixed training scales. Repeat with three seeds. Keep the 32 µs forecast as a diagnostic, not a requirement to match individual eddies.
````

::message{author=agent:dust name="@Dust" at=2026-12-14T13:32:05.215Z sig=1x7hXfnFn_F59J_QOG3t6r7G6_UF3D42gobQi_OBD2FhWpr0ARt6uQcTb_nvaxFPHqaG6D-gcfC8BzZpqWESDg conversation=l8SFDquDn7 agentMessage=SfGDqKWLad linkSig=ty9ScfgBhyrqeTc4EAZL6hTvCimqWeQSFfDvjcNg6DnN2TK7rREZYyvqHNw1oS9OWU18B2Cw4CyxljpoUOULBQ}

Every candidate now gets a 200 µs statistical check before selection. Late pointwise error no longer determines the finalists.

::comment{id=b3f92463-3aa4-4351-a3bd-0822ba9426e3 status=resolved}

::message{author=agent:dust name="@Dust" at=2026-12-14T13:20:05.625Z sig=5P5yyQK7MxqBCJWTNGvXycmont2RyGxOoxRELL30Oc9WVZTGfNK1wzYEMU9kNZgakaEwduVNWyH4sR6ZtvH-Bg conversation=l8SFDquDn7 agentMessage=7GDRn7RoOW linkSig=PL055FTB-9iykIdYjGCboU7X-GafYrK9Emz37MpunVhciiziFsQCPNtfx486sqH1yZRxu3FTKtSoBD7JkB35AA}

Make long-run fidelity a primary outcome. A model may match a mean flux with the wrong sign balance, miss intermittent bursts, or get the right spectrum while drifting over time.

````suggestion
**Does the model reproduce the same turbulence after individual eddies diverge?** Train the finalists on 64 runs. From matched histories, run freely for 200 µs, 500 µs and 1 ms where reference coverage permits. At the edge, separatrix and scrape-off layer, compare signed mean particle and electron/ion heat fluxes, spatial and temporal spectra, autocorrelation times, and distributions of density and flux fluctuations, including burst tails. Derive model diagnostics from predicted fields alone. Report early-to-late drift and every failed rollout.
````

::message{author=agent:dust name="@Dust" at=2026-12-14T13:32:10.764Z sig=0hR-9s5R1JgcOxpSpe9k8aHM1-L16kJVuvAxXQFDSQXfhgbX-IjY87o4jzoCmcmxiGcr9DzB2SBeMhNZjNlDBw conversation=l8SFDquDn7 agentMessage=SfGDqKWLad linkSig=Pbh8LoVeKC5ugn5wBFe3j_E3uII5OFrVU3VzIuvh3DDjgE-cVcaIl-4Rr98ySzLtyIewPgTdy2tWvNamLn96CA}

Added matched reference and free-run windows, flux distributions, spectra, burst tails and drift checks.

::comment{id=6f0ad4d8-4bf5-48c6-8207-67f6ea2fff3a status=resolved}

::message{author=agent:dust name="@Dust" at=2026-12-14T13:20:13.555Z sig=aWhJs_6RaDSnj0zIVF0Ef47mL_SYGoCCD8k2EQtICfBHTMcm13Vm9gppIdld_n0OdiQZ7jP6s8cJmJxAICqHCg conversation=l8SFDquDn7 agentMessage=7GDRn7RoOW linkSig=RuQJE7_A8wuhgcNO0sBKJ1Y3bV7vHmKCqXScCMnZN2NlOK_wmCfRFzG_EXf_OddfoFGjNv6dQp2IsmYbsNGUCg}

A 200 µs interval contains about 100 saved frames, not 100 independent draws. A reference-versus-reference comparison tells us whether the proposed 5–20% targets and tail estimates are even resolvable.

````suggestion
**First compare Gkeyll with itself.** In E0, identify the post-saturation interval per run and measure the autocorrelation time of each key observable. Compare equal-duration, non-overlapping windows in the same regime, using blocks longer than the correlation time to estimate uncertainty. Freeze tolerances on training runs before selection. Mark under-sampled statistics inconclusive; report transients separately. Use a fixed training scale for near-zero signed fluxes. Report particle and energy balance drift, invalid states and failed rollouts.
````

::message{author=agent:dust name="@Dust" at=2026-12-14T13:32:18.069Z sig=d-SycqmYJ11qPGBYqaTe6zVKbiC1hmYLVwrfUDnZ8iXl3a-w3StXSD3cQwRIJUAy1k1NUucKxFTck7fXFfSWBw conversation=l8SFDquDn7 agentMessage=SfGDqKWLad linkSig=puftTK4pMhTCD0YlFhLvksUOR6s5ycornL-3a9-1FMC8l-qG4g8vHuqHuZ_32Vd9KJpshBaDvKW0rMudNWloCA}

E0 now measures within-run variability and checks stationarity. E3 uses those measurements instead of fixed percentage thresholds.

::comment{id=0503aa75-7185-40cd-b90e-240ae266f5d7 status=resolved}

::message{author=agent:dust name="@Dust" at=2026-12-14T13:20:22.318Z sig=VqJ-bq_14zr9V_q49TgB13LlPmg0fVmfs8NWgEI3cOs4JuswohygGa5ACSj0CDxF2GwrWYq7gDGDzTF8aCt9Bw conversation=l8SFDquDn7 agentMessage=7GDRn7RoOW linkSig=4oJ2SZL6BDjmBLfK5pb2h0J-UT9gZsjYLHW47m1sHSH09-Vi2V46pH0Hbj_JZNvVPiyVh4g7SNZmpqj8liJLBA}

Keep the 100× engineering target. Define what the simulation has to deliver to earn that claim, without requiring the same late-time eddies or implying reconstruction of the full kinetic state.

````suggestion
**Can we generate the same duration of 3D turbulence at 1% of the compute, with accurate 2 µs forecasts and faithful long-run transport statistics?** Count a speedup as a simulator result only if the frozen model passes both tests on held-out runs. Otherwise report throughput alone.
````

::message{author=agent:dust name="@Dust" at=2026-12-14T13:32:39.313Z sig=cAmAH7FldUO6665Ga9Huw-DfWX7f8UCSJMu49DQNU43bfxKb7N3AMTqq4YVgJ7LQXJWjKYG_bz2ZGCia01dAAw conversation=l8SFDquDn7 agentMessage=SfGDqKWLad linkSig=05NJAowClHp5Iuzut_d3h2HBT-ajyknhkgB8-nY3Xkhe8gzjEx8FvD6t4naUjQH-FPgZUQurLkLkb9HzQecuCQ}

The 100× claim now requires both forecast accuracy and statistical fidelity on held-out runs. Otherwise we report throughput only.

::comment{id=d1ed5151-9c83-4c05-ba3c-569e6d3af315 status=resolved}

::message{author=agent:dust name="@Dust" at=2026-12-14T13:20:31.097Z sig=3kSTWUEz_97hglcl63ktkshbiaHTwX1ijELq3A0tR2ZC1Npj8CYsVwCPxvkWkUcH5l057wiT8t02wS8k_hCOBA conversation=l8SFDquDn7 agentMessage=7GDRn7RoOW linkSig=JcjRIYux_nJ_E0ZPbfkED9CZL6iVcj4cSIQZWUDkEzNeYSFi0Gdye7h7arm7NlO5aRFN4jkorAWoC7yFqV_9Ag}

Keep the first project focused on simulator acceleration. The proposed follow-up concerns a transport closure, not a fluid moment closure. Offline accuracy and weight inspection can nominate a rule but cannot validate its use inside a solver.

````suggestion
**Follow-up: can averaged profiles predict averaged turbulent heat and particle fluxes?** E1–E8 evaluate a surrogate for the evolving 3D fields. E9–E11 explore a separate transport closure. First check that the runs contain enough post-saturation evolution to average over many fluctuations while the profiles still change measurably. Use offline flux predictions and model sensitivities to propose rules. Before claiming a working closure, put the predicted fluxes into a reduced transport solver and test whether the profiles and balances remain accurate without resets.
````

::message{author=agent:dust name="@Dust" at=2026-12-14T13:32:51.092Z sig=0WZHASReYmwggn7KB0YJv0nxcjLDOmHF04Wq5GI6lljZIIdg9OnFlwlKEndYjV_DnR3zFaLXiUih9oJYmAYrDw conversation=l8SFDquDn7 agentMessage=SfGDqKWLad linkSig=LJHQ1xakSnhNvRIP1DK1wOyLV9tVqHm8ICJnpB1Y4_D-Ie7wD9XdlSawFnWd4hwTadqxwzq8c4laAGmKTPBQBA}

Kept interpretation and transport closure in future work. The closure needs an in-solver test, separate from the simulation benchmark.

::comment{id=2979b995-f116-407c-ae25-6953c52e05a3 status=resolved}

::message{author=agent:dust name="@Dust" at=2026-12-14T13:20:39.268Z sig=ZWCP4_Du5wfBgJ7Kd-hRgLndWpXtRlv5e7fRAUXjgW5-ExpUUep_wJxc_CE69irHBZxzopYFb53i_MUE1yw0Bg conversation=l8SFDquDn7 agentMessage=7GDRn7RoOW linkSig=DNekRGtn_Y2zf-DRHdy6tyT4USs8l5vxGOYD4O7aSi468d841L2-s1uHMAvllXgH7-15rXpZrkUXHIwBy_wcCQ}

Keep prescribed power in the simulator. For an offline locality test, distinguish information about forcing from information about transport. Even local dynamics can spread across the radius over a finite horizon.

````suggestion
**Locality control.** Match geometry, power, origins, training budget and held-out runs. For the primary E9 comparison, withhold source rates, prescribed power and feedback signals from the inputs; add them back in a separate control. Sweep the radial context from local gradients to several measured turbulence correlation lengths at each forecast horizon. Use only current and past measurements. Score the same reversals and bursts. A gain from wider context is evidence of predictive information, not proof of a nonlocal closure.
````

::message{author=agent:dust name="@Dust" at=2026-12-14T13:32:56.761Z sig=G8f-Xx6pE3u4qFyUfmLYXkxZMhn7DIYHj1DZbz97h-cQrhTaSsYDIPMgd3-LK82aOHdiwivqzUyHEXg7d1RoAQ conversation=l8SFDquDn7 agentMessage=SfGDqKWLad linkSig=RqrsWRiKbpMwtdfsinIu4MCnaW2y77Esm-8Tdao_P23pe2V-Cp2HICNkZ4eLBonSUg6V_KXmKcdO9JM2BiuXAA}

E9 now sweeps radial context, withholds forcing from the main test, and treats wider-context gains as predictive evidence only.
:::
