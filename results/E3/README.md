# E3 · Free Run — what survives after the eddies decorrelate?

**Closed 22 December 2026. All 224 forecasts ran for 200 µs. No checkpoint qualified for confirmation.** FAFT zero-shift XL 1M tracked the archived density fluctuations for a median 21 µs and reproduced much of the radial structure of transport. But it generated unphysical moments near the outer boundary and too little fluctuation power at the separatrix. These are distinct failures in different parts of the plasma.

[Screen](fidelity/screen.csv) · [Decision](fidelity/selection.json) · [Protocol scorecard](../../PROTOCOL.md#statistical-fidelity-scorecard) · [Full data and reproduction](fidelity/README.md) · [Paired solver controls](restart-errors.md) · [FAFT radial profiles](fig11.md) · [Separate startup study](../E3B/README.md)

## Decision

The [frozen rules](setup.md#selection) require reset skill over persistence, physical stability in **all 16** validation runs and realistic power on **all 21** checks. Every checkpoint beat persistence (0.160757). Only 13 of 224 trajectories passed the physical checks. No model reached the transport ranking stage. The empty finalist list is an outcome, not a missing selection.

- **E3-3:** scored all [stored trajectories](free-runs.md) without repeating inference. No numerical stops, clipping, masks or ground-truth resets. Reconstructed A/B from the verified native fields and reproduced the three E0 validation tables.
- **E3-4:** no train64 expansion, three-seed fits, group-order tie-breaks or 500 µs / 1 ms finalist stress tests. No sealed tests or speedup claims. [E3B](../E3B/README.md) tested different starts; it was not a substitute for confirmation.
- **E4 recommendation:** keep FAFT zero-shift as the E2 short-forecast control, not a qualified simulator. Before attributing the free-run failures to missing kinetic information, isolate outer-SOL moment errors on train32. In a separate controlled comparison, test whether enforcing positive second moments and the parallel moment inequality helps without erasing transport. Keep history and kinetic inputs fixed for that comparison. Then compare higher moments and velocity distributions against the same four-frame control on matched origins. No E4 work was launched.

## All checkpoints, one seed each

Reset is the original full 12,144-origin MSE, **not** the first lead of the 16 free runs. All fits used seed 17, four observed frames, batch four and a one-step objective. Stability counts complete runs passing both physical limits. Grid and plane failures overlap. Power is a **diagnostic** for rejected models, not a second chance at eligibility.

| Checkpoint | Reset MSE | Stable / 16 | Grid failures | Plane failures | Physical pairs / 16 | Power within limits / 21 |
|---|---:|---:|---:|---:|---:|---:|
| Axial-T S 200k | 0.022433 | 0 | 16 | 4 | 16 | 0 |
| Axial-T M 200k | 0.015903 | 0 | 16 | 16 | 14 | — |
| Axial-T L 200k | 0.012202 | 0 | 16 | 11 | 16 | 2 |
| Local-T 200k | 0.019405 | 0 | 16 | 14 | 7 | — |
| FNO-T 200k | 0.027746 | 0 | 16 | 2 | 16 | 5 |
| AFNO-T 200k | 0.016943 | 0 | 16 | 8 | 16 | 1 |
| FAFT shifted 200k | 0.011347 | 0 | 16 | 4 | 15 | — |
| FAFT zero M 200k | 0.011361 | 0 | 16 | 9 | 15 | — |
| FAFT zero M 400k | 0.008769 | 0 | 16 | 6 | 16 | 8 |
| FAFT zero L 400k | 0.006875 | 2 | 14 | 0 | 16 | 13 |
| **FAFT zero XL 400k** | **0.005610** | **11** | **5** | **0** | **16** | **12** |
| FAFT zero M 1M | 0.006681 | 0 | 16 | 2 | 16 | 6 |
| FAFT zero L 1M | 0.005408 | 0 | 16 | 1 | 16 | 10 |
| **FAFT zero XL 1M** | **0.004933** | **0** | **16** | **4** | **16** | **18** |

A dash means incomplete support, not zero checks passed. Thirteen trajectories had nonpositive density at a protocol midplane site, blocking the derived physical comparison. We kept their direct field scores and failure counts. We never substituted a median over a smaller set. All other physical comparisons include the uncorrected fields, even when a temperature limit failed.

**The XL schedules trade different errors.** The 1M fit improves reset MSE by 12.1% versus the independent 400k fit and meets six more power criteria. It also loses all 11 stability passes. The two schedules were trained from scratch, not two snapshots of the same fit. A single seed cannot establish the cause. The 400k model is a useful diagnostic control, not a finalist.

## Where physical validity fails

![Counts of whole-grid failures by channel and distribution of invalid electron parallel temperatures across 36 radial cells.](fidelity/stability.png)

Every forecast had at least one invalid sample by +2 µs. This is **not** the time of a stop or a failed window: the stability test uses counts over the full 100 steps. It allows some violations because Gkeyll itself produces them. Across 224 trajectories, 211 exceeded a grid limit and 81 exceeded a three-site midplane limit. All 81 also failed on the grid. The two geometry groups had 107/112 and 104/112 grid failures respectively. Electron parallel temperature alone exceeded its whole-grid limit in **193 trajectories, spanning all 14 models**.

### Why the midplane comparison did not show the full problem

At positive electron density, a positive parallel temperature requires `M0 × M2par > M1²`. We checked this without dividing by small densities. The grid limit is twice the largest train32 full-record fraction: about 0.11306%, at most 1,562 violations per 1,382,400-sample forecast. The separate midplane limit for this channel is zero.

| Window | Invalid electron parallel temperatures | In outer six cells | At radial cell 35 | At three midplane sites |
|---|---:|---:|---:|---:|
| Earlier Gkeyll A | 139 | 119 | 117 | 0 |
| Gkeyll target B | 26 | 5 | 5 | 0 |
| FAFT zero XL 400k | 9,106 | 7,842 | 6,805 | 0 |
| FAFT zero XL 1M | 248,924 | 239,178 | 165,245 | 32 |

Each row covers 22,118,400 grid samples, including 614,400 at cell 35 and 115,200 at the three sites (cells 5, 12, 26 at the outboard midplane). These are counts, not independent trials. All 16 XL 1M forecasts exceeded the grid threshold individually: 7,498–32,327 violations each. The same channel failed at the three midplane sites in four runs, all in the higher-elongation group.

- **96.1%** of XL 1M electron parallel-temperature violations occurred in the outermost six cells (30–35). At the final cell alone 26.9% of samples failed, versus 1.11% for XL 400k and 0.00081% for B. None occurred in the inner 12 cells of either XL fit.
- **98.1%** (244,303 of 248,924) already had nonpositive `M2par` at positive density. In the remaining 4,621 cases, `M2par` was positive but the moment inequality failed. This identifies which prediction broke the inequality, not why. See [the split by cell](fidelity/positivity.csv).
- The 1M violation fraction was 0.84%, 1.03%, 1.13%, 1.31% and 1.31% in successive 40 µs blocks. The corresponding 400k rates stayed below 0.061%. These are pooled descriptive rates, not new thresholds.

The [earlier radial study](fig11.md) used 34 interior radial cells at one parallel index, with detailed comparisons at only three radii. Its profile and transport results still describe that support. They cannot certify the whole grid.

## Forecast horizon

![Median first crossing of 0.5 fluctuation correlation per field and checkpoint, with Gkeyll persistence separately.](fidelity/horizon.png)

The forecast compares spatial patterns with Gkeyll at the **same time**. The first row compares Gkeyll with its **own starting frame**. Both subtract the instantaneous binormal mean at every radial and parallel cell. All 2,016 field/forecast crossings and 144 Gkeyll crossings were observed. We checked every 2 µs sample for the first value strictly below 0.5. Odd medians average two central observations, not interpolated crossings.

For XL 1M, electron density, electron M1 and potential crossed after **21, 16 and 32 µs**, versus **2, 2 and 8 µs** for Gkeyll against its own start. Low/high geometry medians were 19/22, 15/17 and 32/32 µs. The [matched restart controls](restart-errors.md) explain why short self-correlation is not a forecast ceiling.

| XL 1M lead | Nine-field MSE | Density ρ / RMS ratio | Electron M1 ρ / RMS ratio | Potential ρ / RMS ratio |
|---|---:|---:|---:|---:|
| +2 µs | 0.00556 | 0.992 / 0.994 | 0.986 / 0.983 | 0.996 / 0.988 |
| +4 µs | 0.00920 | 0.978 / 0.990 | 0.966 / 0.968 | 0.989 / 0.975 |
| +8 µs | 0.02418 | 0.919 / 0.974 | 0.884 / 0.951 | 0.968 / 0.945 |
| +16 µs | 0.07419 | 0.636 / 0.963 | 0.406 / 0.945 | 0.836 / 0.878 |
| +32 µs | 0.15699 | 0.158 / 0.912 | −0.061 / 0.920 | 0.473 / 0.819 |
| +64 µs | 0.17148 | 0.034 / 0.938 | −0.037 / 0.898 | 0.172 / 0.823 |
| +128 µs | 0.15272 | 0.089 / 0.928 | 0.064 / 0.951 | −0.014 / 0.879 |
| +200 µs | 0.20661 | −0.006 / 0.952 | 0.002 / 0.923 | 0.014 / 0.886 |

MSE averages fields and runs equally. Correlation and retained fluctuation RMS are medians across runs. Density is electron M0. At +200 µs, density retains about 95% of the target fluctuation RMS despite near-zero pattern correlation. This is why the statistical comparison matters, and why late pointwise MSE does not select models.

## Spatial structure and small eddies

![Nine-field error by radial cell for a common set of architectures.](fidelity/boundaries.png)

**FNO-T is not uniquely inaccurate at both boundaries.** At +8 µs its mean squared error is 0.589 at the innermost cell, 0.0584 across the 34 interior cells and 0.00106 at the outermost cell. Axial-T M gives 0.662 / 0.0531 / 0.00111 and FAFT zero M gives 0.431 / 0.0386 / 0.000682. All three are 200k fits. At +128 µs the outermost errors rise to 0.0152 / 0.00914 / 0.00620 for the same three models. The field scales are global, not local: a small absolute error in the far SOL can still violate a moment inequality. These profiles cannot isolate periodic wraparound as the cause.

![Full-grid power by binormal frequency band for the electron density, electron M1 and potential.](fidelity/modes.png)

The issue is not uniform smoothing. In the highest binormal modes (9–12), FNO-T has **16.23×** the potential power of B but only **0.85×** electron M1 power. XL 1M has **0.87× and 0.72×** respectively. These are medians of paired ratios over the full grid; a large ratio in a weak band need not dominate total energy. This direct-field check keeps all 224 runs and does not enter selection.

The frozen diagnostic instead uses the kinetic energy of the E×B drift from each trajectory’s own potential. FNO-T has high-binormal-mode energy ratios of 2.85 / 2.44 / 10.68 at the edge, separatrix and SOL, but high temporal-band ratios of 0.13 / 0.16 / 1.36. XL 1M gives 0.85 / 0.59 / 0.65 spatially and 0.72 / 0.76 / 0.58 temporally. The high binormal band measures short wavelengths in one direction, not individual eddy sizes.

### Which power checks missed?

All three XL 1M misses are at the separatrix. The frozen statistic is the median **absolute log** power ratio across runs; exponentiating gives a multiplicative discrepancy factor. Its limit is the corresponding training A/B P90. It is not necessarily the reciprocal of the median ratio.

| Separatrix power | Median C/B | Discrepancy factor | Allowed factor |
|---|---:|---:|---:|
| Potential variance | 0.734 | 1.364 | 1.307 |
| Binormal E×B energy | 0.699 | 1.430 | 1.349 |
| Temporal E×B energy | 0.686 | 1.457 | 1.314 |

The four density and temperature checks at this radius pass, as do all 14 checks at the edge and SOL. XL 1M stays within 16/21 and 17/21 when the two geometry groups are examined separately; the pooled 18/21 count uses all runs, not the average of those counts. The [flux decomposition](fig11.md) independently points to weak radial velocity fluctuations, but neither result identifies the underlying cause.

## Signed transport and window variability

![Median transport discrepancies relative to consecutive Gkeyll windows, with incomplete panels left blank.](fidelity/transport.png)

For each run, take the signed window means first, then the absolute difference. Divide the median C–B discrepancy by the median A–B discrepancy. **1× is a variability reference, not a pass criterion.** A and B are adjacent windows of the same simulation. Γ here includes grad-B drift and the uncentered E×B term, unlike the centered turbulent particle flux in the [Figure 11 comparison](fig11.md). Conductive heat uses the covariance of temperature with the full species particle flux.

| XL 1M at separatrix | Gkeyll B median | FAFT C median | Median / P90 absolute error | Error vs A–B | Low κ / high κ | Sign matches |
|---|---:|---:|---:|---:|---:|---:|
| Γe (10²⁰ m⁻² s⁻¹) | 9.33 | 7.03 | 2.31 / 4.39 | 1.93× | 2.10 / 1.54× | 16/16 |
| Γi (10²⁰ m⁻² s⁻¹) | 6.33 | 3.82 | 2.02 / 4.29 | 1.82× | 2.28 / 1.52× | 15/16 |
| Qe (kW/m²) | 18.14 | 12.28 | 4.50 / 8.02 | 1.97× | 2.44 / 1.66× | 16/16 |
| Qi (kW/m²) | −1.22 | −1.29 | 1.07 / 1.83 | 2.58× | 7.14 / 2.08× | 11/16 |

At the SOL site all four XL 1M discrepancies are 0.83–1.46× the corresponding A–B variability. At the separatrix every discrepancy exceeds 1.8×. Similar signed medians for ion heat hide five direction errors. Five to eight C/B pairs per separatrix flux have a drift flag. The groups differ in elongation **and** triangularity magnitude, not just κ.

The [full 173-entry scorecard](fidelity/physics.csv) includes gradients, directional heat contributions, spectral bands, correlation scales, PDFs and tails. XL 1M resolves 169 of 173 entries at full support; four correlation lengths remain incomplete. The separatrix electron density PDF discrepancy is 1.25× A–B, the temporal scale discrepancy 1.53× and extreme frequency error 0.72×. Interpret these alongside sampling, drift and sign flags, not as independent tests.

## Audit

Rehashed all 224 original replay payloads. Independently reconstructed all grid and three-site violation maps, all eight reported leads of field-by-radius MSE, 14,400 Fourier-domain correlation checks on FNO-T and both XL fits, signed flux discrepancies, power tests and the empty selection. [Reproduction and units](fidelity/README.md). Local analysis only; no new instances, training or inference. All paired-restart jobs and resources [closed separately](restart-errors.md).

Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial review only. Obtain approval and arrange co-authorship before publication.
