# E3-3 · Does FAFT get the turbulence and transport right?

**At the separatrix, FAFT captures the asymmetry of density fluctuations but transports too little.** In 15 of 16 validation simulations it underestimates turbulent electron particle flux. It also underestimates electron conductive heat flux in 15 of 16. The median shortfalls, computed within runs, are **23% and 29%**. Farther out, in the scrape-off layer (SOL), the problem changes: mean turbulent particle transport is close in the median, but the model misses much of the positive tail of the density distribution.

This adapts Antoine Hoffmann’s helical-simulation Figure 11 to the **TCV Miller scan**. Blue is the archived Gkeyll simulation, not experimental ground truth. Orange is **FAFT zero-shift XL 1M**, initialized once with four observed frames, then run freely for 100 steps (200 µs). We reused the [stored trajectories](free-runs.md) without retraining or rerunning the model. This is a diagnostic of one forecast reference, not the full E3 comparison or model selection.

## Radial profiles

Each column is a different held-out plasma shape at **1 MW**. The dotted vertical line marks the separatrix. To its right, the field lines are open. Compare the third row (density skewness) with the fourth (turbulent flux): good agreement in one does not ensure agreement in the other.

![Density and potential fluctuation levels, density skewness and signed turbulent particle flux for four TCV geometries at 1 MW](fig11.png)

| Heating | Figure 11 analogue | Transport skewness, correlation and heat | Mean density, temperatures and particle flux |
|---|---|---|---|
| 0.1 MW | [Turbulence](profiles/0.1MW/fig11.png) | [Transport](profiles/0.1MW/fig11-transport.png) | [Profiles](profiles/0.1MW/fig11-profiles.png) |
| 0.5 MW | [Turbulence](profiles/0.5MW/fig11.png) | [Transport](profiles/0.5MW/fig11-transport.png) | [Profiles](profiles/0.5MW/fig11-profiles.png) |
| 1 MW | [Turbulence](fig11.png) | [Transport](fig11-transport.png) | [Profiles](fig11-profiles.png) |
| 5 MW | [Turbulence](profiles/5MW/fig11.png) | [Transport](profiles/5MW/fig11-transport.png) | [Profiles](profiles/5MW/fig11-profiles.png) |

Across the 544 run–radius combinations (16 × 34), FAFT matches Gkeyll’s **density-skewness sign in 515** and **turbulent particle-flux direction in 542**. Comparing the two Gkeyll windows gives 521 and 542, respectively. These counts describe the radial pattern, not 544 independent tests. Agreement on direction can hide large errors in magnitude.

## How much variation is normal for Gkeyll?

**B** is the final 200 µs of Gkeyll, **A** the preceding 200 µs, and **C** the neural trajectory at the exact times of B. Each table entry is a median across **16 runs**. Compute errors *within* runs before taking medians. A–B measures variability between adjacent windows, not a noise floor. The percentages above use the median of 16 individual C/B ratios, not the ratio of the two medians shown below.

| Quantity | Location | Gkeyll B | FAFT C | Typical change \|A−B\| | Model error \|C−B\| | C below B |
|---|---|---:|---:|---:|---:|---:|
| Density skewness | Edge | −0.310 | −0.175 | 0.132 | 0.206 | 6/16 |
| | Separatrix | 0.619 | 0.583 | 0.119 | **0.082** | 7/16 |
| | SOL | 0.989 | 0.623 | 0.272 | **0.422** | 15/16 |
| Flux skewness | Edge | 1.01 | 1.20 | 0.736 | 0.434 | 10/16 |
| | Separatrix | 1.94 | 1.77 | 0.354 | 0.456 | 9/16 |
| | SOL | 3.74 | 2.85 | 0.818 | 0.818 | 11/16 |
| Turbulent particle flux (10²⁰ m⁻² s⁻¹) | Edge | 4.14 | 3.30 | 0.52 | 0.77 | 12/16 |
| | Separatrix | 8.65 | 6.74 | 0.88 | **2.27** | 15/16 |
| | SOL | 4.76 | 4.47 | 0.71 | 0.75 | 8/16 |
| Electron conductive heat flux (kW m⁻²) | Edge | 24.9 | 23.3 | 2.95 | 3.33 | 13/16 |
| | Separatrix | 18.1 | 12.3 | 2.29 | **4.50** | 15/16 |
| | SOL | 7.94 | 6.45 | 1.54 | 1.27 | 14/16 |

FAFT gets the density-skewness sign right in **13/16** runs at the edge and **16/16** at both the separatrix and SOL. In the SOL, however, the median model-to-Gkeyll ratio is only **0.58**. In 13 runs FAFT is below *both* Gkeyll windows. Turbulent flux skewness is a less clear failure: its SOL error is about as large as A–B variability. Positive skewness is consistent with a heavy positive tail; it is not a count of blobs or proof of a transport mechanism.

![Sixteen matched runs for each statistic and radius. Grey circles are earlier Gkeyll windows, orange points are forecasts, and the blue line denotes agreement with the target.](fig11-validation.png)

## Why is particle flux low at the separatrix?

The turbulent flux is exactly the product of three measurable factors:

$$
\Gamma_{E\times B}^{\rm turb}=\langle \delta n_e\,\delta v_r\rangle
= \sigma_{n_e}\,\sigma_{v_r}\,\mathrm{corr}(n_e,v_r).
$$

Use **geometric means** of the paired C/B ratios here so the factors multiply exactly. All three are positive at these locations in every target and forecast. Density RMS here is in physical units, not divided by mean density.

| Location | Density RMS | Radial velocity RMS | Density–velocity correlation | Product = turbulent flux |
|---|---:|---:|---:|---:|
| Edge | 0.942 | 0.890 | 0.989 | 0.829 |
| Separatrix | 0.907 | **0.856** | 0.980 | **0.761** |
| SOL | 1.080 | 0.906 | 1.064 | 1.042 |

The largest separatrix shortfall is in **radial velocity fluctuations**, followed by density fluctuations. Their correlation is much closer to Gkeyll on average. In the SOL, larger density fluctuations and stronger correlation offset weaker velocity fluctuations. This accounting identity explains how the mean flux can look right for the wrong reasons. It does not identify a causal failure in the network, or explain heat flux by itself.

![Skewness of the turbulent flux contribution, density–velocity correlation and conductive heat flux by species](fig11-transport.png)

## What the plots measure

- Use the [E0 outboard midplane](../E0/train8-method.md#observables), zero-based parallel index 8. The 34 radial cell centers exclude the first and last cells as in the supplied figure. The x-axis is TCV's simulation coordinate relative to the separatrix, not the helical case's major radius. The three protocol samples are cells 5, 12 and 26 (nominal r/a ≈ 0.9, 1.0, 1.2).
- Average over binormal position with the E0 Jacobian and trapezoidal weights and equally over 100 times. At each radius, subtract that window's own joint time/binormal mean. Unlike the [snapshot correlation](restart-correlations.md), this retains time variation of the binormal mean. Density RMS is divided by mean density; potential RMS in volts is divided by mean electron temperature in eV.
- Reconstruct signed radial E×B velocity from each trajectory's **own** potential and the fixed geometry. Flux skewness is the standardized third central moment of the local product δnₑ δvᵣ, not the skewness of its time series after averaging over y. The [mean profiles](fig11-profiles.png) also show the uncentered product ⟨nₑvᵣ⟩. The separate `Gammae` and `Gammai` columns include grad-B drift. Conductive heat flux is (3/2)e cov(T, Γ) for each species, with T in eV. Positive radial flux points outward.
- Bands show ±1 delete-one-block jackknife standard error, recomputing each statistic after dropping each of five consecutive 40 µs blocks. No band where the checked correlation time reaches a block. Drift and limited sampling are common; for example, 14/16 separatrix turbulent flux comparisons have at least one drift flag in A, B or C. We keep all estimates. Treat bands and counts as descriptive, not independent-sample confidence statements.
- The three-site estimates match the frozen E0 A/B calculations for nine observables (864 checks). An independent calculation using weighted covariances and third moments reproduced 576 A/B/C density-skewness, flux-skewness, particle-flux and correlation values to CSV precision. The supplemental profiles also reproduce the corresponding three-site rows.
- No clipping or masking. Across the 115,200 forecast samples at the three protocol locations, neither density was nonpositive. We counted 32 nonpositive electron parallel temperatures, 18 ion parallel and 36 electron perpendicular, possibly overlapping; B had none at these sites. Across all 34 interior radial cells (1,305,600 samples per channel), FAFT has 207, 1,185 and 315 such violations, respectively, versus 0, 7 and 0 in B. All 16 model runs have at least one invalid directional temperature somewhere on this plane. Numerical completion is not physical validity.

## Data and reproduction

[Summary including P90 errors](fig11-summary.csv) · [Paired ratios](fig11-ratios.csv) · [1 MW and 16-run reference sites](fig11.csv) · [Validity](fig11-validity.csv) · [Other powers](profiles/) · [Shaping contrasts](shaping.md)

Use the authenticated receipts, the full validation exports, the original private `e3/free-02/panel/faft-zero-xl-1m/<sid>.npz` files staged as `PREDICTIONS/<sid>/replay.npz`, and `complete.json` and `baseline.json` from that panel in `EVIDENCE`. No training, inference or sealed test access.

```sh
cd e1
PYTHONPATH=.. uv run --locked python -m results.E3.fig11 RECEIPTS FULL PREDICTIONS EVIDENCE
PYTHONPATH=.. uv run --locked python -m results.E3.fig11 RECEIPTS FULL PREDICTIONS EVIDENCE --extra
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -m results.E3.fig11_plots
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -m results.E3.fig11_validation --extra
```

The reported 1 MW profiles used complete checksum-verified exports. For other powers the analysis read only the final 200 frames of both arrays using pinned ETags, SHA-256 metadata, exact byte ranges and checked array headers. The command above uses complete exports instead. Both paths check native moments and radial drifts against the independent E0 cutouts. All 16 neural trajectories were hashed in full.

[Radial calculations](../../e1/freerun/radial.py) · [Matched data](fig11.py) · [Plot code](fig11_plots.py) · [Flux decomposition](fig11_validation.py). Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use. Publication approval and co-authorship remain unconfirmed.
