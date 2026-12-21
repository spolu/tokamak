# E3-3 · Does FAFT preserve the effect of shaping?

**A continuation test, not generation from geometry.** FAFT zero-shift XL 1M sees four Gkeyll frames *from the new shape*, including all nine dynamic fields, plus the geometry and controls. It predicts the next 100 frames (200 µs) without resets. At +10 µs all four dynamic inputs are predictions. The initial density and temperature profiles can nevertheless persist much longer. A good mean profile alone does not establish that the model learned how shape affects transport.

[Shaping contrasts](shaping.png) · [Figure 11 analogue](fig11.png) · [Flux skewness and heat transport](fig11-transport.png) · [Contrast data](shaping.csv) · [All statistics](fig11.csv) · [Across-run comparisons](fig11-summary.csv)

## What the comparison measures

At each radial cell, subtract the result at negative triangularity from the result at positive triangularity, keeping elongation κ, |δ| and heating power fixed. Do this separately for the Gkeyll target **B**, the preceding Gkeyll window **A**, the model rollout **C**, and the **four starting frames**. For example, ΔTₑ = ⟨Tₑ⟩₊ − ⟨Tₑ⟩₋. Positive means the positive-triangularity case was hotter there. Compute each observable before subtracting: a difference of skewnesses is not the skewness of a difference.

The 32 training runs cover four (κ, |δ|) combinations. Validation has two unseen combinations, (1.2, 0.15) and (1.8, 0.60), each at 0.1, 0.5, 1 and 5 MW. This gives **eight paired contrasts**, not 16 independent tests of shape. We can isolate the observed difference between triangularity signs at fixed settings, not the effect of elongation alone. The comparison uses each case's own final windows, not paired random seeds or equal absolute simulation ages.

![Radial contrasts at fixed power versus the four-frame baseline](shaping.png)

At **1 MW, κ = 1.8**, switching δ from −0.60 to +0.60 raises edge electron temperature by **51.3 eV** in B and **50.7 eV** in C. The input already shows +55.3 eV. At the separatrix, B and C give +20.5 and +20.9 eV; in the scrape-off layer (SOL), B gives −2.2 eV but C gives +11.0 eV. A gives +0.5 eV there: the sign of that small outer difference is itself unstable. At κ = 1.2 the edge increase is +17.1 eV in B but only +9.0 eV in C.

## How much does forecasting add?

Below: median absolute error in **the signed contrast** at the three protocol locations for each of the eight pairs (24 correlated comparisons). Lower is better. “No change” predicts a zero difference between shapes. “Input” repeats the four observed frames 25 times. “Earlier” uses the preceding 200 µs, a reference for time variation, **not** a model with the same information. Sign matches count all contrasts, even small ones. No thresholds were tuned on these results.

| Observable | No change | Input | Earlier | FAFT | FAFT sign matches |
|---|---:|---:|---:|---:|---:|
| Electron density (10¹⁸ m⁻³) | 0.657 | 0.458 | 0.240 | 0.268 | 23/24 |
| Electron temperature (eV) | 11.57 | 4.48 | 4.56 | 3.77 | 21/24 |
| Ion temperature (eV) | 20.28 | 2.86 | 2.58 | 3.94 | 23/24 |
| Density skewness | 0.213 | 0.455 | 0.260 | 0.152 | 13/24 |
| Turbulent particle flux (10²⁰ m⁻² s⁻¹) | 0.763 | 3.881 | 1.388 | 0.983 | 14/24 |
| Turbulent flux skewness | 0.395 | 1.167 | 0.705 | 0.813 | 9/24 |
| Electron conductive heat flux (kW m⁻²) | 1.910 | 6.454 | 4.901 | 1.919 | 15/24 |

**The evidence is strongest for density and electron temperature.** FAFT improves on the four inputs in 19/24 density and 16/24 electron temperature comparisons, but only 11/24 for ion temperature. For electron temperature, median contrast error goes from 3.93 to 4.02 eV at κ = 1.2 and from 4.71 to 2.90 eV at κ = 1.8. The aggregate gain does not hold equally in both groups.

**No clear skill in the shape dependence of turbulent particle flux or its skewness.** FAFT beats the short input estimate but not a zero contrast in median absolute error. Even earlier Gkeyll agrees with B on the sign of the particle-flux contrast only 11/24 times. Estimate transport over longer windows or independent starts before interpreting small sign differences. This exploratory check does not change the [frozen model-selection rules](setup.md).

## Turbulence and transport themselves

![TCV analogue of the four turbulence panels](fig11.png)

![Signed transport fluctuations and conductive heat fluxes](fig11-transport.png)

The curves compare matched B and C at 1 MW. All four held-out shapes are shown, not the four best forecasts. At the three prespecified radii we evaluated **all 16 validation runs**. Selected results below are within-run comparisons, not shape differences.

- **SOL density skewness** is smaller in FAFT in 15/16 runs. Median Gkeyll and model skewnesses are 0.99 and 0.62. The model preserves the positive sign here, but misses some asymmetry. Median absolute discrepancy is 0.422 versus 0.272 between Gkeyll windows.
- **SOL turbulent flux skewness** is smaller in 11/16 runs; medians 3.74 and 2.85. The median absolute discrepancy (0.818) is near A vs B (0.818). The evidence for a systematic error here is weaker than for density skewness.
- At the **separatrix**, turbulent particle flux and electron conductive heat flux are each smaller in 15/16 runs. The median within-run C/B ratios are 0.77 and 0.71. Median absolute discrepancies are 2.27 × 10²⁰ m⁻² s⁻¹ and 4.50 kW m⁻², against 0.88 × 10²⁰ and 2.29 for A vs B. Getting the density skewness right at this radius does not guarantee the right transport.

## Definitions and limitations

This adapts the supplied helical-case Figure 11 diagnostics to TCV. It does **not** reproduce that simulation, its time window or its precise uncertainty convention. Use cell means at the [E0 outboard midplane index](../E0/train8-method.md#observables), omit only the two radial endpoint cells for the curves, and label cell centers in the simulation's radial coordinate relative to the separatrix. The three protocol samples are native indices 5, 12 and 26, approximately r/a = 0.9, 1.0 and 1.2. Average over y with the E0 Jacobian and trapezoidal weights and equally over frames. Center separately in each window and radial cell, not at every time step.

- Density RMS / mean density; potential RMS in V / mean electron temperature in eV. Skewness is the weighted third central moment divided by the cubed standard deviation.
- Derive radial E×B velocity from **each trajectory's own** potential and the fixed geometry. For turbulent particle flux use the signed mean of the local product **δnₑ δvˣ**. Transport skewness is the skewness of that product, not of its y average. Positive skewness indicates a heavier positive tail; it does not determine net flux or identify blobs by itself.
- `exb_mean` also reports ⟨nₑ vˣ⟩ without centering. `Gammae` and `Gammai` include the grad-B term. Conductive heat flux is (3/2)e cov(T, Γ) for each species, using the [E0 convention](../E0/train8-method.md#observables).
- Bands are descriptive ±1 delete-one-block jackknife SE, re-estimating the statistic from scratch after omitting each of five consecutive 40 µs blocks. Omit a band where a checked time series has estimated autocorrelation time ≥20 frames. The [data](fig11.csv) flags long memory and drift in the contributing moments. No cell-level independence assumption, no population confidence claim. Of 24 electron-temperature shape comparisons, 19 have a sampling warning and 22 a drift warning in at least one of the six windows. These warnings can overlap.
- [Validity counts](fig11-validity.csv) retain all samples, including unphysical temperatures. Across 115,200 model midplane samples at the three locations, no density was nonpositive; there were 32 nonpositive electron parallel temperatures, 18 ion parallel and 36 electron perpendicular, possibly overlapping. Gkeyll B had none there. Do not equate 200 µs numerical completion with physical validity.

## Reproduction

Use the verified E0 receipts (including `reference.npz` and geometry for all validation cases), the four complete 1 MW validation exports, the 16 original `e3/free-02/panel/faft-zero-xl-1m/<sid>.npz` files staged as `<sid>/replay.npz`, and `complete.json` and `baseline.json` from that panel. No inference, refitting or test access. Recompute the table by filtering [shaping.csv](shaping.csv) to nonempty `site`, grouping by `metric` and taking medians of `abs(B)`, `abs_err_input4`, `abs_err_A` and `abs_err_C`. Compare sign(C) with sign(B).

```sh
cd e1
PYTHONPATH=.. uv run --locked python -m results.E3.fig11 RECEIPTS FULL PREDICTIONS EVIDENCE
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -m results.E3.fig11_plots
```

[Profile calculations](../../e1/freerun/radial.py) · [Matched comparisons](fig11.py) · [Plot code](fig11_plots.py) · [16-run aggregates](fig11-summary.csv). Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use; publication approval and co-authorship remain unconfirmed.
