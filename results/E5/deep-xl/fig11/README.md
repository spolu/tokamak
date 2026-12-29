# Deep XL · Figure 11 radial curves

**[All 12 comparisons (PDF)](fig11.pdf)** · [Plotted values, uncertainties and flags](curves.csv) · [Code](../fig11.py) · [Terminal physics](../physics/README.md)

Each panel overlays the same Gkeyll window (navy), Deep XL trained with MSE (dashed blue) and Deep XL trained with relative L2 (orange dots). Both models used their 3.2M-target checkpoints. The columns are the four validation geometries at one heating power. These are TCV analogues of Hoffmann et al.’s Figure 11, not experimental measurements.

| Heating | Cold · final 200 µs | Cold · 800–998 µs | Warm · final 200 µs |
|---|---|---|---|
| 1 MW | [Final cold](tail-1MW.png) | [Common age](age-1MW.png) | [Warm](warm-1MW.png) |
| 5 MW | [Final cold](tail-5MW.png) | [Common age](age-5MW.png) | [Warm](warm-5MW.png) |
| 0.1 MW | [Final cold](tail-0.1MW.png) | [Common age](age-0.1MW.png) | [Warm](warm-0.1MW.png) |
| 0.5 MW | [Final cold](tail-0.5MW.png) | [Common age](age-0.5MW.png) | [Warm](warm-0.5MW.png) |

## 1 MW · final cold window

[![Four radial turbulence and transport statistics at 1 MW](tail-1MW.png)](tail-1MW.png)

Neither loss wins everywhere. At the separatrix sample, MSE is closer in `00046` and `00254`; relative L2 is closer in `00050` and `00226`. For `00226`, MSE predicts a peak in normalized potential fluctuations outside the separatrix but transports too few particles. The height of the potential RMS curve alone does not determine the flux.

| Run | κ, δ | Gkeyll flux | MSE | Relative L2 |
|---|---|---:|---:|---:|
| `00046` | 1.2, −0.15 | 9.80 | 10.33 | 8.92 |
| `00050` | 1.2, +0.15 | 9.51 | 12.07 | 10.64 |
| `00226` | 1.8, −0.60 | 9.58 | 5.43 | 7.95 |
| `00254` | 1.8, +0.60 | 6.29 | 8.53 | 11.03 |

Table units: 10²⁰ m⁻² s⁻¹, cell 12 at +0.167 cm. The plot uses 10²¹ m⁻² s⁻¹ as in the [earlier TCV comparison](../../../E3/fig11.md). The Gkeyll windows for `00050`, `00226` and `00254` carry flux drift flags. These differences are descriptive, not significance tests.

## 5 MW · the cold collapse varies sharply with radius

[![At 5 MW and low elongation the orange flux curve nearly vanishes near the separatrix but rises farther out](tail-5MW.png)](tail-5MW.png)

In both κ=1.2 runs the relative L2 fit loses most of the density fluctuations and outward turbulent flux around the separatrix. **The collapse does not extend across the entire scrape-off layer.** Between two adjacent radial cells at +1.17 and +1.50 cm, the forecast flux jumps from less than 3% to 76–84% of Gkeyll. Density RMS jumps from less than 1% of the local mean to 18–20%. The MSE fit stays outward across these cells, though it overshoots.

| Relative L2 cold flux / Gkeyll | +0.17 cm | +1.17 cm | +1.50 cm |
|---|---:|---:|---:|
| `00047` · δ=−0.15 | −2.0% | 1.4% | 76.4% |
| `00051` · δ=+0.15 | −2.0% | 2.5% | 83.9% |

Compare [the same cold trajectories earlier](age-5MW.png), [warm starts at the same final timestamps](warm-5MW.png) and [the time histories](../physics/five-mw.png). The relative L2 collapse is absent in both comparisons. The two high-elongation runs end earlier. Duration, elongation and absolute triangularity covary; these curves do not isolate the cause.

## Definitions and support

- Cold starts use G₀ and seven standardized null slots, then predictions alone. Warm starts use the eight observed frames before the last 100 targets. No reset inside a rollout. Final windows differ in age across runs. Common-age windows use frames 400–499.
- The 34 interior radial centers span −3.50 to +7.50 cm at the outboard midplane, parallel index 8. The dotted line marks the separatrix. At each radius, statistics use the window’s own joint binormal and time mean, with Jacobian and trapezoidal weights and 100 equally weighted frames. Rows: density RMS / mean density; potential RMS in V / mean electron temperature in eV; population density skewness; signed turbulent electron particle flux, cov(nₑ, vᵣ), with radial E×B velocity from each trajectory’s own potential. Positive flux points outward.
- Bands show ±1 delete-one-block jackknife SE from five 40 µs blocks, omitted when undersampled or unavailable. Drift flags do not remove estimates. CSV ratios are fractions, not percentages; flux is in m⁻² s⁻¹. `*_short` and `*_drift` are sampling flags. Isolated points and their available errors remain visible.
- Crosses below the axes mark missing values, not zero. Nonpositive electron or ion density anywhere in a radius-window blocks that profile sample. Of 544 run–radius pairs, this blocks 17 for MSE and 31 for relative L2 in final cold windows, 16 and 34 at common age, and none warm. Only 10/16 and 7/16 final cold profiles are complete. [Full-profile error bounds](../physics/radial-summary.csv) therefore do not support ranking the losses across all radii.
- A nonpositive mean Tₑ additionally blocks relative L2’s normalized potential at cell 34 in `00048` final cold and `00049` common age. In `00046` at common age, the same cell has a small positive mean Tₑ (0.044 eV): the ratio reaches 18,181%. That is a denominator problem, not an estimate of potential in volts. Large potential ratios use a labeled logarithmic continuation beyond ±100%. No clipping, smoothing or interpolation across gaps.

## Checks and reproduction

The curves use the authenticated terminal diagnostics from both fits. All 2,176 final Gkeyll values and their displayed bands match the previous Figure 11 reference tables. An independent calculation from the stored warm fields reproduced all 4,352 network estimates and their jackknife errors. The cold curves use the recorded window statistics; no model was rerun. Neither model passed the [physical screen](../physics/screen.csv).

From `e1/`, rebuild the figures from the public CSV with `PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -m results.E5.deep-xl.fig11`. To regenerate the table too, supply `--source EVIDENCE LEDGER --dest OUT` with the private verified terminal inputs.

[Dataset](https://doi.org/10.5281/zenodo.20146930) · [Hoffmann et al., Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use. Publication approval and co-authorship remain unconfirmed.
