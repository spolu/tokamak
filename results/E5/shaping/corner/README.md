# E5 · The 5 MW corner

**Deep XL MSE reaches a persistent, nonphysical low-density state in these free rollouts.** The dark tiles are measured values of the predictions, not missing colors, interpolated fields, or zeros substituted for missing samples. The screenshot selects electron density at cell 1 (−3.50 cm). Its selected case `d0002` is 1 MW; the lower-left **5 MW** case is `d0003`.

[![Fixed-window density, sustained density failure clock, power comparison and aligned electronic temperature failure fractions](onset.png)](onset.png)

## Why the edge is sharp

Two different observables pick out the **same 22 of 255** shapes at 5 MW:

- At the displayed radius, mean predicted electron density below 10 × 10¹⁸ m⁻³ in 1.802–2.000 ms. There is a gap: the 22 low values span 3.11–8.02, the next is 34.72. All 255 tiles have valid density support at this radius.
- Elsewhere in the rollout diagnostics, more than 5% of the 13,824 cells in the full 3D grid have nonpositive electron density for at least 20 consecutive predictions. Search after 200 µs to separate startup, and date the event to the first qualifying frame. The same 22 are selected at 2%, 5% or 10% for either 20 or 50 consecutive frames. These are exploratory thresholds, not changes to the physical screen.

Of those 22, **21** have κ ≤ 1.35 and negative δ: 20 in the connected wedge and one at (1.10, −0.15). One more failure at (1.80, +0.30) is outside the crop. Within the 21, the first sustained excursion ranges from 0.946 to 1.832 ms. Two had crossed by 1.0 ms, 11 by 1.4, 20 by 1.8 and all 21 by 2.0 ms. Every one remained above 5% from that crossing through the last frame. No claim that all other trajectories stay healthy beyond 2 ms.

At κ = 1.10 and δ = −0.60, the 5 MW case crosses at **0.988 ms**, the 1 MW case at **1.866 ms**, and neither lower power crosses. At 1 MW the previous and final inner means are 36.11 and 11.87: its last window mixes two states. At 5 MW both means are 3.76. The apparent boundary is largely a map of **when the rollout fails relative to the averaging window**. A short moving average would not recover the lost state.

## Is Gkeyll doing this too?

Six of the 21 points are original training cases, not new initializations: `00003`, `00007`, `00015`, `00035`, `00039`, `00067`. Use the same 100 frame IDs in each pair. The six windows end between 1.712 and 2.000 ms; only two end at 2 ms. All six show the discrepancy. The other 15 have no paired reference here. Across **all 54** available 5 MW training references, the smallest matched inner density is 35.89 × 10¹⁸ m⁻³.

| Median over six matched pairs | Gkeyll | Deep XL MSE |
|---|---:|---:|
| Electron density, −3.50 cm (10¹⁸ m⁻³) | 36.51 | 3.61 |
| Electron density, +0.17 cm (10¹⁸ m⁻³) | 9.86 | 0.63 |
| Turbulent particle flux, +0.17 cm (10²⁰ m⁻² s⁻¹) | +8.96 | −0.21 |

The 21 stored starts all have positive densities and inner midplane nₑ between 49 and 50 × 10¹⁸ m⁻³. The matched cases rule out a purely new-geometry preparation issue or simply measuring the model beyond the reference endpoint. It is not a held-out evaluation.

## What breaks first?

In all 21 cases, both electron temperature components cross 5% nonpositive cells **before** electron density crosses 5%, by 4–28 µs (median 14 µs). Compare the first single-frame crossings after 200 µs, using the later of the two temperature times. The order also holds at 3%, 7% and 8%. At positive density, the flags test M₀M₂∥ ≤ M₁² and M₂⊥ ≤ 0. This is a grid-wide sequence of warning signs, not evidence that the first faults occur in the same cells or that temperature causes the collapse. In particular these are derived temperatures, not forecast inputs.

In the last 100 frames, the median fraction of nonpositive electron density is **13.0%** across the 21. At the outboard midplane, each loses 4–6 radii to invalid density, always including cells 8–11 just inside the separatrix. Cell 1 and cell 12 stay measurable. At cell 12, 20/21 have weakly inward turbulent flux, versus 0/233 outside the 22 low-density points. The flux is the product of absolute density RMS, radial velocity RMS, and their correlation. The respective medians are 0.146 vs 2.565 × 10¹⁸ m⁻³, 501 vs 1,328 m/s, and −0.334 vs +0.289. These are separate medians, not a factorization of the median flux.

The [linear output layer](../../../../e1/forecast/model.py) does not enforce positive species moments. [Free evolution](../../../../e1/freerun/startup.py) feeds predictions back, while the [numerical stop](../../../../e1/freerun/runner.py) catches nonfinite or extreme standardized RMS, not negative densities. This permits finite but physically invalid trajectories. It does **not** establish why this combination of heating and geometry makes the model susceptible. The most useful next comparison would be to restart from an observed history shortly before the excursion at the same geometry and power, then compare with uninterrupted free evolution.

## Reproduction

[Reducer](../corner.py) · [Counts by power](power.csv) · [Threshold sensitivity](lead.csv). The 21-shape subset was selected on the 5 MW result, so lower-power comparisons on that subset are descriptive. Across all 255 shapes, the sustained-event counts are 3, 5, 15 and 22 with increasing power. A dash in the figure does not imply a whole-grid physical pass.

From the E1 environment with plotting dependencies, run `python -m results.E5.shaping.corner --pilot PILOT_HTML --reused PILOT_REPORT_DIR --fresh DENSE_REPORT_DIR --dest NEW_DIR`. The two report directories contain the respective terminal result ledger and stats from `e5/shaping-pilot-02` and `e5/shaping-dense-01`. The frozen pilot viewer supplies the already paired training measurements. No additional inference, solver runs or held-out measurements.

TCV Miller scan: Antoine C. D. Hoffmann et al. · [Dataset](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use.
