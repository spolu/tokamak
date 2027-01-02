# E5 · 32 training runs, from one-step MSE to autonomous physics

**[Four-page report (PDF)](TCV-E5.pdf)** · [All columns (CSV)](fits.csv) · [Six site scores per model](site-errors.md) · [Physical checks](diagnostics.png) · [MSE vs. physics](association.png)

2 January 2027. **Deep XXL relative L2 leads short forecasts. Six-block XXL MSE has the smallest cold edge and separatrix errors among fits with complete site coverage. Only six-block XXL relative L2 passes the warm physics screen.** These are three different fits. Only **one of 512 cold trajectories** passes the whole-grid limits, from XL-D.

## What changes with width?

**[M-D → L-D → XL-D](../e5-scale/README.md).** At fixed 2×2×2 patching, realizability weight 1 and identical ordered draws, +8 µs MSE fell **22.9%** for L-D and **43.3%** for XL-D versus M-D. XL-D improved all six site errors over M-D (16/16 cases each). But inward cold separatrix flux rose from **0 to 1 to 5** cases, and warm stability fell from **5 to 4 to 3**. None passed the warm screen.

## What changes with the objective?

**M222.** Relative L2 (`mf-f`) reduced +8 µs MSE by **12.3%** and warm +200 µs MSE by **18.0%** against MSE (`m222`). But cold Separatrix Error more than doubled, from **0.477 to 1.088** (16/16 each). Radial weighting (`mf-g`) reversed cold particle flux at the separatrix in all 16 cases. None of the six additional M222 fits passed the warm screen. [Eight-fit comparison](../m222/README.md) · [Four losses](../m-fghi/README.md) · [Realizability weights](../m-real/README.md)

**Deep XL.** Switching from MSE to relative L2 reduced the fourth-step error by **25.0%** and improved all three warm site errors. But final cold Separatrix Error increased from **0.478 to 0.591**, and two 5 MW runs reversed their flux. Both models have 16/16 cold separatrix measurements. Architecture, initialization and draw sequence match. One seed cannot establish how reproducible the trade-off is.

| Model-level Spearman ρ vs validation MSE | Edge | Separatrix | SOL |
|---|---:|---:|---:|
| Cold · fits with any support | +0.07 (31) | −0.06 (31) | +0.19 (32) |
| Cold · only fits with 16 usable runs at the site | +0.06 (29) | −0.14 (25) | +0.23 (21) |
| Warm · fits with any support | +0.84 (32) | +0.74 (32) | +0.74 (31) |
| Warm · only fits with 16 usable runs at the site | +0.82 (31) | +0.69 (29) | +0.75 (27) |

**Lower MSE tracks lower warm error more closely than lower cold error.** Each point is a model, not a model–simulation pair. Positive ρ means the metrics rank fits similarly. The fits share data and a seed and differ in more than one training choice. These are descriptive associations, not independent trials or evidence that increasing MSE helps. [Values](correlations.csv)

[![Six site-error scatterplots, separated by cold and warm starts](association.png)](association.png)

## Training and future MSE

All completed E5 train220 terminal fits with paired cold and warm validation at this snapshot. **13.05M updates, 90.6M sampled targets, 1,252.45 optimizer H100-hours**. Count every fit once. Exclude intermediate checkpoints, superseded attempts, preflights, inference-only jobs and the separate train32 studies. The optimizer clock excludes staging, scoring and idle time. These are not billing hours.

C4/C8 = four/eight history frames. B4/B8 = four/eight targets per optimizer update. Uniform draws sample a training simulation, then a target time. The modified mix uses 85% ordinary draws, 10% from the first 100 targets and 5% from the first 20. Six FAFT-zero blocks except Deep XL and Deep XXL (twelve). Ranks count H100s per fit. The two C4 B8 uniform XL fits used different rank layouts. The six additional M222 fits match the MSE control’s initialization and ordered draws. The weight pair used four ranks like the control; F–I used two, changing the reduction order.

| Run | Model | Parameters | C / B | Ranks | Loss | Mix | Comment | Train | Valid | Mean 1–4 | +8 µs |
|---|---|---:|---|---:|---|---|---|---:|---:|---:|---:|
| xxl-d12-relative-b8 | Deep XXL | 191,632,456 | C4 B8 | 8 | Relative L2 | Uniform | Double depth; uniform targets | 0.000844 | 0.002373 | 0.005022 | 0.008766 |
| relative | XXL | 95,958,088 | C4 B4 | 2 | Relative L2 | Uniform | Loss study C | 0.002128 | 0.002461 | 0.006132 | 0.011088 |
| rmse | XXL | 95,958,088 | C4 B4 | 2 | RMSE | Uniform | Per-field RMSE | 0.002123 | 0.002462 | 0.006228 | 0.011409 |
| mae | XXL | 95,958,088 | C4 B4 | 2 | MAE | Uniform | Per-cell absolute error | 0.002150 | 0.002476 | 0.006079 | 0.010904 |
| xl-c8-base | XL | 28,049,704 | C8 B8 | 2 | Relative L2 | Uniform | Context study; two ranks | 0.002296 | 0.002566 | 0.006481 | 0.011772 |
| dxl-relative | Deep XL | 96,005,032 | C8 B8 | 4 | Relative L2 | 85/10/5 | Matched 12-block C8 loss pair | 0.001160 | 0.002602 | 0.005496 | 0.009488 |
| xl-relative-b8 | XL | 28,049,704 | C4 B8 | 4 | Relative L2 | Uniform | Batch study; four ranks | 0.002339 | 0.002609 | 0.006977 | 0.013114 |
| xl-c4-base | XL | 28,049,704 | C4 B8 | 2 | Relative L2 | Uniform | Context study; two ranks | 0.002342 | 0.002612 | 0.006911 | 0.012886 |
| xl-c8-boost | XL | 28,049,704 | C8 B8 | 2 | Relative L2 | 85/10/5 | Context study; two ranks | 0.002316 | 0.002631 | 0.006762 | 0.012364 |
| xl-c4-boost | XL | 28,049,704 | C4 B8 | 2 | Relative L2 | 85/10/5 | Context study; two ranks | 0.002343 | 0.002656 | 0.006846 | 0.012559 |
| xxl-1.6m | XXL | 95,958,088 | C4 B4 | 4 | MSE | Uniform | Original width control | 0.002491 | 0.002887 | 0.008028 | 0.014851 |
| dxl-mse | Deep XL | 96,005,032 | C8 B8 | 4 | MSE | 85/10/5 | Matched 12-block C8 loss pair | 0.001493 | 0.002912 | 0.007053 | 0.012646 |
| xl-3.2m | XL | 28,049,704 | C4 B4 | 2 | MSE | Uniform | Long schedule; deterministic recovery | 0.002575 | 0.002941 | 0.008453 | 0.015870 |
| xl-relative-b4 | XL | 28,049,704 | C4 B4 | 4 | Relative L2 | Uniform | Batch study; four ranks | 0.002746 | 0.002970 | 0.008413 | 0.016090 |
| scale-xl | XL | 28,049,704 | C4 B8 | 4 | MSE + R | 85/10/5 | XL-D; same draws and loss as mo-d | 0.002585 | 0.003011 | 0.008576 | 0.015970 |
| m111 | M | 3,804,681 | C4 B8 | 8 | MSE | 85/10/5 | Native grid; eight ranks | 0.003127 | 0.003269 | 0.011101 | 0.021740 |
| xxl-1m | XXL | 95,958,088 | C4 B4 | 2 | MSE | Uniform | Short schedule | 0.002976 | 0.003307 | 0.009588 | 0.017793 |
| xl-1.6m | XL | 28,049,704 | C4 B4 | 2 | MSE | Uniform | Original duration control | 0.003063 | 0.003386 | 0.009808 | 0.018243 |
| m112 | M | 3,808,722 | C4 B8 | 8 | MSE | 85/10/5 | 1×1×2; evaluation-only recovery | 0.003318 | 0.003468 | 0.011642 | 0.022665 |
| scale-l | L | 9,711,752 | C4 B8 | 4 | MSE + R | 85/10/5 | L-D; same draws and loss as mo-d | 0.003451 | 0.003782 | 0.011525 | 0.021724 |
| m122 | M | 3,596,388 | C4 B8 | 4 | MSE | 85/10/5 | 1×2×2; four ranks | 0.004151 | 0.004306 | 0.013618 | 0.025647 |
| mo-c | M | 3,618,312 | C4 B8 | 4 | MSE | 85/10/5 | Overlapping radial pairs | 0.004175 | 0.004336 | 0.013746 | 0.026016 |
| mo-e | M | 3,618,312 | C4 B8 | 4 | MSE + R | 85/10/5 | Overlapping pairs + realizability | 0.004186 | 0.004353 | 0.014138 | 0.027092 |
| mf-f | M | 3,615,240 | C4 B8 | 2 | Relative L2 | 85/10/5 | 2×2×2; per-field relative L2 | 0.004722 | 0.004770 | 0.013711 | 0.025182 |
| mf-i | M | 3,615,240 | C4 B8 | 2 | MSE + Qi | 85/10/5 | 2×2×2; signed ion heat | 0.004751 | 0.004924 | 0.015374 | 0.028705 |
| m222 | M | 3,615,240 | C4 B8 | 4 | MSE | 85/10/5 | 2×2×2; four ranks | 0.004749 | 0.004926 | 0.015373 | 0.028712 |
| mr-010 | M | 3,615,240 | C4 B8 | 4 | MSE + R | 85/10/5 | 2×2×2; realizability λ = 0.1 | 0.004753 | 0.004931 | 0.015527 | 0.029111 |
| mo-d | M | 3,615,240 | C4 B8 | 4 | MSE + R | 85/10/5 | 2×2×2 + realizability | 0.004752 | 0.004931 | 0.015204 | 0.028172 |
| mr-030 | M | 3,615,240 | C4 B8 | 4 | MSE + R | 85/10/5 | 2×2×2; realizability λ = 0.3 | 0.004754 | 0.004935 | 0.015261 | 0.028328 |
| mf-h | M | 3,615,240 | C4 B8 | 2 | MSE + TV | 85/10/5 | 2×2×2; log temperature variance | 0.004755 | 0.004936 | 0.015330 | 0.028574 |
| mf-g | M | 3,615,240 | C4 B8 | 2 | Radial MSE | 85/10/5 | 2×2×2; radial weighting | 0.006491 | 0.006619 | 0.018348 | 0.032874 |
| mo-fcn3 | M | 3,585,797 | C4 B8 | 4 | MSE | 85/10/5 | Grouped convolution and interpolation; loss spike after 300k | 0.011313 | 0.011266 | 0.030216 | 0.053755 |

**Losses.** R = moment-realizability penalty (weight 1 for `mo-d`, `mo-e`, `scale-l` and `scale-xl`). TV = log temperature-variance discrepancy (weight 1.29657 × 10⁻⁵). Qi = signed ion heat-flux discrepancy (2.41904 × 10⁻⁹). These are training-only terms. `auxiliary_coefficient` in [fits.csv](fits.csv) is blank for objectives without an additive term, including relative L2 and radial MSE. [Formulas and calibration](../m-fghi/PLAN.md)

**Metric definitions.** Regardless of training objective, score squared error in the same nine standardized fields, with training-only scales and equal simulation weights. Train and Valid reset on observed history before each prediction (173,963 and 12,144 origins). Future predictions feed back the model outputs. Mean 1–4 averages +2, +4, +6 and +8 µs over 12,096 validation origins; +8 µs is the fourth step alone. The extra +200 µs column below uses the last frame of one warm trajectory per simulation, not a full scan. [CSV](fits.csv) also gives every short lead, the mean over the 100 warm steps, exact parameter counts, targets, optimizer hours and best-reset checkpoint.

Use the terminal checkpoint throughout, including physics. Both Deep XL fits and FCN3-style had lower reset MSE at 300k updates, but their autonomous trajectories use 400k. All other fits selected their terminal checkpoint. All fits used 400k updates except XL 3.2M (800k) and XXL 1M (250k).

[![Setup, training cost, reset and future MSE](forecasts.png)](forecasts.png)

## Cold and warm site errors

Cold starts use real G₀, standardized null history and subsequent predictions only. Warm starts use the four or eight observed frames before the last 100. Compare the **same final 100 frames** to Gkeyll in both modes. End ages differ between simulations. Common age (800–998 µs) is a separate diagnostic, never part of these six scores.

At the outboard midplane, measure Edge Error (cell 5), Separatrix Error (12) and SOL Error (26). For each site, normalize each absolute difference by the mean absolute Gkeyll value for that quantity over all 16 runs. Average nₑ, Tₑ, Tᵢ, turbulent Γ and conductive Qₑ and Qᵢ equally, then average the usable runs. Dimensionless, not a percentage. Keep negative values and reversed fluxes. A stopped window or any nonpositive species density in 100 × 24 samples blocks the site; it never scores zero.

[![Six site scores and the number of usable cases per fit](sites.png)](sites.png)

[One row per fit](site-summary.csv) · [Same-run comparisons](site-errors.md) · [Window scores](site-errors.csv) · [Per-case scores and exclusions](site-errors-by-run.csv). Across all 32 fits, **no cold run is measurable by every fit at any one of these sites**. Shared warm support is 3/16 at the edge, 2/16 at the separatrix and 0/16 in the SOL. See matched pairs for the [eight M222 losses](../m222/pairs.csv) and [overlap study](../m-overlap/physics/site-pairs.csv). Do not rank incomplete means as if all models had full coverage. The complete-coverage check in the correlations table instead removes models missing any simulation at that site.

## Physics diagnostics

[![Cold and warm grid validity, support, turbulent flux, ion heat, heating response and power checks](diagnostics.png)](diagnostics.png)

- **Grid** checks nonpositive density and directional temperatures over the full trajectory. Profiles require usable densities at all 34 interior midplane radii in the final window. All 1,024 trajectories finished without a numerical stop; this does not imply physical validity.
- **Transport** compares signed turbulent electron particle flux at the separatrix to Gkeyll. Count within ±20% and inward cases, with measurable denominators. Qᵢ sign agreement includes small fluxes. The CSV also gives Qₑ signs and half-flux retention.
- **Heating response** is the mean separatrix Tᵢ difference between 1 and 0.1 MW at 800–998 µs over four fixed shapes. Gkeyll: +59.35 eV. Deep XXL: +13.28 eV. XXL MSE: −2.17 eV. M-D, L-D and XL-D: +1.15, −5.01 and +33.66 eV. M122 and mo-e lack one pair each. `mf-h` lacks two. FCN3-style has no usable pair. No partial averages. This is a comparison of separate runs, not a power step.
- **Warm eligibility** requires reset better than persistence, all 16 stable and all 21 power checks. A dash means unresolved, never 0/21. The sole qualifying model, XXL relative L2 B4, reversed cold flux in 6/16 simulations. The six errors supplement, not replace, the [physical screen](../../E3/setup.md).

**[Overlap study](../m-overlap/physics/README.md).** The penalty raised warm grid passes from 0 to 5/16 on 222 and from 0 to 10/16 on overlapping pairs. Yet cold Separatrix Error rose .477 → .694 on 222 (16 matched cases) and .748 → .928 on overlap (15). None qualified. FCN3-style completed the simulations numerically but gave no complete profile and no measurable cold separatrix. Its missing scores are gaps, not zeros.

**[M222 realizability weights](../m-real/README.md).** For λ = 0, 0.1, 0.3 and 1, warm grid passes were 0, 1, 0 and 5 out of 16. On the 14 cold separatrix cases measurable by all four, errors were 0.472, 0.553, 0.815 and 0.731. Two of those 14 had inward flux at λ = 0.3. The other three fits had none.

## Reproduction and scope

[Evidence reducer](../scorecard.py) · [Site reducer](../site_errors.py) · [PDF and figures](../scorecard_plots.py). From the E1 environment with the repository and E1 on the Python path, run `python -m results.E5.scorecard OUT --fit RUN EVIDENCE RESULT` with one `--fit` per terminal model in CSV order. Include `mo-d` when scoring the scale fits to check both probe layouts, model identities and all 40 draw intervals. Use the verified worker result beside its completion marker, or `-` for the previously verified per-fit ledger beside the evidence directory. Then run `python -m results.E5.scorecard_plots OUT`. Only the latter needs Matplotlib (3.11.2); it rebuilds the plots and PDF from the public CSV alone. No new training, checkpoint downloads, evaluation runs or sealed tests.

[Original E5](../endpoints/README.md) · [Loss study](../norms/README.md) · [Batch](../batch/README.md) · [Startup](../startup/README.md) · [Deep XXL](https://github.com/spolu/tokamak/tree/xxl-deep-2512/results/E5/deep) · [Deep XL](../deep-xl/README.md) · [Patch ladder](../m-patch/README.md)

Gkeyll TCV Miller scan: A. C. D. Hoffmann et al. · [Dataset](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial analysis; publication requires approval and co-authorship.
