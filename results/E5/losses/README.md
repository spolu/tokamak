# E5 · Where the XXL forecast becomes unphysical

**The electron error is present on the first step.** With four real input frames, the final XXL model already produces nonpositive parallel electron temperature in **1.108%** of grid samples. Over the full 200 µs continuation the rate is **1.152%**. The first prediction exceeds the nominal 0.113% rate in **all 16** validation cases. Only the full window determines the formal pass.

**Power and transport behave differently.** They track the solver closely with fresh observations but drift under feedback. This suggests two separate tests: target electron moments on one-step predictions, and measure power and signed flux on short free runs. Do **not** make aggregate correction MSE the only added training objective.

This is retrospective analysis of **XXL 1.6M**, not a new loss-trained model. All results reuse saved predictions. The [fresh 1M run](../short/README.md) retains the original loss.

[![Violations by time, radius, reset policy and fluctuation amplitude](onset.png)](onset.png)

## First step versus feedback

The [independent 1 MW clips](../eddies.md) provide a direct control. Same four validation runs, same 100 targets per case (frames 351–450), same XXL checkpoint. Reset uses four true frames before **each** prediction. Free uses four true frames **once**. Their first predictions match exactly. These are not the final archive windows below.

| 400 matched targets | Nonpositive T∥e | Fraction | Nonpositive T⊥e | Power loss | Signed flux loss |
|---|---:|---:|---:|---:|---:|
| Gkeyll | 68 | 0.00123% | 0.00156% | — | — |
| Reset every step | 69,994 | **1.266%** | 0.974% | 0.000080 | 0.000644 |
| Free run | 68,908 | **1.246%** | 0.823% | 0.07976 | 0.03328 |

Each fraction uses all 5,529,600 space–time samples. All four reset sequences and all four free runs fail both electron temperature limits. The close pooled rates do not imply identical cells or a zero effect of feedback in every case. They show that accumulating forecast errors is **not necessary** for this failure. Conversely, scoring one snapshot at a time gives reset/free power loss 0.00859/1.030 and flux loss 0.00228/0.485. Even without averaging over time, the reset task is much easier.

## The outermost radial cell

In the final warm windows, 251,465 of 254,835 parallel electron violations occur in the outer six cells. **Cell 35 alone accounts for 86.7%**. In that cell, 36.0% of space–time samples fail. Across the whole grid, 97.7% of the violations already have nonpositive electron parallel second moment at positive density. Only 7 coincide with the same violation at the same time and position in Gkeyll B. Only 368 occur at a position where B ever violates it.

| Cell 35 · 16 warm windows | Mean electron M2∥ / Gkeyll mean | Mean bias / σ₃₂ | RMSE / σ₃₂ | T∥e violations |
|---|---:|---:|---:|---:|
| Gkeyll B | 1.00 | 0 | 0 | 0.00081% |
| XXL 1.04M | **2.86** | +0.00529 | 0.00645 | 1.115% |
| XXL 1.6M | **0.60** | −0.00113 | 0.00232 | 35.96% |

The earlier checkpoint overpredicts that mean in **16/16** runs; the endpoint underpredicts it in **16/16**. The archived mean is only 0.00285 global field standard deviations. A small global error can change the local sign. The later checkpoint reduces local RMSE by 64% while failing positivity much more often. The earlier checkpoint's high pass count does **not** establish accurate boundary physics. On the separate reset control the predicted mean is **0.50×** Gkeyll.

**Does damping fluctuations fix it?** As an offline sensitivity check, keep each electron moment's instantaneous binormal mean at every radius and parallel position. Multiply its departures from that mean by a common factor. At factors 0, 0.5, 1 and 1.25, the endpoint's T∥e rates are **1.072%, 1.057%, 1.152%, 1.477%**. Even the mean alone fails badly. At 1.04M the same rates are 0.0017%, 0.0030%, 0.0574%, 0.190%. No altered field entered the model or the official scores. This is not a dynamical intervention.

**Severity matters.** Among the endpoint's 254,835 nonpositive T∥e values, the median deficit is 25.9 eV; 190,047 reach 10 eV and 31,599 reach 100 eV. Gkeyll B has 26, 15 and 3 such violations respectively. Small positive densities make temperature ratios ill-conditioned: 40.9% of the endpoint violations have density below 1% of its train32 standard deviation. Keep these samples and report the tails; do not optimize the maximum or divide by density in the admissibility penalty.

## Three loss curves

[![Correction, strict electron violation rates, log power and signed flux across 40 checkpoints](losses.png)](losses.png)

| Sampled targets | Correction × 10⁷ ↓ | Electron part × 10⁹ ↓ | Power ↓ | Signed flux ↓ | Grid passes ↑ |
|---|---:|---:|---:|---:|---:|
| 400k | 5.503 | 115.27 | 0.4494 | 0.2142 | 0/16 |
| 920k | **0.788** | 0.786 | 0.3511 | 0.1854 | 9/16 |
| 1M | 8.389 | 25.264 | 0.3877 | 0.2057 | 0/16 |
| 1.04M | 4.899 | **0.235** | 0.1422 | 0.0539 | **13/16** |
| 1.44M | 4.332 | 5.589 | **0.0772** | **0.0336** | 0/16 |
| 1.6M | 3.880 | 3.653 | 0.0939 | 0.0339 | 0/16 |
| Earlier Gkeyll A | 4.196 | 0.001 | 0.0778 | 0.0455 | 16/16 |
| Target Gkeyll B | 3.943 | 0.001 | — | — | 16/16 |

From **1.04M to 1.6M**, all three mean losses fall: correction **21%**, power **34%**, signed flux **37%**. They improve in 12, 11 and 10 of 16 individual cases respectively; eight improve on all three. Yet T∥e violations rise in **every case**, by **20×** pooled. Electron correction rises **15.5×**. Ions contribute **99.1%** of the final correction. All three raw objectives can improve together while the limiting failure gets worse.

The lowest power and flux losses both occur at **1.44M**. That checkpoint still fails all 16 grid checks. Earlier Gkeyll A is an adjacent window, not a forecast floor. The windows can drift. These descriptive comparisons do not select a checkpoint, establish seed robustness or change the [physical screen](../grid/README.md).

### When do the statistical losses separate?

| Warm prefix · XXL 1.6M | Power loss | Signed flux loss | T∥e rate |
|---|---:|---:|---:|
| 1 step · 2 µs | 0.0027 | 0.0116 | 1.108% |
| 4 steps · 8 µs | 0.0087 | 0.0147 | 1.147% |
| 8 steps · 16 µs | 0.0223 | 0.0201 | 1.162% |
| 16 steps · 32 µs | 0.0406 | 0.0555 | 1.189% |
| 32 steps · 64 µs | 0.0961 | 0.0589 | 1.187% |
| 100 steps · 200 µs | 0.0939 | 0.0339 | 1.152% |

Each row recomputes means over the entire prefix, **not** just the last frame. Errors need not increase monotonically. At the separatrix, median density–radial velocity correlation is +0.339 versus +0.381 for B. Median binormal variance ratios in modes 1–3 / 4–12 are 1.14 / 1.08 for density and 1.19 / 1.21 for radial velocity. Higher amplitude can coexist with weaker alignment. The signed flux objective tests their product, not just amplitudes.

**What to test next.** Keep native one-step MSE. First test a species-balanced admissibility term on real histories. Track both directional electron temperatures, cell-35 signed bias and error in physical moments so raising the mean cannot win by itself. Compare to a positive output parameterization, recognizing that Gkeyll itself has invalid cells. Separately test rollout statistics on training-only windows: 8–16 steps expose discrepancies that a reset loss largely misses. Do not infer optimal horizons, loss weights or training effects from these validation curves.

## Definitions and reproduction

- **Support.** All 40 checkpoints × 16 cases, 100 warm predictions per trajectory. Four true inputs then no resets. A and B are the penultimate and final 100 Gkeyll frames. Same B targets for all checkpoints. Equal case weights; no clipping or omitted runs. Dedicated lead, severity and amplitude analysis at 1.04M and 1.6M. The independent four-case control uses different times and CPU FP32 predictions; no mixing of panels.
- **Admissibility.** [Squared distance to the joint moment cones](../grid/README.md), divided by nine fields and all cells, in train32 standard-deviation units. Electron and ion parts share that denominator. Boundary distance can be zero while strict positivity fails. Count density separately; temperature flags require positive density. Fractions use the entire grid. Evaluate the original six limits per case, not against pooled fractions.
- **Power proxy.** Mean squared natural-log variance ratio across electron density, ion density and potential at cells 5, 12 and 26, midplane z=8. Nine equal terms, positive finite variances required. This is not the 21-test power gate. Auxiliary binormal bands use unweighted per-frame real FFTs on the 24 native samples, excluding DC, with Nyquist counted once.
- **Signed flux proxy.** Mean of three squared differences in turbulent particle flux divided by the respective [fixed site scales](scale.csv) squared. Use the covariance of electron density and radial E×B velocity from each trajectory's own potential, not total species flux. Scale = median absolute earlier-window flux over 220 training runs only. No division by the validation target. Both proxies use joint time and Jacobian/trapezoidal binormal weights. Snapshot versions center each time separately. These are descriptive estimates, not convergence tests.
- **Coverage.** Reuse the saved score records. For the 12 cases across seven checkpoints where a nonpositive site density blocked the original derived diagnostics, recompute these two native proxies directly from the saved fields. They require no division by density. This neither fills missing derived profiles nor changes official pass counts.
- **Sources.** [Field diagnostics](../../../e1/xxl_diagnostics.py) · [reducer](analyze.py) · [plots](plots.py). Private logical sources: `e5/grid-01/warm/`, `e5/train220/xxl-1.6m/warm/`, verified E0 training references and validation tails, and [paired clips](../../../e1/eddies/predict.py). No new inference or test access. Replot from public tables with `python -m results.E5.losses.plots` from the repository root with Matplotlib installed.

[40 checkpoints](checkpoints.csv) · [Overview](overview.csv) · [Prefixes and spectra](prefixes.csv) · [Per lead](time.csv) · [Per radius](radius.csv) · [Boundary moments](boundary.csv) · [Severity](severity.csv) · [Amplitude sensitivity](amplitude.csv)
