# E9 · What predicts turbulent ion transport?

**Local fluctuation amplitudes help predict the next 10–20 µs of separatrix flux.** At 20 µs they cut mean squared error by **9.5% for a small transformer and 5.1% for ridge regression** over local means and gradients. Adding more history or distant radii did not help consistently.

**The clearest spatial pattern points outward.** In 15 of 16 Gkeyll validation runs, velocity fluctuations four cells outside the separatrix correlated more strongly with separatrix flux **14 µs earlier** than 14 µs later. The original FAFT XL 400k reproduced the average order across six outer measurements in its own autonomous forecasts. This is a timing relationship, not evidence that flux caused the fluctuations.

[**Joint E10 + E9 review (PDF)**](../E10/report/TCV-ion-transport.pdf) · [Forecast plan before transfer](https://github.com/spolu/tokamak/blob/ef1a2da48497aca48179a6f3146dfaa54e64f511/results/E9/PLAN.md) · [Pilot delays before transfer](PLAN.md#follow-up--which-side-leads-exploratory) · [Reproduce](../../e9/README.md) · [E10 motivation](../E10/xl/README.md)

## 1 · What is predictable?

[E10](../E10/xl/README.md) found that a slow profile factor times **current** turbulent ion particle flux describes two opposing contributions to ion heat transport. Using old flux lost most of that skill. Here we forecast the missing quantity directly from **Gkeyll observations ending before the target**:

$$G=\langle(n_i-\langle n_i\rangle)(v_E^x-\langle v_E^x\rangle)\rangle.$$

Average jointly over binormal position and the next 5, 10 or 25 frames at the outboard midplane, cell 12 near the separatrix. Positive is outward. G uses **ion** density, unlike the E3 electron turbulent flux. It excludes mean flow and grad-B drift, unlike the full signed ion flux $\Gamma_i$.

Fit on eight pilots, then transfer unchanged to 16 familiar validation simulations. Use only their last 400 µs, at 2 µs cadence. The 126 rolling origins per run give **2,016 overlapping windows**, not independent replicates. Each run has equal weight. The [22 views](PLAN.md#information-and-controls) share origins, targets and training budget. Results below average losses, not predictions, over three transformer seeds. Ridge is a fixed linear control.

![Validation forecast comparisons, stale local inputs and radial correlations](prediction.png)

### 20 µs forecasts

Errors in $10^{20}$ m⁻² s⁻¹. **Skill** is the percent reduction in MSE relative to the pilot mean. **Within** first subtracts each run's own mean from predictions and targets, then compares their squared discrepancy to within-run target variation. This removes agreement on average levels; the means never enter forecasts.

| Information | RMSE | MAE | Skill | Within |
|---|---:|---:|---:|---:|
| Repeat previous 20 µs | 3.599 | 2.776 | −49.8% | −85.7% |
| Previous 100 µs | 2.961 | 2.295 | −1.4% | −23.5% |
| Pilot mean | 2.940 | 2.366 | 0% | 0% |
| Ridge A · means + gradients | 2.741 | 2.191 | 13.1% | 5.0% |
| **Ridge D · A + local amplitudes** | **2.670** | **2.104** | **17.5%** | **8.3%** |
| Transformer A | 2.873 | 2.304 | 4.5% | 2.0% |
| Transformer D | 2.733 | 2.178 | 13.6% | 7.9% |
| Transformer Near · rich local history + neighbors | 2.719 | 2.191 | 14.5% | 9.8% |
| Transformer Both · Near + distant rings | 2.845 | 2.243 | 6.4% | 8.8% |

**The useful predictor is small.** Ridge D uses four local means ($n_e,n_i,T_e,T_i$), their four centered radial gradients, six local binormal RMS amplitudes (the same four fields, potential and radial E×B velocity) and triangularity. It does **not** use density–velocity covariance, past G or power. Its 15-input [formula](local.json) gives almost the same RMSE as the much wider ridge Both (2.663). It beats the pilot mean on 13/16 runs. At 10 µs, within-run skill is 13.0%; at 50 µs it is **−3.8%**, despite 16.3% overall skill.

**Timing matters for the local inputs.** As a post-hoc check, keep ridge D fixed and replace selected inputs with observations from the same run 80 µs earlier. Current amplitudes reduced 20 µs MSE by **15.2%** versus stale amplitudes (14/16 wins). Updating just the potential and radial velocity pair relative to delaying that pair cut MSE by **7.3%** (15/16). Current means and gradients versus stale ones gave 5.8%. These substitutions break correlations between inputs; effects do not add. They are not refitted comparisons or physical interventions. [Delay controls](stale.csv)

**Large events remain difficult.** G exceeded the pilot 90th percentile (12.93) in 159/2,016 windows. Ridge D caught none at that threshold. Transformer Near caught 13.2% on average with a 1.3% false-positive rate; its MAE on these windows was 4.07 versus 5.81 for the pilot mean. There were no G reversals at 20 or 50 µs and only two at 10 µs. No useful G reversal test here.

### What does more information add?

Percent MSE reduction at 20 µs compared with the **left** view. Positive favors adding the input. Last column uses the six origins per run with disjoint target windows. F includes both species’ directional temperatures, flow and shear. R adds observed G and its recent averages. Distances are relative to cell 12.

| Change | Ridge | Transformer | Transformer seeds, range | Disjoint, transformer |
|---|---:|---:|---:|---:|
| A → D · local RMS | +5.1 | **+9.5** | +8.4 to +11.5 | +7.8 |
| F0 → F · four frames vs one | −2.1 | +1.3 | −2.0 to +4.6 | −3.8 |
| R0 → R · add G history | +0.4 | +1.5 | −0.1 to +3.5 | +1.3 |
| F → Fall · all mean profiles | −2.9 | −3.8 | −6.3 to −1.3 | +0.5 |
| R → Near · add ±1–2 cells | +2.5 | +2.9 | −2.7 to +6.8 | +3.5 |
| Near → Both · add ±6–10 cells | +0.3 | −9.5 | −12.2 to −7.8 | +4.5 |
| Stale → Both · current vs 80 µs old distant rings | +2.4 | −6.6 | −7.7 to −4.7 | +2.4 |

- **Local amplitudes:** the transformer improved in 10/16 runs and ridge in 11/16. Both improved on average in each validation geometry and for each sign of triangularity. Not all powers: at 0.5 MW the transformer lost 2.1% and ridge lost 4.4% (four runs). Adding power to R changed MSE little: +0.7% improvement for the transformer, −0.2% for ridge. Source and feedback histories were unavailable.
- **Memory:** no consistent gain from four local frames or adding G history. This does not exclude other memory scales. The median integrated autocorrelation time of instantaneous G was 4.25 µs, versus 16.4 µs for mean ion density and 53.0 µs for mean ion temperature.
- **Distant radii:** not uniformly uninformative. At 20 µs, adding all mean profiles raised transformer within-run skill from 6.6% to 11.1% but **worsened** absolute forecasts. At 50 µs, adding distant rings to Near improved ridge MSE 4.9% but worsened transformer MSE 19.1%. At 10 µs the transformer gained 3.7% overall but lost 12.8% in the high-elongation group. These comparisons cannot rule out nonlocal transport.
- **Full fields:** projecting four complete `moment9` frames onto the pilot input span gave 20 µs RMSE 2.832 for ridge and 4.568 for the small transformer. Same nominal budget, very different input dimension and geometry shift. This does not compare the information limit of 3D fields with that of profiles.

[All scores and subsets](scores.csv) · [Paired contrasts](contrasts.csv) · [Run errors](runs.csv) · [Sampling and scalar controls](diagnostics.json)

## 2 · Which side leads?

**Inside:** on the eight pilots the strongest association between current radial velocity RMS and the *next 20 µs mean* G was two cells inward, at x = 10 (mean within-run Pearson r = 0.42). The same location ranked first on validation: **r = 0.277**, positive in 15/16 runs, versus 0.180 at x = 12 and 0.160 at x = 14. Two cells (6.7 mm) are within the measured velocity half-correlation distance (median 2.38 cells), not a distant predictor.

That association did not give a standalone forecast. An affine rule using x = 10 speed RMS scored 6.7% within runs but **−0.1% overall**. Multiplying by separatrix density gave 0.1% overall. Adding x = 10 RMS to R improved ridge by 1.5% and worsened the transformer by 0.5%. [All radii and histories](lags.csv)

**Outside:** after the forecasts, we asked whether the far side is more often a *later* signal than an earlier one. This exploratory check uses **instantaneous** binormal covariance, not the next-window target. We chose the delays below on pilot runs, recorded them [before checking transfer](https://github.com/spolu/tokamak/commit/1796d4d068d3d04e758b264ae2a0b09db8b2a97e), then compared each against its time reversal. Positive delay means the ring follows G. The heatmaps show the entire scan, not just the chosen points.

![Gkeyll delayed correlations and matched autonomous FAFT ordering](timing.png)

| Fluctuation RMS | Cell | Delay | Mean r | Reversed r | Stronger at chosen delay |
|---|---:|---:|---:|---:|---:|
| Radial velocity | 10 | −8 µs | 0.146 | 0.095 | 10/16 |
| Radial velocity | 16 | +14 µs | **0.186** | **0.008** | **15/16** |
| Radial velocity | 19 | +30 µs | 0.141 | 0.038 | 11/16 |
| Radial velocity | 26 | +40 µs | 0.143 | 0.004 | 12/16 |
| Ion density | 16 | +12 µs | 0.199 | 0.008 | 13/16 |
| Ion density | 19 | +16 µs | 0.137 | 0.013 | 13/16 |
| Ion density | 26 | +22 µs | 0.115 | 0.017 | 11/16 |

The six outer contrasts stayed positive on average in both geometry groups, after removing linear time trends, and with the flux time held fixed instead of the ring time. At x = 16 the velocity contrast rose from 0.179 to 0.185 after detrending (16/16 positive). In 24 other training runs excluded from the E9 fits, the x = 26 density contrast was +0.116 (18/24) and the velocity contrast +0.095 (14/24). Only the outermost of these three downstream sites was available in their reference cuts.

**Interpretation:** compatible with fluctuations moving from the edge into the scrape-off layer. The associations are modest, the exact peaks vary, and common driving or decorrelation could produce time asymmetry. This is neither a measured propagation speed nor proof of one-way coupling. [Time reversal and controls](direction.csv) · [All delays](delays.csv)

## 3 · Does the frozen network show the same pattern?

**Yes on average, not at every radius.** We compared the last 200 µs of each Gkeyll run with its matched autonomous [E3](../E3/README.md) forecast from the original nine-field FAFT XL 400k. Within each trajectory, average the six outer correlation differences above, using the same 60 central flux times in both directions. The mean contrast was **+0.130 for Gkeyll** (13/16 positive) and **+0.121 for FAFT** (14/16). After linear detrending: +0.139 and +0.114. FAFT understated the x = 16 velocity contrast (+0.072 vs +0.197) but preserved the density contrast (+0.217 vs +0.189). This post-hoc statistic tests internal timing, not whether the same event happened in both trajectories. [Matched directions](warm-direction.csv)

![Input gradients, matched phase controls, first-step gates and warm forecasts](faft.png)

**Differentiate through the rollout.** We traced G through one and ten FAFT steps back to the same four observed frames. Cells 10–14 accounted for 91.4% of squared input sensitivity at 2 µs and 54.4% over the next 20 µs; distances ≥6 cells rose from 0.54% to 12.85%. The newest frame still accounted for 92.9% over 20 µs. Gradients depend on the input scaling; several local updates can widen the response without any nonlocal law.

**No unique x = 10 response.** Increasing the newest potential fluctuation there gave a positive 20 µs derivative in 10/16 cases. Its RMS was 1.96 per unit fractional change, inside the 1.47–2.92 range of 16 phase-randomized controls with the same binormal spectrum. Central ±1% edits agreed with the derivative to 0.075% relative RMS. These are network edits, not Gkeyll restarts.

**Two E10 weight probes transfer.** In the first model call, block 1’s binormal DC map ranked first among 42 Fourier gates and block 2 head 9 first among 102 temporal gates, for both horizons. At 20 µs they accounted for 52.3% and 21.9% of squared sensitivity *within their respective gate families*. The DC derivative RMS was 3.25 versus 0.57–1.88 for norm-matched weight rotations. A patch-grid DC component need not be a physical zonal mode. Neither rank proves a dedicated transport circuit. [Sensitivity data](faft.json)

**Forecast check at the common E3 origin.** These are 16 starts, not the rolling scorecard. XL saw 32 training simulations and prescribed power; it is not a matched-budget competitor.

| G RMSE | 10 µs | 20 µs | 50 µs |
|---|---:|---:|---:|
| Pilot mean | 4.283 | 3.146 | **1.670** |
| Equal-window persistence | 5.128 | 4.258 | 2.660 |
| Ridge D | 4.446 | 3.375 | 1.709 |
| Original XL 400k | **1.934** | **2.706** | 3.326 |

XL beat ridge D on 11, 9 and 5 of the 16 cases respectively. At 50 µs it predicted mean G of 6.77 against 9.10. All 16 completed; only 11 passed E3's whole-grid physical screen. We kept all cases. [Warm scores](warm.csv)

## 4 · Other fluxes and limits

At 20 µs, ridge D reduced MSE versus the pilot mean by 33.1% for signed $\Gamma_i$ and 49.9% for conductive ion heat $Q_i$. Within-run skill was only 3.1% and 13.3%. On actual sign reversals relative to the preceding window, it got 45.6% of 241 particle-flux signs and 47.8% of 479 heat signs right. It did **not** resolve the net heat cancellation problem.

This is one pilot geometry group and two validation groups, four powers each, both triangularity signs. Validation informed earlier model development; sealed tests remain untouched. E0 drift flags affected 4/16 flux and 11/16 ion temperature series. Twelve ion temperature series were undersampled. No masking, clipping, outcome-based exclusions or solver changes. Data: Hoffmann et al., [study](https://doi.org/10.1088/1741-4326/ae4eff) · [archive](https://doi.org/10.5281/zenodo.20146930).

**Next test:** on new geometry groups, freeze the six delays and ask whether adding recent separatrix flux improves a forecast of *outer* fluctuation amplitudes over their own local histories. That reverses the prediction question without inferring causality. A closure would also have to evolve its own fluctuation state and maintain profile balances without observed resets. Neither test is complete here.
