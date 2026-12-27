# E5 · XL context length × startup sampling

**Completed 27 December 2026.** Eight frames with default sampling gave the best short forecasts. Repeating startup examples improved cold particle transport, but did not recover the response to heating. **No fit passed the physical screen.**

[Four-way results](summary.csv) · [C4 flux](c4/flux.png) · [C8 flux](c8/flux.png) · [Heating](heating.csv) · [Forecast curves](progress.png) · [Compute comparison](compute.png) · [Training source](https://github.com/spolu/tokamak/commit/5507d3e42705330446df91607d824f517169da50)

## Does more startup exposure sustain turbulence?

At 800–998 µs, **C8 startup retained at least half the Gkeyll turbulent particle flux at the separatrix in all 16 runs**. Only 11 still met that threshold in the final 200 µs. Seven finished within 20% of Gkeyll. Compared with C4 startup, the extra history helped at κ=1.8 but lost three cases at κ=1.2.

[![C8 signed particle flux, from cold starts at a common age, cold at the end and warm at the end](c8/flux.png)](c8/README.md)

| Cold forecast | C4 default | C4 startup | C8 default | C8 startup |
|---|---:|---:|---:|---:|
| ≥half, 800–998 µs | 8/16 | 12/16 | 10/16 | **16/16** |
| Median absolute flux error, 800–998 µs | 9.21 | 1.76 | 7.89 | **1.30** |
| ≥half, final, κ=1.2 | 0/8 | **8/8** | 1/8 | 5/8 |
| ≥half, final, κ=1.8 | 4/8 | 1/7 | **8/8** | 6/8 |
| Within 20%, final | 1/16 | 8/15 | 2/16 | 7/16 |
| Inward, final | 9/16 | 3/15 | 7/16 | 4/16 |
| All 34 radial cells measurable, final | 8/16 | 9/16 | 7/16 | 10/16 |
| Whole trajectory passes grid limits | 0/16 | 0/16 | 0/16 | 0/16 |

Flux is signed cov(nₑ, vᵣ) at the outboard separatrix sample. Errors in 10²⁰ m⁻² s⁻¹. Half means ≥0.5× the positive Gkeyll value, not accuracy: C8 default exceeded twice the reference in four of eight κ=1.8 final windows. C4 startup lacks a final estimate for `00224` because of nonpositive density. No imputation. Final ages vary; κ, |δ| and simulation duration covary.

- **Sampling at fixed history:** reweighting reduced absolute final flux error in 14/15 measurable C4 pairs and 14/16 C8 pairs. At κ=1.2, C4 startup finished at 86–113% of Gkeyll in all eight cases. C8 startup lost nearly all transport in both 0.1 MW cases and the negative-triangularity 5 MW case.
- **History at fixed sampling:** C8 startup beat C4 startup on absolute flux error in 11/16 runs at common age, but only 6/15 at the end (1/8 at κ=1.2, 5/7 at κ=1.8). With default sampling, C8 beat C4 in just 5/16 at the end, despite lower +8 µs MSE in all 16 runs.
- **Earlier onset does not explain the ranking.** Both C8 fits crossed the density-fluctuation threshold in the same 20 µs bins: 40 µs in 12 runs and 60 µs in four, 20–40 µs earlier than Gkeyll. The threshold is half the reference relative density RMS at 800–998 µs, sustained for two bins. [C4 onset](c4/growth.csv) · [C8 onset](c8/growth.csv)

[![C4 signed flux for the same 16 simulations and windows](c4/flux.png)](c4/README.md)

[C4 analysis](c4/README.md) · [Why κ=1.8 differs](c4/README.md#why-do-the-18-cases-differ) · [C8 analysis](c8/README.md) · [XXL and Deep XXL](xxl/README.md). The earlier XXL MSE and Deep XXL fits retained ≥half the final flux in 16 and 15 cases respectively. None passed the whole cold grid screen. These are historical comparisons, not matched changes to history or sampling.

## Heating response

**The fit with the best common-age particle flux recovered only 17% of the mean ion-temperature response.** Separatrix Tᵢ at 1 MW minus 0.1 MW, in eV, averaged over 800–998 µs within each shape:

| κ, δ | Gkeyll | C4 default | C4 startup | C8 default | C8 startup |
|---|---:|---:|---:|---:|---:|
| 1.2, −0.15 | +47.2 | −0.4 | +20.4 | +42.4 | −15.6 |
| 1.2, +0.15 | +57.9 | +10.4 | +31.2 | +42.0 | +9.6 |
| 1.8, −0.60 | +49.6 | +244.7 | +22.4 | +16.1 | +27.3 |
| 1.8, +0.60 | +82.8 | +91.0 | −16.0 | +47.5 | +18.5 |
| Mean | **+59.3** | +86.4 | +14.5 | +37.0 | +10.0 |
| Mean absolute error | — | 74.6 | 44.9 | **22.3** | 49.4 |

C8 default got all four signs right but underestimated all four responses. Each startup fit reversed one sign. At 200–398 µs, reweighting increased the C8 mean response from +2.7 to +8.9 eV (Gkeyll +24.4); this early gain did not persist. These are contrasts between archived simulations, not controlled kinetic restarts. [All ages and sites](heating.csv)

## Warm transport and physical checks

| Final 100 predictions after observed history | C4 default | C4 startup | C8 default | C8 startup |
|---|---:|---:|---:|---:|
| Median radial particle-flux error | 13.1% | 13.5% | **12.5%** | 16.6% |
| Median radial ion heat-flux error | 37.7% | 37.9% | **32.3%** | 41.4% |
| Ion heat-flux sign matches at separatrix | 9/16 | 12/16 | 13/16 | 12/16 |
| Power checks | 21/21 | 20/21 | 20/21 | 19/21 |
| Warm grid passes | 0/16 | 0/16 | 1/16 | 1/16 |
| Mean correction MSE × 10⁷ | 3.24 | 3.35 | 3.40 | 4.85 |

All four retained ≥half the warm particle flux in all 16 cases. Yet only `00227` passed the warm grid limits for either C8 fit. Both electron temperature components exceeded their nonpositivity limits on every full cold trajectory for all four fits. Reweighting C8 worsened warm radial particle and ion heat errors. These radial scores use the median of 16 full 34-cell relative L1 errors.

Correction MSE measures the smallest change that would put the warm species moments inside the closed physical constraints, in common train32 units. It is diagnostic only. Ion moments account for over 99% of this squared distance in every fit. Violation frequency and distance measure different failures. No correction entered a forecast. [C4 corrections](c4/correction.csv) · [C8 corrections](c8/correction.csv) · [C4 transport](c4/transport.csv) · [C8 transport](c8/transport.csv)

**Shaping and ion-temperature hole.** Warm forecasts matched the sign of 13, 16, 12 and 17 of 24 positive-minus-negative triangularity particle-flux contrasts, in table order. Only four contrasts were resolved. Both startup fits got all four signs, but neither beat a zero contrast on median absolute error over all 24. Only C4 startup recovered the resolved hole in `00252` warm; all four cold results were inconclusive. [C4 shaping](c4/shaping.csv) · [C8 shaping](c8/shaping.csv) · [C4 hole](c4/hole-errors.csv) · [C8 hole](c8/hole-errors.csv)

## Final forecasts · 3.2M targets

**C8 default improved all three validation metrics on all 16 runs relative to C4 default.** Reset MSE fell 1.78%, four-step MSE 6.21% and +8 µs MSE 8.64%, at 59% more optimizer GPU-hours. With startup sampling, the +8 µs benefit of longer history shrank to 1.55% and only 6/16 runs improved.

| Fit | Train reset | Valid reset | Valid/train | Four-step | +8 µs | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|
| C4 default | .002342 | .002612 | 1.116 | .006911 | .012886 | 25.811 |
| C4 startup | .002343 | .002656 | 1.134 | .006846 | .012559 | 25.894 |
| C8 default | **.002296** | **.002566** | 1.118 | **.006481** | **.011772** | 41.011 |
| C8 startup | .002316 | .002631 | 1.136 | .006762 | .012364 | 41.042 |

Every fit reached 400,000 updates. Its last checkpoint minimized all three full validation scores. Reweighting raised C8 reset MSE 2.53% (0/16 improved) and +8 µs MSE 5.03% (1/16). This short-forecast penalty coexists with substantially lower cold particle-flux errors. Full scans cover 173,963 training reset, 12,144 validation reset and 12,096 validation four-step origins. One seed per fit, validation only.

[![Four XL forecast histories and train versus validation monitors](progress.png)](progress.png)

[Scores](progress.csv) · [Paired changes and wins](matched.csv) · [Reducer](compare.py). Lines show fixed monitors. Dots mark full validation. The lower panels compare training and validation reset MSE on fixed windows, not the relative L2 optimization objective.

<details>
<summary>Last preterminal monitor and 2.8M full validation</summary>

### 14:01 CET · fixed monitors at 3.12M targets

C8 has slightly lower reset MSE than C4 at equal exposure (1.51% lower with default sampling, 1.69% lower with startup sampling). At +8 µs the comparison depends on the sampler: C8 has 1.79% higher MSE with default sampling and 1.40% lower MSE with startup sampling. Eight frames cost about 59% more optimizer GPU-hours. These are 256 fixed validation origins, not final scores or autonomous forecasts.

| Fit | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | .002754 | .006510 | **.011818** | 25.165 |
| C4 startup | .002827 | .006746 | .012491 | 25.245 |
| C8 default | **.002712** | **.006493** | .012029 | 39.987 |
| C8 startup | .002779 | .006640 | .012316 | 40.019 |

### Four-way full validation · 2.8M targets

**C8 default leads all three metrics at equal exposure.** With default sampling, eight frames instead of four lowered reset MSE by 1.59% (16/16 runs improved) and +8 µs MSE by 5.80% (10/16). With startup sampling, the reduction at +8 µs was 3.60% (14/16). Both C8 fits used about 59% more optimizer GPU-hours than their C4 counterparts.

| Fit | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | .002699 | .007041 | .012931 | 22.582 |
| C4 startup | .002751 | .007196 | .013173 | 22.656 |
| C8 default | **.002656** | **.006763** | **.012181** | 35.890 |
| C8 startup | .002723 | .007017 | .012699 | 35.925 |

Both C8 fits improved at +8 µs on all 16 runs from 2.4M to 2.8M. Default improved more (23.98% vs 16.00%). Reweighting now raises C8 reset MSE by 2.51% and +8 µs MSE by 4.25%. It wins at +8 µs on just two runs.

The apparent C8 startup advantage at 5 MW reversed. At 2.4M, reweighting lowered mean +8 µs error there by 13.95%. At 2.8M, it raised error by 6.79%, with all four simulations worse. These are short forecasts on four validation cases per power, not a measure of autonomous heating or an independent power scan.

| Power | C8 default +8 µs | C8 startup +8 µs | Change in mean | Startup wins |
|---|---:|---:|---:|---:|
| 0.1 MW | .007351 | .007513 | +2.21% | 0/4 |
| 0.5 MW | .009173 | .009185 | +0.13% | 2/4 |
| 1 MW | .011034 | .011493 | +4.16% | 0/4 |
| 5 MW | .021168 | .022605 | +6.79% | 0/4 |

</details>

### How the comparisons change over training

Full-validation +8 µs MSE change at equal target counts. Negative favors the change named in the column. Parentheses count improvements among 16 paired simulations. Successive checkpoints are not independent replications.

| Targets | C4 → C8, default | C4 → C8, startup | Default → startup, C4 | Default → startup, C8 |
|---|---:|---:|---:|---:|
| 400k | −6.14% (10) | −16.42% (14) | +6.16% (6) | −5.47% (8) |
| 800k | −14.26% (13) | −7.62% (11) | −14.12% (11) | −7.48% (12) |
| 1.2M | −7.35% (15) | +10.36% (4) | +7.06% (4) | +27.53% (0) |
| 1.6M | −18.78% (16) | −3.75% (6) | +30.20% (0) | +54.29% (0) |
| 2.0M | +1.17% (11) | +7.59% (3) | −3.08% (12) | +3.06% (3) |
| 2.4M | +5.76% (7) | −2.04% (8) | +1.86% (3) | −5.66% (5) |
| 2.8M | −5.80% (10) | −3.60% (14) | +1.87% (4) | +4.25% (2) |
| 3.2M | −8.64% (16) | −1.55% (6) | −2.53% (8) | +5.03% (1) |

### Comparable compute · full validation

C4 at 3.2M used less than 1% more optimizer GPU-hours than C8 at 2M. C4 had **28.93% lower +8 µs MSE with default sampling** and **32.79% lower with startup sampling**. All 16 validation runs favored C4 on reset, four-step and +8 µs under each sampler. This is a comparison at similar compute, not at equal exposure or at the same point in the learning-rate schedule.

[![Validation MSE by exposure and optimizer GPU-hours](compute.png)](compute.png)

<details>
<summary>Earlier validations and fixed-monitor comparisons</summary>

## 27 December · 02:41 CET · C4 at 75% of budget

**Default sampling has lower reset MSE at all six full C4 evaluations so far.** Its +8 µs advantage is less consistent: it leads at four of six checkpoints. At 2.4M targets, reweighting increases reset MSE by 1.77% and +8 µs MSE by 1.86%. Default wins 13/16 runs at +8 µs. Both models improved from 2M, reducing +8 µs error by 15.46% (default) and 11.15% (startup).

| Full validation at 2.4M | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | **.002877** | **.008020** | **.015150** | 19.355 |
| C4 startup | .002928 | .008179 | .015432 | 19.418 |

### Exposure vs compute · fixed monitors only

**C4 leads at nearly equal compute.** At 19.35–19.51 optimizer GPU-hours per fit, C4 processed 2.4M targets versus 1.52M for C8. On the same 256 fixed validation origins, C4 had lower +8 µs MSE in all 16 runs under both samplers: 28.19% lower with default sampling and 30.82% lower with startup sampling.

| Fixed monitors | Targets | GPU-hours | Reset | +8 µs |
|---|---:|---:|---:|---:|
| C4 default | 2.40M | 19.355 | .003030 | .015453 |
| C8 default | 1.52M | 19.488 | .003734 | .021520 |
| C4 startup | 2.40M | 19.418 | .003090 | .015923 |
| C8 startup | 1.52M | 19.514 | .003899 | .023016 |

At **equal exposure** (1.52M targets), C8 reduced +8 µs monitor error by 6.38% with default sampling but increased it by 6.38% with startup sampling. These are measured checkpoints, not interpolated estimates. GPU-hours exclude staging and evaluation; the four fits share one node.

## C4 full validation at 2M targets

**The 1.6M startup penalty did not persist.** At 2M targets, C4 startup has 3.08% lower +8 µs MSE than C4 default (12/16 wins) but 0.77% higher reset MSE (7/16 wins). Both fits improve on their own 1.6M checkpoints in all 16 simulations at +8 µs: 23.45% lower aggregate error for default and 43.02% lower for startup.

| Full validation at 2M | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | **.003210** | .009454 | .017921 | 16.126 |
| C4 startup | .003235 | **.009256** | **.017369** | 16.180 |

- **Similar compute, different exposure:** C4 at 2M used about 5% more optimizer GPU-hours than C8 at 1.2M. C4 had 22.93% lower +8 µs MSE with default sampling and 41.43% lower with startup sampling. All 16 simulations favored C4 in each comparison. These are full evaluations.
- **Fixed monitors:** at 1.36M, C8 led C4 by only 0.81% at +8 µs with default sampling and 1.77% with startup sampling. The newer 2.08M C4 monitor again favors default over startup. Neither establishes the final ranking or cold-start performance.

## Full validation at 1.2M targets

**C8 default leads all three forecast metrics at equal exposure.** With default sampling, eight frames instead of four lower reset MSE by 2.34% (16/16 runs improve) and +8 µs MSE by 7.35% (15/16). This costs 59% more optimizer time. With startup sampling, the longer history lowers reset MSE by 1.04% but raises +8 µs MSE by 10.36%.

| Full validation at 1.2M | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | .004013 | .013041 | .025097 | 9.668 |
| C4 startup | .004155 | .013747 | .026870 | 9.705 |
| C8 default | **.003919** | **.012231** | **.023252** | 15.383 |
| C8 startup | .004111 | .014651 | .029654 | 15.405 |

**The C8 sampling result reversed.** Reweighting lowered +8 µs MSE by 7.48% at 800k, then raised it by 27.53% at 1.2M. C8 default now wins all 16 runs at every lead. From 800k to 1.2M, C8 default reduced +8 µs MSE by 25.97%, while C8 startup increased it by 2.05%. Neither evaluation measures autonomous startup or sustained transport.

### Similar compute · fixed monitors only

With **less than 1% difference in optimizer GPU-hours**, C4 processed 60% more targets. On the same 256 fixed validation origins its +8 µs MSE is lower by 20.11% with default sampling (15/16 wins) and 38.29% with startup sampling (16/16). This compares different update counts, not full validation or wall-clock time.

| Fit | Targets | GPU-hours | Reset | +8 µs |
|---|---:|---:|---:|---:|
| C4 default | 1.92M | 15.480 | .003380 | .018586 |
| C8 default | 1.20M | 15.383 | .004125 | .023266 |
| C4 startup | 1.92M | 15.533 | .003447 | .018180 |
| C8 startup | 1.20M | 15.405 | .004292 | .029460 |

## C4 halfway point

**C4 default beats startup sampling on all 16 validation simulations at 1.6M targets.** The gap grows with forecast length. On the same 12,096 four-step origins, startup MSE exceeds default by 3.77% at +2 µs, 7.35% at +4, 17.91% at +6 and 30.20% at +8. All 16 runs favor default at each lead. The reset column below uses the larger set of 12,144 origins.

| Full validation at 1.6M | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | **.003518** | **.011692** | **.023411** | 12.898 |
| C4 startup | .003651 | .014200 | .030482 | 12.942 |

- The +8 µs penalty is 18.92% for the eight κ=1.2 cases and 43.99% for the eight κ=1.8 cases. All nine field averages worsen. The first electron parallel velocity moment accounts for 77.56% of the net increase; the other eight fields together have 33.50% higher MSE.
- Compared with its own 1.2M checkpoint, C4 startup improves reset MSE by 12.11% but worsens +8 µs MSE by 13.44%. The latter is an aggregate: nine individual simulations still improve. The training objective and early-stop criterion do not target the fourth step.
- The 1.6M gap did not persist on the 256 fixed origins. At +8 µs, reweighting raised monitor MSE by 25.92% at 1.6M, lowered it by 14.18% and 19.64% at 1.68M and 1.76M, then raised it by 12.00% at 1.84M. At 1.92M the reweighted monitor is 2.18% lower. These are not new full evaluations.

## Four-way validation at 800k and C4 at 1.2M

**C8 startup has the lowest errors at 800k targets, but C4 default does better at comparable compute.** C4 default reached 1.2M targets in 9.67 optimizer GPU-hours, less than the 10.27 GPU-hours C8 startup needed for 800k. At those checkpoints C4 default has 13.63% lower +8 µs MSE and wins on 15/16 simulations. The runs have different update counts; no interpolation.

| Fit | Targets | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|---:|
| C4 default | 800k | .004722 | .017909 | .036630 | 6.440 |
| C4 startup | 800k | .004764 | .016143 | .031457 | 6.468 |
| C8 default | 800k | .004710 | .016102 | .031408 | 10.253 |
| C8 startup | 800k | **.004647** | **.015030** | **.029058** | 10.268 |
| C4 default | 1.2M | **.004013** | **.013041** | **.025097** | 9.668 |
| C4 startup | 1.2M | .004155 | .013747 | .026870 | 9.705 |

- **Equal exposure:** at 800k, C8 startup reduces +8 µs MSE by 20.67% vs C4 default (12/16 wins). Holding sampling fixed, C8 reduces +8 µs MSE by 14.26% with default sampling (13/16) and 7.62% with startup sampling (11/16). C8 costs about 59% more per target.
- **Startup sampling:** at 800k it lowers +8 µs MSE by 14.12% for C4 and 7.48% for C8. The C8 gain differs by geometry: −16.82% at κ=1.2 and |δ|=0.15 (8/8 improve) but +9.02% at κ=1.8 and |δ|=0.60 (4/8 improve). The geometry parameters vary together.
- **Checkpoint sensitivity:** C4 startup changes +8 µs MSE by +6.16%, −14.12% and +7.06% at 400k, 800k and 1.2M, respectively. At 1.2M only 4/16 improve, and reset MSE rises in all 16. The first electron parallel velocity moment accounts for 87.46% of the net +8 µs improvement at 800k and 71.14% of the deterioration at 1.2M, using differences of field MSEs averaged equally across simulations.
- **Comparable compute within sampler:** C4 at 1.2M vs C8 at 800k uses 5–6% fewer optimizer GPU-hours. C4 reduces +8 µs MSE by 20.09% with default sampling (14/16 wins) and 7.53% with startup sampling (8/16). The comparison uses different exposures and the same validation origins.

## First full four-way comparison

**At 400k targets, C8 default has the lowest reset MSE. C8 startup has the lowest four-step and +8 µs MSE.** Each fit completed 50,000 updates (12.5% of budget). Full validation covers 12,144 reset and 12,096 four-step origins across the same 16 simulations.

| Full validation at 400k | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | .006225 | .023005 | .044999 | 3.215 |
| C4 startup | .006653 | .024385 | .047770 | 3.230 |
| C8 default | **.006086** | .021497 | .042236 | 5.125 |
| C8 startup | .006239 | **.020935** | **.039926** | 5.131 |

- **History:** C8 reduces +8 µs MSE by 6.14% with default sampling (10/16 runs improve) and 16.42% with startup sampling (14/16). This costs 1.59× the optimizer time at equal exposure.
- **Sampling:** reweighting raises reset MSE by 6.87% for C4 and 2.52% for C8. At +8 µs it hurts C4 (+6.16%) but helps C8 (−5.47%), with only 8/16 C8 runs improving. Combined, C8 startup beats C4 default by 11.27% at +8 µs.
- **The sampling result changes with the checkpoint.** On the same 256 fixed origins, C8 startup beats C8 default by 4.48% at +8 µs at 400k, then trails by 15.23% at 480k (.040789 vs .035398). These monitors are not full validation.
- **At similar compute**, the 640k C4 monitors (5.15–5.17 GPU-hours) have lower +8 µs MSE than the 400k C8 monitors (5.12–5.13 GPU-hours) under both samplers: .034514 vs .041517 default and .033401 vs .039657 startup. Different exposures; no interpolation.

Neither evaluation scores the padded startup period. Cold-start stability and transport remain untested.

</details>

All four 10k recovery files passed independent readback, optimizer clock checks and exact offline sampler replay to 20k.

## Design fixed before launch

| Fit | History | Sampling | Draws with padding | Draws containing frame zero |
|---|---:|---|---:|---:|
| `xl-c4-base` | 4 | Default | 12,002 | 16,089 |
| `xl-c4-boost` | 4 | Startup mixture | 43,532 | 58,149 |
| `xl-c8-base` | 8 | Default | 28,087 | 32,040 |
| `xl-c8-boost` | 8 | Startup mixture | 101,843 | 116,378 |

These counts come from serial replay checked against the completed training streams. All four schedules visited all 180,783 eligible targets in 220 simulations. C8 extends the time span of real inputs from 6 to 14 µs at full context. It increases the number of examples containing G₀, not the number of different initial simulations. With C8, frames 1–7 require at least one null slot and targets 1–8 can see G₀. From target 9 onward the cold forecast sees only its own dynamic outputs. Preserve the prescribed geometry and controls at every step.

## Paired draws

Choose the simulation uniformly. The baseline uses the original [XL B8](../batch/README.md) sequence, uniform over targets 1 through the last native frame. In the mixture, each target independently keeps that original draw with probability 85%, draws uniformly from 1–100 with probability 10%, or draws uniformly from 1–20 with probability 5%. These windows overlap. No duplication of stored frames, rescaling of losses, or change to normalization.

| Target age | Default | Startup mixture |
|---|---:|---:|
| 2–40 µs | 80,395 (2.51%) | 291,564 (9.11%) |
| 42–200 µs | 320,216 (10.01%) | 529,321 (16.54%) |
| Later | 2,799,389 (87.48%) | 2,379,115 (74.35%) |

The second RNG draws tickets 0–1999 with seed sequence [17, 1]. Tickets below 1700 keep the draw. The next 200 give each of the first 100 targets two tickets; the last 100 give each of the first 20 five more. Both streams are checkpointed and checked at every recovery boundary against independent serial replay. The simulation IDs and their order match across all four fits. C4 and C8 see identical ordered targets within each sampler. Reweighting trades later exposure for more repetitions of early frames. It does not expose the optimizer to its own predictions.

## Concurrent preflight

All four pairs passed the same initialization, draw, parity, memory and exact next-update recovery checks on 8 × H100 SXM 80 GB. The worker verified 440,000,094,157 input bytes once for all four pairs. An independent controller checked the preflight records before authorizing production. No probe updates enter training.

| Fit | Targets/s | Eval frames/s | Timed peak GiB/rank | BF16 loss discrepancy | Gradient cosine | Max weight drift |
|---|---:|---:|---:|---:|---:|---:|
| C4 default | 68.95 | 163.37 | 6.92 | 0.00407% | 0.999985 | 0 |
| C4 startup | 69.14 | 164.41 | 6.92 | 0.00407% | 0.999985 | 0 |
| C8 default | 43.35 | 109.49 | 12.92 | 0.00125% | 0.999984 | 0 |
| C8 startup | 43.45 | 109.46 | 12.92 | 0.00125% | 0.999984 | 0 |

Throughput is per two-GPU group over 100 updates after eight warmups. The peak covers the timed probe after the separate FP32 parity check. These are engineering measurements, not forecast or stability results. At admission the slowest group projected 25.14 hours including safety allowance, with 34.52 hours remaining on the compute clock.

## Fixed controls and checks

- Six FAFT zero-shift blocks, width 544, 17 temporal heads, 28,049,704 parameters, identical seed-17 initialization. Nine standardized fields, training-only train220 scales, literal zeros **after** normalization for missing history. One-step spatial relative L2 per example per field. No rollout loss, clipping, masking or test access.
- Physical B8 per fit, four examples per GPU, two H100 SXMs per fit. One eight-GPU node, four concurrent pairs. No gradient accumulation. FP32 weights and objective, BF16 autocast, AdamW decay 0.01, 400,000 updates / 3.2M targets per fit, 8,000 warmup updates, peak 0.0003 × √2, cosine to 10% of peak. The earlier XL B8 used four GPUs per fit, so use the new C4 baseline for comparisons.
- Check every initial history through G₄ or G₈, real controls, global draws, FP32 vs BF16 parity, recovery readback, exact next-update replay, memory and timing on all four pairs before production. Discard probe updates. A failed gate does not authorize a smaller batch or a different context.
- Same 32-frame eligibility, reset and four-step evaluation, monitors and [early stopping](../PLAN.md). Recovery and fixed monitors every 10k updates, full validation every 50k, full training reset at termination. Report minimum full reset and actual terminal checkpoint, replay only the latter. Compare at common updates, separately report GPU-hours.
- Score the same 16 validation simulations. Start cold from G₀ only. Score the first 200 µs, common age 800–998 µs, final 200 µs and complete-trajectory validity. Warm: the preceding four or eight real frames, then 100 predictions without resets. Compare the same final timestamps. Use the corresponding observed history for held-input statistics. Keep the [ion-temperature hole](../../E3/hole/README.md), physical limits, 21 power checks, signed transport, scrape-off layer profiles, triangularity contrasts and missing support explicit.
- Track sustained outward separatrix flux, reversals, temperature drift, radial particle and heat errors and the matched 1 vs 0.1 MW ion-temperature difference at common ages. Compare boost minus baseline at each history and C8 minus C4 within each sampler. A lower short-term error alone does not establish improved physical stability. One seed, no independent replication.

## Terminal analysis and archive

All 128 validation trajectories finished without numerical stops: 16 cold and 16 warm per model, 56,960 predictions in total. The [four-way table](summary.csv) uses the complete campaign ledger and reproduces all previously reported C4 measurements. Reference: Hoffmann et al., [Gkeyll TCV scan](https://doi.org/10.1088/1741-4326/ae4eff). The [C8 report](c8/README.md) details support, drift flags and reproducibility.

The private archive `e5/xl-start-01` holds 3,844 objects (83,859,839,596 bytes). The audit matched the terminal ledger to stored object versions and sizes, checked 3,549 smaller artifacts by digest, verified 160 checkpoint links and remeasured the 64 warm trajectories. It did not download all checkpoint and cold prediction bodies.

Production ran 26 December 16:11 to 27 December 14:53 CET. The eight-H100 node parked at 14:54; independent checks confirmed removal of the worker, watchdog, disks, IPs, security groups and temporary watchdog access. Estimated leases €587.23 + €1.24 = **€588.47** against a €1,200 cap, excluding storage and tax. This is not a final invoice. The four optimizer clocks overlap and do not determine the bill.

The [endpoint reducer](endpoint.py) compares default and startup sampling within each history length. Across C4 and C8 it checks the observed G₀, reference clocks, geometry markers and scoring windows, but keeps separate four- and eight-frame warm baselines. It checks the held density and temperatures against the observed traces at all three diagnostic sites. Warm and cold forecasts use the actual terminal checkpoint, not an earlier minimum.

The heating table reports signed 1 minus 0.1 MW ion-temperature differences in eV for each geometry and site. It uses G₁, G₁–G₂₀, G₁–G₁₀₀ and four 100-frame windows from G₁₀₀ through G₄₉₉. These overlapping summaries exclude G₀ and leave a contrast blank if either case lacks a valid value. Blank values preserve missing support. The [C4 readout](c4/README.md) also retains its original per-context tables.

[Configuration](../../../e1/xl_start.py) · [Sampler](../../../e1/forecast/startup.py) · [Replay](../../../e1/freerun/e5_replay.py) · [Training tests](../../../e1/tests/test_xl_start.py) · [Endpoint tests](../../../e1/tests/test_xl_start_endpoint.py)
