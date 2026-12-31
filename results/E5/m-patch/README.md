# E5 · M patch ladder · Better forecasts did not fix autonomous transport

[Study plan](PLAN.md) · [Initial preflight](preflight.md) · [Frozen source](https://github.com/spolu/tokamak/commit/0167f7a7b1391168701fc8b61d02308edd2d00f5)

## 31 December · All four endpoints complete

**Removing spatial pairing improved short forecasts at every step of the ladder. It did not prevent density failures or preserve turbulent particle flux.** Fully native 111 gave the lowest +8 µs MSE. The original 222 control retained the most complete cold profiles and had the lowest median absolute separatrix flux error. No fit qualified physically.

[Forecast curves](progress.png) · [Training and validation](train-valid.png) · [Density support](support.png) · [Signed transport](transport.png) · [Scores](progress.csv) · [Paired changes](matched.csv)

### Full scores at 400,000 updates / 3.2M targets

| Patch x×y×z | Train reset | Validation reset | Four-step mean | +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| 2×2×2 | .004749 | .004926 | .015373 | .028712 | 25.09 |
| 1×2×2 | .004151 | .004306 | .013618 | .025647 | 29.49 |
| 1×1×2 | .003318 | .003468 | .011642 | .022665 | 60.44 |
| 1×1×1 | .003127 | .003269 | .011101 | .021740 | 89.00 |

All four fits selected and replayed the terminal checkpoint. Full reset uses 173,963 training and 12,144 validation origins. Four-step forecasts use 12,096 validation origins. We average standardized errors equally across simulations. Same C4, B8, MSE, seed 17 and startup-weighted draws; one fit per patch. Equal exposure, **not** equal compute. Parameter shapes and GPU reduction order can differ: 222 and 122 used four GPUs each, 112 and 111 eight each.

**112 captured 86.7% of the +8 µs gain from 222 to 111 at 67.9% of 111's optimizer GPU-hours.** The gain fraction is (.028712 − .022665) / (.028712 − .021740), computed before rounding. Removing radial pairing (222 → 122) lowered +8 µs MSE 10.68% (16/16 wins). Removing binormal pairing (122 → 112) lowered it another 11.62% (15/16), at 2.05× the optimizer cost of 122. Removing parallel pairing (112 → 111) gained 4.08% (10/16) at 1.47× the cost of 112. These ordered contrasts do not isolate interactions.

### Cold transport at the final 100 frames

| Fit | Supported radii / 544 | Complete profiles / 16 | Γ within 20% of Gkeyll | Median Γ ratio, measured | Median absolute Γ error, all 16¹ | Warm grid passes / 16 |
|---|---:|---:|---:|---:|---:|---:|
| 222 | 542 | 14 | 7/16 | 86.5% | 2.66 | 0 |
| 122 | 410 | 8 | 3/15 | 149.7% | 5.13–5.50 | 0 |
| 112 | 510 | 10 | 2/14 | 107.4% | 7.48–8.71 | 5 |
| 111 | 365 | 1 | 0/14 | 158.9% | 4.60–5.61 | 0 |

¹ Separatrix turbulent particle flux, 10²⁰ m⁻² s⁻¹. For the median absolute error over all 16 cases, bound each unmeasurable absolute error by zero and +∞, then take the two medians. These are coverage bounds, not confidence intervals. Ratios and within-20% counts use measurable pairs only. No run has a complete final cold profile for all four models. The warm column uses a separate 100-step rollout initialized with four observed frames.

**The 107.4% median ratio for 112 hides opposite failures.** At κ = 1.2, both triangularities and both intermediate powers (0.5 and 1 MW), the magnitude of the final cold flux fell below 0.075% of Gkeyll in all four cases. All four profiles had positive density throughout the measured interior midplane. At κ = 1.8, the six measurable ratios were all high (128–488%); nonpositive density blocked 00225 and 00227. Thus 112 had the largest median absolute error even under the most favorable treatment of missing fluxes.

| 112 run | Γ / Gkeyll at 800–998 µs | Cold final | Warm final | Cold final RMS(δnₑ) / Gkeyll | Cold final RMS(δvᵣ) / Gkeyll |
|---|---:|---:|---:|---:|---:|
| 00045 | 73.1% | 0.00493% | 103.9% | 0.79% | 0.79% |
| 00046 | 120.4% | 0.00537% | 103.8% | 0.83% | 0.73% |
| 00049 | 179.9% | 0.00384% | 80.9% | 0.80% | 0.77% |
| 00050 | 111.9% | −0.07452% | 89.9% | 5.18% | 1.39% |

Both density and radial velocity fluctuations decayed. In 00050 the correlation also reversed (+.389 → −.401). The final Gkeyll flux estimates in 00049 and 00050 carry drift flags. Compute RMS(δnₑ) as `ne × ne_rel` in [transport.csv](transport.csv). The common-age and final windows can overlap and are not independent replicates.

**112 physics.** Support was 515/544 at common age, 510/544 at cold end and 511/544 warm; 11, 10 and 9 complete profiles. Γ was within 20% in 3/16, 2/14 and 9/15 measurable pairs, respectively. All 16 cold trajectories exceeded both electron temperature limits. Five warm trajectories passed the grid limits; only 00047, 00225 and 00227 also passed the midplane and density-ratio checks. Three undefined warm density ratios left all 21 panel power tests unresolved, not 21 measured failures.

- **Heating:** the common-age 0.1 → 1 MW ion-temperature changes were +4.75, +28.42, +3.83 and −4.82 eV, mean **+8.04 vs +59.35 eV** in Gkeyll. At least one estimate on either side carries a drift or undersampling flag in every geometry.
- **Heat:** at cold end, 112 matched the sign of conductive ion heat flux in 6/14 pairs. Median absolute errors were 1.73 kW/m² for ions and 9.41 for electrons. In 00252 it missed the resolved ion-temperature dip: cell 15 minus cell 10 was −16.05 vs +7.94 eV. Warm, +0.90 eV was inconclusive.
- **Stripes:** two of 16 common-age minima fell below 0.5, both at odd start 33 (00224: .497; 00227: .487). The outer shoulder at cell 35 rose to 6.31 and 7.66 × 10¹⁸ m⁻³, versus 1.92–2.60 across cells 33–34. Neither was an isolated stripe at 22–23. No 112 cold-final or warm minimum fell below 0.5; R(22) stayed above .983 in all three windows.

### Recovery and monitor check

An automatic system upgrade restarted the split job service during the final 112 validation, after the 400k checkpoint and monitor were durable. The restarted service lacked its consumed one-use access file. The [evaluation-only recovery](https://github.com/spolu/tokamak/commit/287723935d82fdaa7c57f29821f6e42d39a02384) used the same worker, [training revision](https://github.com/spolu/tokamak/commit/b4e60900f897904a189559e56c74424c4883cef4) and eight-rank layout. It verified all 236 inputs and the checkpoint, reproduced the monitor exactly, then ran full scoring and the 32 terminal rollouts. **Zero additional optimizer updates.** The original full-scan wall time and peak training allocation remain unknown. Optimizer time comes from the original checkpoint.

| Fixed monitors at 3.2M targets | Train reset | Validation reset | Four-step mean | +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| 2×2×2 | .004747 | .005056 | .015717 | .029696 | 25.09 |
| 1×2×2 | .004149 | .004453 | .013615 | .025471 | 29.49 |
| 1×1×2 | .003305 | .003617 | .011732 | .022782 | 60.44 |
| 1×1×1 | .003109 | .003432 | .011429 | .022750 | 89.00 |

On these 256 fixed validation origins, 111 has 0.14% lower +8 µs MSE than 112, with lower error on 7/16 simulations. These monitor scores do not replace the full evaluation or establish equivalent physics.

## 31 December · Fully native improves forecasting but loses transport fidelity

**At 3.2M matched targets, 111 cuts +8 µs MSE by 24.28% versus 222, yet misses final cold separatrix flux by more than 20% in every measurable case.** Only one of 16 final cold profiles retains positive density at all 34 radii. Removing all patch boundaries did not make these rollouts physically reliable.

Versus 222, 111 reduced reset, four-step and fourth-step MSE by 33.64%, 27.79% and 24.28% (16/16 simulations each), at 3.55× the optimizer GPU-hours. The electron first parallel moment accounts for 77.4% of the mean fourth-step improvement. Versus 122, 111 reduced fourth-step MSE by 15.23% (15/16).

[Forecast curves](progress.png) · [Train versus validation](train-valid.png) · [Density support map](support.png) · [Signed transport](transport.png)

### Native cell failures are widespread, not a deep two-cell stripe

Each fit finished all 12,640 cold and 1,600 warm predictions without a numerical stop. **Zero of 64 cold trajectories and five of 64 warm trajectories passed the whole-grid limits.** All 16 native cold trajectories exceeded each of the six limits: electron and ion density, parallel temperature and perpendicular temperature. Temperature violations count only where that species has positive density. Eight native warm runs lacked a valid density ratio at the diagnostic sites, so the 21 complete-panel power tests remain unresolved.

| Fit | Whole cold grid: nonpositive nₑ / nᵢ | Final cold interior midplane: nonpositive nₑ / nᵢ | Blocked radii / 544 | Complete profiles / 16 |
|---|---:|---:|---:|---:|
| 222 | 496,634 / 724,494 | 26 / 0 | 2 | 14 |
| 122 | 3,781,179 / 2,533,958 | 34,632 / 6,485 | 134 | 8 |
| 112 | 209,689 / 593,124 | 498 / 100 | 34 | 10 |
| 111 | 2,395,619 / 1,549,462 | 2,252 / 1,645 | 179 | 1 |

Counts are cell-frame violations, not unique cells. Whole cold grid: 174,735,360 samples per species. Final midplane: 16 runs × 34 radii × 100 frames × 24 binormal positions. **111 had fewer bad samples than 122 but spread them across more radii.** One violation blocks a radius-window. The only complete native final profile was 00254. At common age, 111 supported 304/544 radii and 0/16 complete profiles; warm, 391/544 and 3/16.

No native window had an ion pair contrast below 0.5. Minimum ratios were .871 at common age, .634 at cold end and .879 warm; R(22) stayed above .955. Even the patched M control did not reproduce the original Deep XL stripe at 22–23. This panel cannot establish that unpatching cures the dense-grid failure.

### Native particle and heat flux

![Signed particle, electron heat and ion heat fluxes by simulation and window](transport.png)

| Native window | Γ measured | Within 20% | Above 120% | Inward | Median Γ ratio | Ion heat sign matches |
|---|---:|---:|---:|---:|---:|---:|
| Cold, 800–998 µs | 14/16 | 3/14 | 11/14 | 0/14 | 197.3% | 5/14 |
| Cold, final 100 | 14/16 | 0/14 | 13/14 | 1/14 | 158.9% | 6/14 |
| Warm, final 100 | 16/16 | 1/16 | 15/16 | 0/16 | 140.0% | 10/16 |

Nonpositive density blocks separatrix measurements in 00047 and 00227 at common age and 00048 and 00255 at cold end. The missing outcomes remain unknown. In the 14 measurable final cold pairs, median conductive ion heat flux was **+6.26 vs −1.22 kW/m²** in Gkeyll; electron heat was +19.87 vs +18.37. The median absolute errors were 6.10 and 3.92 kW/m² respectively. Four native ion heat estimates and three references carried drift flags.

**Excess turbulence, not uniform decay.** At cell 12, Γ = RMS(δnₑ) × RMS(δvᵣ) × corr(nₑ, vᵣ). Across those same 14 pairs the median native/reference ratios of these factors were 1.17, 1.71 and .84. These are separate medians, not factors of the median flux ratio. In 00045 the correlation changed from +.447 to −.039 and velocity RMS fell to 34% of reference; flux fell to −1.56% of reference. The predicted correlation was undersampled. Three native and five reference fluxes carried drift flags.

**Heating.** The 0.1 → 1 MW separatrix ion-temperature change at 800–998 µs was −4.75, −2.21, +32.01 and −12.93 eV in ascending κ then δ order. Gkeyll gave +47.15, +57.90, +49.56 and +82.78 eV. Native mean **+3.03 vs +59.35 eV**. Three of four native contrasts and three of four Gkeyll contrasts include a drifting or undersampled estimate. Each geometry has a flag on at least one side. In 00252 Gkeyll resolved a final ion-temperature dip (+7.94 eV from cell 10 to 15); native had nonpositive ion density in the cold diagnostic and an inconclusive warm dip (+1.53 eV).

[Transport and sampling flags](transport.csv) · [Grid violations](violations.csv) · [Ion-temperature dips](holes.csv) · [Density and flux by run](rollouts.csv) · [Screens](screens.csv) · [Reducer](transport.py)

`B` is Gkeyll and `C` is the model. The site table uses cell 12, z = 8. Densities in m⁻³, temperatures in eV, radial velocity RMS in m/s, turbulent flux in m⁻² s⁻¹ and conductive heat fluxes in W/m². Relative RMS and correlations are dimensionless. `se` is a five-block jackknife standard error, `short` and `drift` are sampling flags, `gap` explains unavailable values. No flagged estimates removed. In the grid table `cold` covers the entire trajectory; `age` and `tail` are subsets that can overlap, not additional predictions.

## Earlier checkpoints and experiment log

The entries below describe what was available at each checkpoint. The final figures and linked CSVs include all four completed fits.

### Interim full validation · all four fits matched at 2.8M targets

**The 112 fourth-step error recovered.** At 2.8M targets, 112 reduces +8 µs MSE by 30.01% versus 222, with lower error in all 16 simulations. It achieves 84.7% of the absolute error reduction from 222 to 111 using 68.0% of the optimizer H100-hours of 111. These are short forecasts, not evidence of physical stability. The 112 autonomous results above use 3.2M targets.

| Patch | Reset, +2 µs | Four-step mean | +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|
| 2×2×2 | .005105 | .018105 | .035750 | 21.94 |
| 1×2×2 | .004461 | .015687 | .030778 | 25.79 |
| 1×1×2 | .003606 | .012739 | .025021 | 52.96 |
| 1×1×1 | .003373 | .011703 | .023085 | 77.88 |

From 2.0M to 2.4M to 2.8M targets, 112 fourth-step MSE fell from .040816 to .025114 to .025021. All 16 simulations improved from 2.0M to 2.8M; the electron first parallel moment accounted for 88.0% of the mean reduction. At 2.8M, removing binormal pairing (122 → 112) reduced +8 µs error by 18.70% (14/16 wins). Removing parallel pairing too (112 → 111) reduced it by another 7.74% on average, but only 9/16 simulations improved.

### Earlier comparison · all four fits matched at 2.0M targets

**Removing binormal pairing (122 → 112) reduced reset MSE by 18.60% in the mean, with all 16 simulations improving. The +8 µs advantage did not hold.** At 1.2M and 1.6M targets, 112 beat 122 at +8 µs by 7.49% and 11.73% respectively. At 2.0M it trailed by 0.77%, with eight wins apiece. Removing the remaining parallel pairing (112 → 111) reduced +8 µs MSE by 19.72% at 2.0M, with 16 wins.

| Patch | Reset, +2 µs | Four-step mean | +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|
| 2×2×2 | .005735 | .020253 | .040043 | 15.69 |
| 1×2×2 | .005070 | .019894 | .040506 | 18.33 |
| 1×1×2 | .004127 | .018772 | .040816 | 37.94 |
| 1×1×1 | .003871 | .015658 | .032768 | 55.66 |

From 1.6M to 2.0M, 112 reset MSE fell 9.22%, but fourth-step MSE rose 10.29% (.037008 → .040816). The electron first parallel moment contributed +.004474 to the nine-field mean; the other eight fields together offset .000666. The four κ = 1.8, δ = +.60 runs improved by 22.71% at +8 µs while the other twelve worsened by 20.84%. All 16 count.

At 2.08M targets the fixed 256-origin +8 µs monitor fell to .033521 from .040532 at 2.0M. That is not another full validation.

## 31 December · Removing radial pairing improves forecasts but hurts cold rollouts

**At 3.2M targets, 122 beats 222 on all three forecast metrics in all 16 simulations. In autonomous cold runs, however, the number of final radial measurements blocked by nonpositive density rises from 2 to 134 of 544.** Neither fit passes the whole-grid limits on any cold or warm trajectory. Both completed all 32 trajectories without a numerical stop.

| Terminal fit | Full train reset | Full validation reset | Four-step mean | +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| 2×2×2 | .004749 | .004926 | .015373 | .028712 | 25.09 |
| 1×2×2 | .004151 | .004306 | .013618 | .025647 | 29.49 |
| Change | | −12.58% | −11.42% | −10.68% | +17.52% |

Both selected and replayed the 400k-update checkpoint. Four H100s per fit, identical ordered startup-weighted B8 draws, seed 17. Different parameter shapes mean different initial weights. These are paired outcomes from one seed, not a population estimate.

### Density support and transport

![Where density blocks measurements, by window, model, simulation and native radius](support.png)

| Window | Fit | Supported radii | Complete profiles | Γ within 20% | Γ > 120% | Minimum ion pair ratio |
|---|---|---:|---:|---:|---:|---:|
| Cold, 800–998 µs | 222 | 541/544 | 13/16 | 7/16 | 5/16 | .509 |
| | 122 | 467/544 | 12/16 | 1/15 | 11/15 | .561 |
| Cold, final 100 | 222 | 542/544 | 14/16 | 7/16 | 3/16 | .360 |
| | 122 | 410/544 | 8/16 | 3/15 | 11/15 | .574 |
| Warm, final 100 | 222 | 542/544 | 14/16 | 8/16 | 8/16 | .866 |
| | 122 | 513/544 | 12/16 | 10/16 | 6/16 | .870 |

**A better two-cell contrast is not a physical repair.** No 122 window crossed the exploratory 0.5 threshold. Yet all 21 cells from 14 through 34 lost density support in each of 00252–00254 in the final cold window. Across the 16 final windows, 122 produced 34,632 nonpositive electron and 6,485 nonpositive ion samples at interior midplane radii, versus 26 and zero for 222. Counts are individual species-cell-frame violations, not distinct failed simulations. The 222 control did not reproduce the original Deep XL failure at cells 22–23 either.

Γ is signed turbulent particle flux at cell 12 relative to the matching Gkeyll window. For 122, nonpositive density in 00224 blocks that cell in both cold windows: each 15-run denominator leaves one **unknown**, never a success or a zero. This also prevents a four-geometry heating mean. The supported 1 MW minus 0.1 MW ion-temperature contrasts at 800–998 µs are 13.56, 68.74, missing and 14.74 eV for 122 versus 47.15, 57.90, 49.56 and 82.78 eV in Gkeyll (ascending κ, then δ). Warm Γ agreement improved, but 00254 lacked a valid warm density ratio, so none of the 21 complete-panel power tests could be scored for 122. The missing scores are not measured power failures.

[Per-run diagnostics](rollouts.csv) · [Physical screens](screens.csv) · [Density support PNG](support.png) · [Reducer](rollouts.py)

### Earlier interim forecasts

At 2.8M targets the fully native model reached .003373 reset, .011703 four-step mean and .023085 at +8 µs, a 35.43% reduction at +8 µs versus 222 (16/16 wins). The first full 112 scan at 400k targets gave .007834, .030865 and .059212, respectively.

## 30 December · First autonomous results · 2×2×2

**All 32 rollouts finished. None passed the whole-grid physical limits.** The 400k-update control completed 12,640 cold and 1,600 warm predictions. Both starts exceeded the electron parallel-temperature violation limit in all 16 simulations. Warm rollouts met 15/21 power checks. Full training reset MSE was .004749 over 173,963 origins, versus .004926 on validation (+3.72%). Verified the 958 fit objects against the per-fit upload ledger, including 40 checkpoint links. Other fits on this host are still in progress.

| Window | Complete density support, 34 radii | Γ ≥ half of reference | Γ within 20% | Median Γ ratio | Ion contrast below 0.5 |
|---|---:|---:|---:|---:|---:|
| Cold, 800–998 µs | 13/16 | 13/16 | 7/16 | 106.6% | 0/16 |
| Cold, final 100 frames | 14/16 | 12/16 | 7/16 | 86.5% | 1/16 |
| Warm, final 100 frames | 14/16 | 16/16 | 8/16 | 119.2% | 0/16 |

Γ is turbulent particle flux at the first open midplane cell. All 16 ratios were measurable in every window, none inward. In the final cold window, nonpositive densities blocked cell 34 in 00048 and 00051. The mean separatrix ion-temperature increase from 0.1 to 1 MW at 800–998 µs was only **2.72 eV vs 59.35 eV** in Gkeyll across the four validation geometries.

**One low contrast, not an isolated stripe.** At κ = 1.8, δ = +0.60 and 1 MW (00254, G459–558), the minimum two-cell ion contrast was 0.360 at cells 2–3. However, mean ion densities across cells 0–5 were 7.41, 7.10, 6.44, 7.28, 31.02 and 30.38 × 10¹⁸ m⁻³. The first four cells were all low. The high outer shoulder at cell 4 drove the ratio down. The pair remained positive on the midplane. R(22) was 0.995; no severe contrast at 22–23 in any window. No Gkeyll reference window crossed 0.5. This small validation panel does not test the original dense Deep XL grid.

### 2.8M matched targets · 222 and 122 only

Removing radial pairing reduces +8 µs MSE by 13.91% (.035750 → .030778, 13/16 wins) at 350k updates. This is not a terminal comparison.

## 30 December · Patched control reaches 3.2M targets

**222 finished all 400,000 optimizer updates.** Its final full validation MSE was .004926 for reset, .015373 for the four-step mean and .028712 at +8 µs. The last checkpoint had the lowest error on all three metrics across eight full validations. Training averaged 141.71 targets/s on four H100s, using 25.09 optimizer H100·h. The original eight-GPU probe on the same host measured 145.04 targets/s over 100 updates. These scores exclude the superseded eight-rank training attempt. They do not measure free-running stability or stripes.

### Matched at 2.0M targets

**Fully native beats both alternatives on all three metrics in all 16 validation simulations.** Its +8 µs MSE is 18.17% lower than 222, at 3.55× the optimizer GPU-hours. Roughly 75% of that mean gain comes from the electron first parallel moment.

| Patch | Reset, +2 µs | Four-step mean | +8 µs | +8 µs change vs 222 | Lower on | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|---:|
| 2×2×2, restarted | .005735 | .020253 | .040043 | — | — | 15.69 |
| 1×2×2 | .005070 | .019894 | .040506 | +1.16% | 11/16 | 18.33 |
| 1×1×1 | .003871 | .015658 | .032768 | −18.17% | 16/16 | 55.66 |

### Matched at 2.4M targets · 222 and 122 only

Removing radial pairing now reduces reset MSE 11.78% (.005283 → .004661), four-step mean 8.36% (.016472 → .015095), and fourth-step MSE 6.90% (.030711 → .028593, 14/16 wins). The +8 µs ordering has changed more than once. Compare at the same target count; 111 has not reached this full scan and 112 is queued.

[Validation curves](progress.png) · [Train versus validation](train-valid.png) · [Scores](progress.csv) · [Paired changes](matched.csv)

## 30 December · Full validation at 1.6M targets

**Fully native now beats the restarted 222 control by 14.2% at +8 µs. Removing radial pairing alone improves one-step error on every validation run but makes mean +8 µs error 7.6% worse.** This reverses the radial-only lead at 800k and 1.2M. None of these short forecasts tests whether the stripe disappears.

| Patch | Reset, +2 µs | Four-step mean | +8 µs | +8 µs change vs 222 | Lower on | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|---:|
| 2×2×2, restarted | .006288 | .020567 | .038948 | — | — | 12.55 |
| 1×2×2 | .005583 | .021071 | .041924 | +7.64% | 7/16 | 14.66 |
| 1×1×1 | .004268 | .016543 | .033432 | −14.16% | 15/16 | 44.52 |

At 200,000 updates, removing radial pairing cuts reset MSE 11.2%. At +8 µs the four κ = 1.8, δ = +0.60 simulations instead average .044646 for 122 versus .030544 for 222. The other twelve average .041016 versus .041749. The largest increase is at 5 MW (.056765 → .102413). These are descriptive splits; all 16 count in the score.

## 30 December · Full validation at 1.2M targets

**All three fits improved, but the patched control narrowed the +8 µs gap.** Removing radial pairing alone now reduces fourth-step MSE by 4.67%, down from 14.92% at 800k. Fully native reduces it by 6.33%, down from 19.29%. Its one-step advantage remains about 30%.

| Patch | Reset, +2 µs | Four-step mean | +8 µs | +8 µs change vs 222 | Lower on | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|---:|
| 2×2×2, restarted | .006939 | .022296 | .041485 | — | — | 9.41 |
| 1×2×2 | .006133 | .020872 | .039548 | −4.67% | 13/16 | 10.99 |
| 1×1×1 | .004861 | .019433 | .038859 | −6.33% | 13/16 | 33.35 |

At 150,000 updates, native beats 122 by 1.74% at +8 µs (11/16 runs), using 3.04× the optimizer GPU-hours. One seed per model. The 112 fit is still queued. Short forecasts do not establish whether the density stripes disappear in autonomous rollouts.

## 30 December · Full validation at 800,000 targets

**Removing radial pairing alone cuts fourth-step MSE by 14.9% versus the restarted control. Fully native cuts it by 19.3%.** This is the second full validation, a quarter of the planned exposure. At the first one (400k targets) neither variant beat the restarted control at +8 µs.

| Patch | Reset, +2 µs | Four-step mean | +8 µs | +8 µs change vs 222 | Lower on | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|---:|
| 2×2×2, restarted | .008101 | .032358 | .065790 | — | — | 6.27 |
| 1×2×2 | .007213 | .028251 | .055973 | −14.92% | 14/16 | 7.31 |
| 1×1×1 | .005692 | .025473 | .053097 | −19.29% | 16/16 | 22.15 |

The radial change captures 77% of the absolute mean +8 µs improvement from 222 to 111 at this checkpoint, using 33% of native optimizer GPU-hours. Native beats 122 by 5.14% on average but only on 7/16 simulations. The 112 fit has not started: these comparisons cannot separate the remaining two axes. The fourth-step gains primarily reflect the electron first parallel moment, not a density or transport test.

![Validation by targets and optimizer GPU-hours](progress.png)

[Scores](progress.csv) · [Paired changes and wins](matched.csv) · [Reducer](compare.py)

### Training versus validation

![One-step training and validation MSE and relative gap by patch size](train-valid.png)

At the 3.2M-target monitor, validation MSE exceeds training MSE by 6.51% for 222, 7.34% for 122, 9.43% for 112 and 10.41% for 111. Full scans at 3.2M give gaps of 3.72%, 3.74%, 4.52% and 4.53%, respectively. Monitor gaps and full-scan gaps use different samples.

[Plot code](train_valid.py) reads the `monitor` rows of [progress.csv](progress.csv). Lines compare the same one-step standardized MSE at fixed checkpoints, not the loss of recent optimization batches. Each monitor averages 16 fixed origins per simulation: 3,520 training and 256 validation origins. Diamonds show full validation (12,144 origins). Only the terminal checkpoint gets a full training scan.

All current curves exclude the retired eight-rank 222 attempt. Compare full scores only at identical exposure: every 50,000 updates, same ordered B8 samples, 12,144 reset and 12,096 rollout origins, equal simulation weights. The GPU-hour axis counts only optimizer time multiplied by the number of ranks per fit. Monitors use 256 fixed validation origins and are not selection scores. One seed, no independent replications.

## 30 December · Concurrent 4+4 admission

**Measured rates project 7.25 hours of optimizer wall time for the pair, down from 12.64 hours sequentially (−42.6%).** This compares two complete schedules from scratch. It excludes the superseded run, transition, evaluation, checkpoint uploads and terminal replay. It is not a measured cost saving.

| Patch | GPU group | Targets per rank | Train targets/s | Eval frames/s | Projected optimizer h |
|---|---|---:|---:|---:|---:|
| 2×2×2 | 0–3 | 2 | 147.05 | 1,107.72 | 6.04 |
| 1×2×2 | 4–7 | 2 | 122.53 | 592.15 | 7.25 |
| 1×1×2 | 0–7 afterward | 1 | 123.04 | 598.44 | 7.22 |

Timed 100 updates after eight warmups on the same host. The first two measurements ran concurrently. The previous eight-GPU standalone rates on this host were 145.04 and 136.54 targets/s respectively. Each new probe reproduced its prior initialization, passed FP32/BF16 parity and recovered the next update exactly. All probe updates are excluded from training. The two-stage projection including allowances is 18.93 hours against 26.66 hours remaining at admission. GPU counts affect optimizer GPU-hours and reduction order, not the global batch or training draws.

## 30 December · First full validation · Original eight-GPU comparison

**At 400,000 targets native reduces one-step MSE by 27.3%, but not fourth-step MSE.** Both runs used all eight GPUs per fit, physical B8 and the same ordered targets. Full validation covers 12,144 reset and 12,096 four-step origins across 16 simulations. Each simulation has equal weight.

| Standardized MSE | Original 2×2×2 | 1×1×1 | Native change | Native lower |
|---|---:|---:|---:|---:|
| Reset, +2 µs | .010414 | .007571 | −27.30% | 16/16 |
| Four-step mean | .036375 | .033973 | −6.60% | 12/16 |
| Fourth step, +8 µs | .068109 | .069131 | +1.50% | 8/16 |

Optimizer time through 50,000 updates: 2,826 seconds patched versus 4,956 native. These are interim forecasts, not terminal rollouts. No conclusion yet about stripes, physical validity or transport.

### In-place change of training layout

After 51,000 updates we retired the original eight-rank 2×2×2 training process to test a more efficient allocation on the same node. All 123 objects from that attempt are retained, including the 50,000-update checkpoint and full scores. The last 1,000 updates are logged, not checkpointed. **All 2×2×2 results below refer to that superseded run.**

[New layout](https://github.com/spolu/tokamak/commit/b4e60900f897904a189559e56c74424c4883cef4): train fresh 2×2×2 and 1×2×2 models concurrently on disjoint four-GPU groups with two targets per GPU. Then 1×1×2 uses all eight GPUs. Uninterrupted 1×1×1 continues separately. Keep the two 2×2×2 histories distinct, including in compute accounting.

## 30 December · Matched fixed monitors through 240,000 targets

**Native reduced one-step error on every validation run at each of the first three trained monitors. The fourth-step comparison remains close and changes direction.** These are 256 fixed validation origins per model and checkpoint, not full validation or autonomous physical checks.

| Targets | Reset 222 / 111 | Native change | Four-step 222 / 111 | Native change | +8 µs 222 / 111 | Native change |
|---:|---:|---:|---:|---:|---:|---:|
| 80k | .024785 / .021941 | −11.47% | .065966 / .063344 | −3.97% | .108949 / .107306 | −1.51% |
| 160k | .016895 / .013404 | −20.66% | .047150 / .046299 | −1.80% | .080532 / .083755 | +4.00% |
| 240k | .013450 / .010394 | −22.72% | .042582 / .039904 | −6.29% | .075847 / .075628 | −0.29% |

222 denotes 2×2×2 patching; 111 denotes native cells. At 240k targets native had lower reset, four-step mean and fourth-step MSE on 16, 12 and 10 of 16 runs respectively. Optimizer time on eight H100s: 2,965 s native vs 1,693 s patched (1.75×). These comparisons match training exposure, not compute. Same simulations and fixed origins across checkpoints; counts are not independent replications.

## 30 December · First matched monitor · 80,000 targets

**At 10,000 updates the fully unpatched model has lower one-step MSE on all 16 validation simulations. The advantage shrinks at +8 µs, where only eight simulations improve.** No full validation or autonomous density, heating or transport results were available at that point.

| Fixed validation monitor | 2×2×2 | 1×1×1 | Native change | Native lower |
|---|---:|---:|---:|---:|
| Reset, +2 µs | .024785 | .021941 | −11.47% | 16/16 |
| Four-step mean | .065966 | .063344 | −3.97% | 11/16 |
| Fourth step, +8 µs | .108949 | .107306 | −1.51% | 8/16 |

Same 16 fixed origins per simulation, standardized MSE, equally weighted simulations and fields. Negative changes favor native. Same physical B8, four-frame history, one-step MSE and startup-weighted targets. One seed per fit. Shape-dependent initializations differ; even before training the reset monitors were 1.3848 patched and 1.1511 native. At this exposure, native used 987.2 optimizer seconds versus 563.5 patched on eight H100s each. This is not a compute-matched comparison or evidence of improved physical validity.

## Replacement admission

The first sequential worker stopped before production. A new 28-hour worker passed all three probes, including exact next-update recovery. Production started with 2×2×2 at 14:48 CET. The controller now checks each complete fit against the actual remaining lease before starting it, instead of rejecting the whole sequence on an aggregate projection. No changes to training schedules, safety margins per fit or scientific gates.

| Fit | Probe targets/s | Eval frames/s | Projected optimizer h | At 15:03 CET |
|---|---:|---:|---:|---|
| 2×2×2 | 145.04 | 2,166.24 | 6.13 | Training |
| 1×2×2 | 136.54 | 1,160.95 | 6.51 | Queued second |
| 1×1×2 | 118.11 | 598.10 | 7.53 | Queued third |
| 1×1×1 | 80.92 | 321.98 | 10.98 | Training on dedicated node |

The three-fit sequence projected 24.81 h including allowances against 27.53 h remaining, with a further ten-minute admission margin. The dedicated node runs concurrently. These are timed probe estimates, not completed training durations.
