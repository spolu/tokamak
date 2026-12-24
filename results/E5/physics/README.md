# E5 · XL and XXL at 1.6M targets

**XXL reproduces the radial shape of turbulent transport and sustains outward flux from frame zero. It still overpredicts transport in many cases, and neither model passes the physical checks.** The two fits differ in capacity, not their data, target stream or training duration in updates. This is the completed 1.6M comparison, not the result of the longer XL schedule.

[All three endpoints, including XL 3.2M](../endpoints/README.md) · [Training curves](../train-valid.png) · [All forecast scores](../progress.md) · [Protocol](../PLAN.md) · [Ion-temperature hole](#ion-temperature-hole) · [Tables and reproduction](#tables-and-reproduction)

## What improved?

Both models completed 400,000 AdamW updates, selected their final checkpoint and generated all 16 cold and 16 warm trajectories. Each model produced 12,640 cold and 1,600 warm predictions without numerical stops. The cold trajectory starts with the real initial frame and three null history slots. It receives no further observations. The warm run starts with four observed turbulent frames, then runs freely for 200 µs. No clipping, masking or test runs.

| Measure | XL | XXL |
|---|---:|---:|
| Parameters | 28.05M | 95.96M |
| Training GPU-hours | 14.39 | 28.06 |
| Full reset MSE · +2 µs | 0.003386 | **0.002887** |
| Four-step mean MSE | 0.009808 | **0.008028** |
| Fourth step MSE · +8 µs | 0.018243 | **0.014851** |
| Warm electron-density horizon | 22 µs | 23 µs |
| Warm potential horizon | 32 µs | 34 µs |
| Warm fluctuation-power tests within tolerance | 19/21 | **21/21** |
| Warm physically stable | 0/16 | 0/16 |
| Complete cold trajectories passing the grid limits | 0/16 | 0/16 |

XXL lowers all three short-forecast errors in every validation run. At +8 µs, electron M1 still accounts for 75.6% of XL error and 75.3% of XXL error. The horizons are median first crossings below 0.5 for binormally centered fluctuations, not the duration over which transport statistics remain meaningful. Electron M1 crosses at 20 µs for both models.

## Transport from the initial frame

[![Separatrix turbulent flux ratios in each of the 16 validation simulations](cases.png)](cases.png)

The comparison is against each simulation’s archived Gkeyll window. The common age uses frames 400–499, before the revision transition at frame 500. The cold final window uses the last 100 frames of that **same** uninterrupted rollout; archive lengths differ. The warm target is identical to the cold final target. Flux here is the signed turbulent particle flux ⟨δnₑ δvᵣ⟩ at the outboard midplane, cell 12. Positive is outward.

| Window | Gkeyll median | XL median | XXL median | XL / XXL median absolute error | XXL closer than XL |
|---|---:|---:|---:|---:|---:|
| Cold · 800–998 µs | 8.12 | 11.37 | 10.70 | 3.55 / 2.07 | 11/16 |
| Cold · final | 8.65 | 10.08 | 10.00 | 2.01 / 1.66 | 10/16 |
| Warm · final | 8.65 | 10.37 | 9.29 | 1.59 / 1.14 | 12/16 |

Units: 10²⁰ m⁻² s⁻¹. Errors are medians of paired absolute differences. The earlier Gkeyll window differs from the final target by a median 0.88. That measures temporal variability, not an irreducible error floor.

- **No final cold flux reversals.** XL reaches at least half the archived outward flux in 15/16 cases and XXL in 16/16, versus 8/16 for the [E4b startup fit](../../E4b/README.md). XL’s exception is `00227` at 46%. The half-flux line is descriptive, not an eligibility criterion.
- **The bias now tends outward.** XXL overshoots in 13/16 final cold windows. Its median run-level ratio is 1.12, but at κ = 1.2, δ = +0.15, 5 MW (`00051`) it reaches 2.53. Both positive-triangularity groups combined have a median ratio of 1.41, versus 1.07 at negative triangularity. E4b and E5 also differ in exposure and data, so this does not isolate a cause.
- **Heat is less consistent.** Median absolute final cold electron conductive heat error is 2.61 kW/m² for XL and 3.30 for XXL, versus 2.29 between Gkeyll windows. Warm errors are 2.98 and 1.73 kW/m². A win on particle flux does not guarantee a win on heat.

[![First millisecond of startup, grouped by triangularity](startup.png)](startup.png)

All 16 runs per fit cross the separatrix density fluctuation threshold, and none fall below it in both final 20 µs bins through 1 ms. The positive-δ flux collapse seen in E4b does not recur in this comparison. In the last 200 µs block through 1 ms, XXL’s median edge density RMS reaches 139% of Gkeyll at positive δ and 117% at negative δ. These traces center each snapshot separately. The primary flux windows center over the joint time and binormal samples.

## Radial profiles and shaping

[![Cold final radial profiles at 1 MW](tail-profiles.png)](tail-profiles.png)

| 1 MW figures, all four validation shapes | Profiles | Positive minus negative triangularity |
|---|---|---|
| Cold · 800–998 µs | [Profiles](age-profiles.png) | [Contrasts](age-contrasts.png) |
| Cold · final | [Profiles](tail-profiles.png) | [Contrasts](tail-contrasts.png) |
| Warm · final | [Profiles](warm-profiles.png) | [Contrasts](warm-contrasts.png) |

The tables cover all four powers. For each run, compare the 34 interior radial cells using Pearson correlation and Σ|prediction − B| / Σ|B|. The table gives medians over all 16 runs. Each entry is **correlation / relative absolute error**. High correlation alone can hide a large amplitude error.

| Diagnostic | Cold final XL | Cold final XXL | Warm XL | Warm XXL |
|---|---:|---:|---:|---:|
| Density | 0.998 / 8.6% | 0.999 / 7.4% | 1.000 / 4.6% | 1.000 / 3.1% |
| Electron temperature | 0.998 / 22.4% | 0.994 / 24.2% | 0.999 / 8.6% | 0.999 / 10.3% |
| Ion temperature | 0.976 / 19.2% | 0.954 / 15.8% | 0.995 / 4.3% | 0.994 / 3.0% |
| Density skewness | 0.892 / 33.5% | 0.907 / 32.0% | 0.920 / 29.0% | 0.917 / 31.6% |
| Turbulent particle flux | 0.961 / 43.2% | **0.974 / 19.4%** | 0.983 / 21.4% | **0.982 / 14.0%** |
| Electron conductive heat | 0.921 / 37.4% | 0.907 / 25.4% | 0.969 / 21.9% | 0.963 / 18.1% |

Common-age XL has undefined values at cells 16 and 18 of `00255`; the affected 34-cell scores remain blank. We do not average the surviving cells into a complete profile.

**Predicting a shape response is harder than reproducing a profile.** Pair positive and negative δ at fixed κ, |δ| and power. Across eight pairs × three sites, the final cold ion-temperature contrast has the correct sign in 14/24 cases for XL and 10/24 for XXL, versus 24/24 for the earlier Gkeyll window. With a warm start the counts rise to 21/24 and 23/24. These 24 comparisons share simulations.

For final cold turbulent flux, XL and XXL match 8/24 and 14/24 contrast signs. XXL matches all four resolved signs, but its median absolute contrast error of 1.53 × 10²⁰ m⁻² s⁻¹ is twice the zero-change error of 0.76. A resolved contrast requires matching earlier and later reference signs, adequate sampling and magnitude above two block SEs. See [all contrast errors](contrast-errors.csv) for reference variability, input repetition, sign counts and P90 errors by shape group.

## Ion-temperature hole

[![Ion-temperature profiles at the two requested powers, all three forecast windows](holes.png)](holes.png)

At κ = 1.8, δ = +0.60, measure the drop D = Ti[5] − Ti[10] and rebound H = Ti[15] − Ti[10] at the midplane. Reconstruct temperature from moments before averaging and check H = (H∥ + 2H⊥) / 3. The figure subtracts cell 10 to show the dip; [the table](holes.csv) retains absolute inside and outside values. The test requires both D and H to be resolved positive, with no drift or undersampling and magnitudes above two block SEs.

| Rebound H, eV | Gkeyll | XL cold | XXL cold | XL warm | XXL warm |
|---|---:|---:|---:|---:|---:|
| 0.1 MW · final `00252` | +7.94 | +9.61 | **+10.59** | **+7.99** | **+12.68** |
| 1 MW · final `00254` | +13.07 | +5.92 | +11.28 | +10.68 | +15.54 |

Bold indicates a resolved hit, not a magnitude tolerance. **XXL generates a resolved dip at 0.1 MW from frame zero.** XL’s cold result there is inconclusive. The 1 MW reference drifts, so a nearby mean is not a hit. Neither example by itself establishes general skill.

| Window · model | Hits | Misses | False positives | Correct absences | Inconclusive | Median / P90 absolute H error, eV |
|---|---:|---:|---:|---:|---:|---:|
| Common age · XL | 0 | 0 | 0 | 5 | 11 | 3.54 / 7.00 |
| Common age · XXL | 0 | 0 | 1 | 2 | 13 | 3.15 / 9.01 |
| Cold final · XL | 0 | 0 | 3 | 0 | 13 | 8.15 / 14.99 |
| Cold final · XXL | 1 | 0 | 0 | 2 | 13 | 5.40 / 8.76 |
| Warm · XL | 1 | 0 | 0 | 3 | 12 | 3.53 / 9.87 |
| Warm · XXL | 1 | 0 | 0 | 2 | 13 | 3.98 / 10.83 |

No missing hole windows. Both warm errors exceed the earlier Gkeyll median (2.67 eV) and repeating the four input frames (3.11 eV). The [error table](hole-errors.csv) includes D, H, H∥ and H⊥ for all baselines and windows. Repeating inputs creates no independent time samples.

## Physical checks

Every complete cold trajectory and every warm trajectory exceeds the frozen train220 whole-grid limits. In every warm run, nonpositive parallel electron temperatures at positive density exceed the 0.1131% tolerance. Totals are 247,780 for XL and 254,835 for XXL out of 22,118,400 samples per model. The six outermost radial cells account for 89.9% and 98.7% respectively. Neither model has any such warm violations in the inner 12 cells. The three-site midplane check alone misses most failures.

| Runs failing, out of 16 | XL grid | XXL grid | XL midplane | XXL midplane |
|---|---:|---:|---:|---:|
| Cold · 800–998 µs | 15 | 16 | 2 | 1 |
| Cold · final | 16 | 16 | 0 | 1 |
| Warm · final | 16 | 16 | 1 | 1 |

XXL meets all 21 warm power tolerances. XL misses the electron-temperature variance tolerance at the separatrix (1.30× Gkeyll) and SOL (1.62×). These are separate descriptive checks, not a waiver of stability. **Neither model qualifies for physical ranking.**

For the warm final window, compare the median absolute error of each signed flux against the median absolute difference between consecutive Gkeyll windows. The particle fluxes here include grad-B contributions, unlike the turbulent E×B diagnostic above. Ratios below one indicate smaller discrepancies, not equivalence to Gkeyll.

| Separatrix discrepancy / earlier Gkeyll variability | Γe | Γi | Qe | Qi |
|---|---:|---:|---:|---:|
| XL | 1.73 | 1.89 | 1.30 | 1.41 |
| XXL | 0.66 | 0.78 | 0.76 | 2.65 |

Drift flags affect 3–9 pairs per metric/model. The ratios are descriptive. Better particle and electron heat agreement does not extend to ion heat.

## Tables and reproduction

- [Short forecasts by field and run](forecasts.csv) · [screen](screen.csv) · [warm crossings](crossings.csv) · [lead errors and retained RMS](horizon.csv) · [lead errors by radius](radial.csv)
- [Profiles](profiles.csv) · [radial scores](profile-scores.csv) · [site errors](profile-errors.csv) · [contrasts](contrasts.csv) · [contrast errors](contrast-errors.csv) · [20 µs traces](traces.csv) · [growth](growth.csv)
- [Warm diagnostics](physics.csv) · [power and spectral bands](power.csv) · [signed transport](transport.csv) · [ion-temperature hole cases and blocks](holes.csv) · [hole errors](hole-errors.csv)
- [Cold trajectories](cold-validity.csv) · [affected frames](cold-frames.csv) · [all windows](violations.csv) · [warm failures](validity.csv) · [warm radial and temporal counts](invalid_support.csv)

A and B are consecutive 100-frame Gkeyll references; B is the target. I holds the initial frame or repeats the four warm frames. C denotes the prediction. Profile SEs use five delete-one 40 µs blocks with recentering; hole signs use the separate [block test](../../../e1/freerun/hole.py). Empty cells denote unavailable statistics. Counts do not double-count invalid density as invalid temperature. Results describe the validation panel only, at one training seed.

From `e1/`, redraw with `PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E5.physics_plots`. To regenerate the tables, run `PYTHONPATH=.. uv run --locked python -B -m results.E5.physics --source VERIFIED_E5_DIR` first. The [reducer](../physics.py) consumes verified reports and profile summaries under logical `e5/train220/{xl-1.6m,xxl-1.6m}/` and the training-only calibration. The [plots](../physics_plots.py) require no private files. Neither step runs inference.

Data: Hoffmann et al., [TCV gyrokinetic simulation scan](https://doi.org/10.5281/zenodo.20146930), [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific discussion results, not a solver validation.
