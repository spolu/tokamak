# E5 · Physics at all three training endpoints

**XXL 1.6M gives the strongest overall combination of short forecasts and sustained transport. No model passes the physical screen.** At nearly the same training cost as XL 3.2M, XXL predicts lower errors at every short horizon, sustains outward separatrix flux from frame zero in all 16 cases, and passes all 21 warm power checks. All three models violate whole-grid limits in every warm and complete cold trajectory.

**Longer XL training improves short forecasts but hurts autonomous startup.** Doubling XL’s target count reduces the +8 µs error by 13.0% and warm radial flux error from 21.4% to 18.4%. Yet five final cold windows reverse the direction of particle transport. The same checkpoint predicts outward flux in all five when supplied with four real turbulent frames.

[Summary CSV](summary.csv) · [Flux by simulation](cases.png) · [Five reversals](alignment.png) · [Ion temperature](holes.png) · [Train vs validation](../train-valid.png) · [Intermediate checkpoints](../grid/README.md)

| Endpoint | XL 1.6M | XL 3.2M | XXL 1.6M |
|---|---:|---:|---:|
| Parameters | 28.05M | 28.05M | 95.96M |
| Training GPU-hours | 14.39 | 28.80 | 28.06 |
| Reset MSE · +2 µs ↓ | 0.003386 | 0.002941 | **0.002887** |
| Four-step mean MSE ↓ | 0.009808 | 0.008453 | **0.008028** |
| Fourth-step MSE · +8 µs ↓ | 0.018243 | 0.015870 | **0.014851** |
| Cold final radial particle-flux error ↓ | 43.2% | n/a · 15/16 profiles¹ | **19.4%** |
| Warm radial particle-flux error ↓ | 21.4% | 18.4% | **14.0%** |
| Cold final separatrix flux ≥ half Gkeyll ↑ | 15/16 | 9/16 | **16/16** |
| Cold final inward instead of outward ↓ | 0/16 | 5/16 | 0/16 |
| Warm power checks ↑ | 19/21 | 19/21 | **21/21** |
| Warm whole-grid passes ↑ | 0/16 | 0/16 | 0/16 |
| Warm physical correction MSE ↓ | 5.44 × 10⁻⁷ | 4.51 × 10⁻⁷ | **3.88 × 10⁻⁷** |
| Complete cold grid passes ↑ | 0/16 | 0/16 | 0/16 |

¹ **No 16-run median is reported** for long XL cold radial error. In `00253` nonpositive midplane density blocks cells 22–26. If the missing run had any finite nonnegative error, the 16-run median would lie between **33.3% and 38.7%**. These are order-statistic bounds, not an estimate or a confidence interval. With 15 sorted errors, the lower bound averages ranks 7–8, the upper ranks 8–9. No case is replaced. Cell 12 remains available in all 16 runs for the separatrix analysis.

## What was measured

All three fits used the same 220 training runs, validation panel, seed, batch of four, FAFT zero-shift architecture family and startup policy. The two XL schedules are independent fits, not a continuation after learning-rate decay. Each selected its final checkpoint by full reset error. The 1.6M schedules saw 180,737 distinct training targets; long XL saw all 180,783. The [full forecast comparison](../progress.md) uses train220 normalization. Optimizer GPU-hours exclude scoring and downtime.

All **96 autonomous trajectories** finished without a numerical stop: 16 cold and 16 warm per model, 42,720 predictions total. Cold starts use three null slots after normalization and the real frame zero. No subsequent observation enters the forecast. We compare frames 400–499 (800–998 µs) and the last 100 frames of that same trajectory. Archive lengths differ. Warm starts use the four observed frames immediately before those same last 100 targets. There are no resets within either rollout, no clipping and no test-set results. A and B denote consecutive 200 µs Gkeyll windows; B is the target.

## Transport from frame zero

[![Turbulent separatrix particle flux relative to Gkeyll for every case and start](cases.png)](cases.png)

The primary quantity here is signed turbulent E×B particle flux at the outboard midplane, separatrix cell 12. Positive is outward. Each entry below gives **median flux / median absolute paired error** in 10²⁰ m⁻² s⁻¹. The paired error is not the difference of medians.

| Window | Gkeyll median | XL 1.6M | XL 3.2M | XXL 1.6M |
|---|---:|---:|---:|---:|
| Cold · 800–998 µs | 8.12 | 11.37 / 3.55 | 6.96 / **1.95** | 10.70 / 2.07 |
| Cold · final | 8.65 | 10.08 / 2.01 | 5.44 / 4.62 | 10.00 / **1.66** |
| Warm · final | 8.65 | 10.37 / 1.59 | 7.71 / 1.31 | 9.29 / **1.14** |

- **Timing matters.** At common age, long XL has the smallest median absolute error, yet three cases already point inward. The counts reaching half the reference are 16, 11 and 16 in table order. By the final window, long XL’s median ratio to Gkeyll falls from 0.80 to 0.54. It beats short XL on absolute error in 5/16 cold final cases, versus 10/16 warm.
- **XXL tends to overshoot.** Its final cold flux exceeds Gkeyll in 13/16 runs. The median case ratio is 1.12; `00051` reaches 2.53. Achieving half the reference is descriptive, not an accuracy or eligibility test.
- **Heat is less consistent.** The cold final median absolute electron conductive heat errors are 2.61, 12.17 and 3.29 kW/m² respectively. Warm errors are 2.98, 2.87 and 1.73. The corresponding differences between consecutive Gkeyll windows are 0.88 for particle flux and 2.29 kW/m² for electron heat. Temporal variability is not an irreducible error floor.

### Five cold reversals in XL 3.2M

[![Long XL density fluctuations, radial velocity fluctuations, correlation and flux, cold versus warm](alignment.png)](alignment.png)

In `00047`, `00224`, `00225`, `00226` and `00254`, cold XL 3.2M predicts weak inward flux, between −5.9% and −1.2% of the positive reference. Across these five, the median density fluctuation RMS is **11.5%** of Gkeyll and radial velocity RMS **23.1%**. The median density–velocity correlation changes sign: **+0.36 in Gkeyll, −0.62 cold, +0.34 warm**. With a warm start the five fluxes recover to 75–117% of Gkeyll.

The identity ⟨δnₑ δvᵣ⟩ = RMS(δnₑ) × RMS(δvᵣ) × corr(nₑ,vᵣ) separates the weak amplitude from the wrong sign. It does not explain why the trajectory evolves that way. All 16 long XL runs first cross the startup fluctuation threshold, but four of the five reversals already fall below it in the last two 20 µs bins through 1 ms. Neither shorter fit does. [Per-case decomposition](separatrix.csv) · [Startup traces by triangularity](startup.png)

## Radial structure and response to shaping

[![Cold final radial profiles at 1 MW, both triangularities and both shapes](tail-profiles.png)](tail-profiles.png)

For each diagnostic we sum absolute radial errors over cells 1–34 and divide by the sum of absolute Gkeyll values. The reported error is the median across 16 runs. We never average only surviving cells. Besides `00253` at the cold tail, long XL lacks complete common-age profiles for `00253` and `00254`, and short XL for `00255`.

| Warm radial error | XL 1.6M | XL 3.2M | XXL 1.6M |
|---|---:|---:|---:|
| Electron density | 4.6% | **2.4%** | 3.1% |
| Electron temperature | 8.6% | **5.7%** | 10.3% |
| Ion temperature | 4.3% | **2.8%** | 3.0% |
| Density skewness | **29.0%** | 29.7% | 31.6% |
| Turbulent particle flux | 21.4% | 18.4% | **14.0%** |
| Electron conductive heat | 21.9% | 19.5% | **18.1%** |
| Ion conductive heat | **43.1%** | 49.2% | 63.5% |

**Long XL has the best warm density and temperature profiles.** It also gets all 24 warm ion-temperature contrast signs right (short XL 21, XXL 23). Each contrast is positive minus negative triangularity at fixed κ, |δ|, power and site. The eight pairs × three sites are correlated, not 24 independent experiments. For warm particle flux the corresponding counts are only 19, 14 and 16. Long XL matches all four resolved warm flux signs, yet its median absolute contrast error is 1.11 versus 0.76 for predicting no change, in 10²⁰ m⁻² s⁻¹. Accurate profiles do not establish accurate shaping responses.

| 1 MW · four shapes | Profiles | Triangularity contrasts |
|---|---|---|
| Cold · 800–998 µs | [Profiles](age-profiles.png) | [Contrasts](age-contrasts.png) |
| Cold · final | [Profiles](tail-profiles.png) | [Contrasts](tail-contrasts.png) |
| Warm · final | [Profiles](warm-profiles.png) | [Contrasts](warm-contrasts.png) |

[All 15 metrics and all powers](radial-summary.csv) · [Long XL case scores](long/profile-scores.csv) · [Paired XL contrast errors](long/contrast-errors.csv) · [Matched-duration contrast errors](../physics/contrast-errors.csv)

## Ion-temperature hole

[![Ion-temperature drop and rebound for all three models at 0.1 and 1 MW](holes.png)](holes.png)

For the [Hoffmann diagnostic](../../E3/hole/README.md), reconstruct ion temperature locally before averaging. At κ = 1.8, δ = +0.60, measure drop D = Ti[5] − Ti[10] and rebound H = Ti[15] − Ti[10]. Both must be resolved positive under the five-block sampling and drift checks. The table shows final **H in eV**, cold / warm. Bold denotes a resolved hit, not a tolerance on amplitude.

| Run | Gkeyll | XL 1.6M | XL 3.2M | XXL 1.6M |
|---|---:|---:|---:|---:|
| `00252` · 0.1 MW | +7.94 | +9.61 / **+7.99** | **+9.77** / +9.18 | **+10.59** / **+12.68** |
| `00254` · 1 MW | +13.07 | +5.92 / +10.68 | −49.58 / +11.84 | +11.28 / +15.54 |

The 1 MW reference drifts, so even a close mean is inconclusive. The long XL cold profile in `00254` is badly distorted despite its much closer warm result. Long XL produces **four cold final false positives** across the 16 cases, versus three for short XL and none for XXL. Its warm classifications are all inconclusive. No hole window is missing.

| Median / P90 absolute H error, eV | XL 1.6M | XL 3.2M | XXL 1.6M |
|---|---:|---:|---:|
| Cold · 800–998 µs | 3.54 / 7.00 | 9.51 / 24.51 | 3.15 / 9.01 |
| Cold · final | 8.15 / 14.99 | 15.43 / 29.95 | 5.40 / 8.76 |
| Warm · final | 3.53 / 9.87 | 8.28 / 13.60 | 3.98 / 10.83 |

All three warm median errors exceed both the earlier Gkeyll window (2.67 eV) and repeating the four input frames (3.11 eV). [Long XL block tests](long/holes.csv) · [Long XL classifications and directional errors](long/hole-errors.csv) · [1.6M equivalents](../physics/hole-errors.csv)

## Physical validity, power and signed transport

All 48 warm trajectories exceed the train220 tolerance for nonpositive parallel electron temperature at positive density. Counts are 247,780, 183,072 and 254,835 respectively out of 22,118,400 samples per model. The six outermost cells account for 89.9%, 97.8% and 98.7%. None occur in the inner 12 cells in these **warm** runs. Long XL passes the three-site warm midplane checks in all 16 cases but not the full grid.

The [mean squared physical correction](../grid/README.md) instead measures distance to admissible moments, in common train32 units, averaged over all nine fields, cells, frames and runs. We recomputed it on all 48 original warm trajectories. Ion density and parallel second moment together contribute 86–92% of that distance. A low value cannot waive the strict frequency test. Gkeyll’s own reference is 3.94 × 10⁻⁷. [By case and field](correction.csv)

Short XL misses electron-temperature variance at the separatrix and SOL. Long XL misses edge ion-density variance (median ratio 0.725) and SOL ion-temperature variance (1.493). XXL meets all 21 tolerances. The median warm fluctuation horizons for electron density are 22, 24 and 23 µs, and for potential 32, 34 and 34 µs. Electron M1 crosses 0.5 correlation at 20 µs for all three and accounts for about 75% of each model’s +8 µs error.

| Warm separatrix discrepancy / earlier Gkeyll variability | Γe | Γi | Qe | Qi |
|---|---:|---:|---:|---:|
| XL 1.6M | 1.73 | 1.89 | 1.30 | 1.41 |
| XL 3.2M | 0.95 | 0.92 | 1.25 | 3.54 |
| XXL 1.6M | 0.66 | 0.78 | 0.76 | 2.65 |

These are ratios of median paired absolute discrepancies for signed species fluxes, including grad-B, not the turbulent E×B diagnostic above. Ratios below one do not imply solver equivalence. Drift affects some pairs. No fit qualifies for the protocol’s physical ranking. Results cover one seed and 16 validation simulations only.

## Evidence and reproduction

- [All three endpoints](summary.csv) · [Long XL tables](long/) · [Original 1.6M comparison](../physics/README.md) · [Forecast scores](../progress.md) · [Plan](../PLAN.md)
- The [reducer](../endpoints.py) verifies the two XL endpoints, shared Gkeyll inputs and short XL control. `long/` stores only the additional columns or rows, except for XL-vs-XL paired error summaries. `joined()` combines them with `../physics/` without duplicating the original tables. Numerical stops, undefined radii, and drift are distinct. The half-flux count is descriptive, not a selection rule.
- From `e1/`, regenerate summary tables with `PYTHONPATH=.. uv run --locked python -B -m results.E5.endpoints` and [figures](../endpoint_plots.py) with `PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E5.endpoint_plots`. Rebuilding from verified private artifacts adds `--source EVIDENCE WARM RECEIPTS LEDGER` to the first command. All production evidence lives under logical `e5/train220/`. No rerun or training is needed.
- Production finished 24 December 2026. Node time across the original lease, recovery and two-GPU migration totaled 17.67 hours. Estimated worker plus watchdog leases **€387.01**, excluding separate benchmarks, checkpoint studies, storage and tax. We verified removal of the H100 instance, its dedicated volume, all three worker IPs, watchdog, its resources and temporary permissions. Only the three disposable preflight payloads were removed after full readback. All 160 production recovery checkpoints remain private; 3,770 objects retained, 107,992,635,902 bytes.

Data: Hoffmann et al., [TCV gyrokinetic simulation scan](https://doi.org/10.5281/zenodo.20146930), [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific discussion results, not a solver validation.
