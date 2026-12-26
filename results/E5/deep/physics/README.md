# Deep XXL · Can it sustain transport from frame zero?

**Yes in 15 of 16 validation simulations, but it does not pass the physical screen.** Deep XXL retains at least half the archived outward separatrix flux in 15 final cold windows, up from 8 for matched XL B8. One case reverses. With four observed frames, deep XXL passes all 21 power checks but only 3 of 16 whole-grid checks. Keep six-block XXL MSE as the cold transport reference and six-block relative L2 as the warm stability reference.

[Forecast curves](../progress.png) · [Summary](summary.csv) · [Separatrix measurements](separatrix.csv) · [Radial errors](radial-summary.csv) · [Physical screen](screen.csv)

[![Signed turbulent particle flux at the separatrix, as a percentage of Gkeyll, for each run and initialization](flux.png)](flux.png)

## Terminal checkpoints

All four fits used 400k AdamW updates, seed 17, train220 normalization and four input frames. The first two models used batch four and 1.6M targets. The last two used batch eight and 3.2M targets. All except the MSE control used per-field relative L2. XL and deep XXL B8 match the ordered training examples and learning-rate schedule, but differ in width, depth, distributed layout and numerical policy. No comparison isolates depth.

| Metric | XXL MSE | XXL B4 | XL B8 | Deep B8 |
|---|---:|---:|---:|---:|
| Cold final · separatrix flux ≥ half Gkeyll | 16/16 | 9/16 | 8/16 | **15/16** |
| Cold final · inward instead of outward | 0 | 6 | 8 | **1** |
| Cold final · median signed ratio to Gkeyll | 111.9% | 82.6% | 28.9% | 110.0% |
| Cold final · complete radial flux profiles | 16 | 15 | 9 | 15 |
| Cold final · median radial flux error | 19.39% | undefined | undefined | undefined |
| Cold final · whole-grid passes | 0/16 | 13/16 | 4/16 | 4/16 |
| Entire cold trajectory · whole-grid passes | 0/16 | 0/16 | 0/16 | 0/16 |
| Warm · complete radial flux profiles | 16 | 16 | 15 | 16 |
| Warm · median radial flux error | 14.02% | 13.94% | undefined | **12.51%** |
| Warm · whole-grid passes | 0/16 | 16/16 | 0/16 | **3/16** |
| Warm · power checks | 21/21 | 21/21 | 21/21 | 21/21 |
| Warm · correction MSE × 10⁷ | 3.880 | 3.208 | 4.623 | 3.524 |

Deep XXL completed all **12,640 cold and 1,600 warm predictions** without numerical stops. Cold starts use frame zero with three null histories, then no further observations. The common age (frames 400–499, about 800–998 µs) and final 100 frames come from the same uninterrupted trajectory. Final ages differ across runs. Warm starts use the four observations before those same final 100 targets. All replays use FP32, no clipping or repairs. Only the actual terminal checkpoint was replayed.

## What failed in `00047`?

The 5 MW case at κ = 1.2, δ = −0.15 reaches 113% of Gkeyll’s flux at common age but ends at **−7.5%**. The forecast’s density and radial-velocity fluctuation RMS fall to 60% and 32% of Gkeyll. Their correlation changes from +0.342 in Gkeyll to −0.134 in the cold forecast. With a warm start the model gives +0.327 and 132% of Gkeyll’s flux. These factors describe the reversal, not its cause.

At the outboard midplane, signed turbulent particle flux is the covariance of electron density and radial E×B velocity from the trajectory’s own potential. Cell 12 remains measurable in every case. Median absolute paired errors below use all 16 runs; flux units are 10²⁰ m⁻² s⁻¹, electron conductive heat units kW/m².

| Window | Deep flux error | MSE flux error | Deep heat error | MSE heat error | Deep grid / midplane passes |
|---|---:|---:|---:|---:|---:|
| Cold common age | 1.26 | 2.07 | 2.67 | 3.52 | 3 / 16 |
| Cold final | 1.47 | 1.66 | 5.34 | 3.29 | 4 / 14 |
| Warm final | 0.82 | 1.14 | 2.05 | 1.73 | 3 / 16 |

Deep XXL beats MSE on final cold separatrix flux error in 8/16 cases and on electron heat error in only 3/16. At common age all 16 deep runs reach half flux and their median relative radial L1 error is 22.35% versus MSE’s 35.22%. Warm radial flux error improves in 12/16 paired runs versus MSE. The deep warm median radial errors for density, electron temperature, ion temperature and electron heat are 2.72%, 2.33%, 1.36% and 13.08%.

**Missing support matters.** Nonpositive midplane density blocks seven of the 34 interior radial cells in `00047`’s final cold window (1, 10, 11, 28–31). With any nonnegative completion of that profile’s error, the 16-run flux median would be between **17.92% and 19.41%**. This range includes MSE’s 19.39%; it is not an estimate or a confidence interval. No run was dropped or replaced. See [per-run radial support](profile-scores.csv).

## Power agreement does not imply physical validity

Only `00225`, `00226` and `00227` pass the calibrated whole-grid limits warm. All 16 pass the three-site midplane limits. Electron parallel-temperature violations exceed the grid limit in 13 runs; electron perpendicular temperature and ion density also exceed limits in seven and one respectively, with overlap. Of 65,528 warm electron parallel-temperature violations, 65,069 (99.3%) lie in the outer six radial cells. The complete cold trajectory fails the grid screen in every case, even where the final window passes.

The [21 power checks](power.csv) compare five fluctuation variances and two E×B spectral energies at three radii to training-calibrated tolerances. The [correction MSE](correction.csv) measures whole-state distance to the closed physical moment cones in common train32 units, not a repair. Deep XXL’s warm correction is 9.2% below MSE’s but above XXL B4’s. See [violation counts](violations.csv) and [full cold checks](cold-validity.csv).

## Shaping and ion-temperature dip

Each contrast subtracts the negative-δ case from the positive-δ case at fixed κ, |δ|, input power and site. The eight pairs × three sites are correlated, not 24 independent experiments. The table counts correct signs for deep XXL and the original XXL MSE control on the same support.

| Window | Density · deep / MSE | Te | Ti | Turbulent flux | Electron heat |
|---|---:|---:|---:|---:|---:|
| Cold common age | 13 / 16 | 12 / 14 | 15 / 7 | 15 / 14 | 12 / 15 |
| Cold final | 18 / 17 | 18 / 19 | 17 / 10 | 13 / 14 | 12 / 17 |
| Warm final | 23 / 22 | 20 / 23 | **24 / 23** | **20 / 16** | 14 / 18 |

Deep XXL gets all 14 resolved warm Ti signs and all four resolved warm flux signs right. Warm Ti median contrast error is 2.30 eV versus 20.28 eV for zero change. Cold final Ti contrast error is 46.89 eV, worse than zero change. Even warm, median flux contrast error (0.925 × 10²⁰ m⁻² s⁻¹) exceeds zero change (0.763) and MSE (0.785), despite more correct signs. Cold final flux contrast error is 1.49 in the same units. Good absolute flux does not establish reliable shaping response. [Signs and support](shaping.csv) · [Baselines and errors](contrast-errors.csv)

For the [ion-temperature hole](../../../E3/hole/README.md), require a resolved drop D = Ti[5] − Ti[10] and rebound H = Ti[15] − Ti[10]. We retain the five-block variability, drift and undersampling checks. Deep XXL’s median / P90 absolute H errors are 3.65 / 6.60 eV at common age and 1.43 / 5.88 eV warm. Nonpositive ion density in `00047` blocks the full final cold statistic; 15/16 cases have support.

- `00252`: Gkeyll’s resolved H is +7.94 eV. Deep XXL gives +9.17 cold and +7.45 warm. Drift in cold D and warm H makes both classifications inconclusive, not hits. MSE hits both.
- `00254`: Gkeyll +13.07 eV is inconclusive. Deep XXL gives +12.84 cold and +12.79 warm, both inconclusive. No claim of resolved detection.

[Paired windows](holes.csv) · [Hole errors and missing support](hole-errors.csv)

## Reproduction

[Reducer](../endpoint.py) · [Tests](../../../../e1/tests/test_deep_endpoint.py) · [MSE reference](../../endpoints/README.md) · [Six-block relative L2](../../norms/physics/README.md) · [XL B8 reference](https://github.com/spolu/tokamak/tree/7a7d2fa0f976ec27181157229bc8cb374f22004f/results/E5/batch/physics)

Run `python -m results.E5.deep.endpoint --dest OUT` on a copy of these tables to regenerate the figure. For a fresh reduction, add `--source DEEP MSE WARM RECEIPTS LEDGER BATCH` and use a new output directory. The arguments identify the verified deep and MSE evidence roots, saved deep warm trajectories, input receipts, deep publication ledger and pinned XL batch tables. The reducer checks the original MSE rows and Gkeyll references before joining the controls. Warm fields and checkpoints remain private. All comparisons use validation only, one seed, no sealed tests.
