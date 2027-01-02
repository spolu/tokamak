# E5 · M222 realizability weight

[Plan](PLAN.md) · [Single-step loss formulas](objectives.md) · [Implementation](https://github.com/spolu/tokamak/commit/d711f628823cbdfbd48fb996297bbba0a61c8750) · [Comparison code](compare.py) · [Prior physics analysis](../m-overlap/physics/stability.md)

The unit-weight penalty improved warm physical validity, but cold Separatrix Error increased. Do smaller weights preserve the benefit at lower cost to transport accuracy? Two new fits test λ = 0.1 and 0.3. All four models use fixed 2×2×2 patches, 3,615,240 parameters, C4 B8, seed 17 and the same startup-weighted draws. Only one-step MSE and the weighted realizability term contribute gradients.

## Terminal comparison · 400,000 updates

**Neither weaker penalty preserves D’s warm stability.** λ = 0.1 gives the lowest warm Separatrix Error and reduces the cold penalty relative to D, but worsens both SOL errors and passes only 1/16 warm stability checks. λ = 0.3 improves +8 µs MSE over A yet loses cold profile coverage. Keep A as the cold separatrix control and D as the warm stability control. No fit qualifies for autonomous use. One seed per weight.

[Training and validation](train-valid.png) · [Validation by compute](progress.png) · [Scores](progress.csv) · [Matched comparisons](matched.csv)

| λ · Fit | Train reset | Validation reset | Mean 1–4 | Lead 4 (+8 µs) | Lead 4 vs A | Wins vs A | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 · A | .004749 | .004926 | .015373 | .028712 | — | — | 25.09 |
| 0.1 · mr-010 | .004753 | .004931 | .015527 | .029111 | +1.39% | 7/16 | 26.70 |
| 0.3 · mr-030 | .004754 | .004935 | .015261 | .028328 | −1.34% | 9/16 | 26.43 |
| 1 · D | .004752 | .004931 | .015204 | .028172 | −1.88% | 11/16 | 25.63 |

Unpenalized standardized MSE. All four best full reset scores occur at termination (3.2M targets each). A leads at reset. D leads on the four-step mean and fourth lead, but beats 0.3 at that lead in only 7/16 runs.

### Physical checks and coverage

Each fit completed all 16 cold and 16 warm validation replays (12,640 and 1,600 predictions). **Cold grid passes: 0/16 for every fit.** Warm stability adds midplane and density-ratio checks to the grid limits. No fit passed all 16 runs or all 21 fluctuation power tests.

| λ | Warm grid / stable (of 16) | Warm power | Warm T∥e first → late | Warm nₑ first → late | Cold / warm radii (of 544) | Complete profiles cold / warm (of 16) | Γ within 20%, cold / warm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 / 0 | 15/21 | 39.25 → 119.01 | 0.50 → 12.73 | 542 / 542 | 14 / 14 | 7/16 · 8/16 |
| 0.1 | 1 / 1 | 15/21 | 16.31 → 42.79 | 0.63 → 13.71 | 544 / 532 | 16 / 11 | 4/16 · 8/16 |
| 0.3 | 0 / 0 | 17/21 | 35.13 → 101.85 | 3.06 → 45.27 | 499 / 540 | 10 / 13 | 5/14 · 8/16 |
| 1 | 5 / 5 | 18/21 | 18.13 → 25.40 | 0.31 → 4.19 | 544 / 544 | 16 / 16 | 6/16 · 13/16 |

Nonpositive cells per run per frame, first prediction vs steps 51–100. Count density separately from temperature. Coverage and turbulent particle flux Γ at the separatrix use the final 100 frames. Complete density support does not imply physical validity.

[Physics overview](physics/physics.png) · [Stability and drift](physics/stability.png) · [Screens](physics/screens.csv) · [Coverage](physics/rollouts.csv) · [Grid counts](physics/violations.csv) · [Warm validity](physics/validity.csv) · [Amplitude](physics/amplitude.csv)

### Site errors and transport

Mean normalized absolute errors, lower is better. **Available → matched** across all four fits at each site. A single value means identical support. Counts in parentheses, otherwise 16/16. At λ = 0.3, nonpositive densities block two cold separatrix estimates and one cold SOL estimate in the final window, plus one SOL estimate at 800–998 µs. No substitutions.

| λ | Cold edge | Cold separatrix | Cold SOL | Warm edge | Warm separatrix | Warm SOL |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | .5295 | .4770 → .4718 (14) | .6073 → .5922 (15) | .2180 | .2896 | .2522 |
| 0.1 | .5695 | .5931 → .5528 (14) | .8262 → .7981 (15) | .1787 | .2554 | .4718 |
| 0.3 | .5190 | .8154 (14) | .7288 (15) | .1717 | .2910 | .3484 |
| 1 | .4464 | .6936 → .7306 (14) | .6006 → .5791 (15) | .1724 | .2733 | .2822 |

- **Matched pairs vs A.** λ = 0.1 lowers warm Separatrix Error by .0342 (10/16 wins) but raises cold error by .1161 (5/16 wins). λ = 0.3 raises cold error by .3435 (2/14 wins). Ion heat flux Qᵢ contributes +.0887 and +.1849 respectively. In λ order 0 / 0.1 / 0.3 / 1, cold mean signed Qᵢ biases are +0.16 / +1.45 / +2.09 / +1.88 kW/m² and Tₑ biases +50.5 / +67.5 / +91.3 / +62.5 eV on available runs. Only 0.3 gives negative cold Γ ratios (2/14, both near zero).
- **Heating.** At 800–998 µs, raising power from 0.1 to 1 MW increases cold separatrix Tᵢ by **59.35 eV** in Gkeyll vs **2.72 / 4.91 / 8.49 / 1.15 eV** across weights. All four geometry pairs measured per fit. Even the largest response is only 14% of reference.
- **κ = 1.8, δ = +0.60.** Across all four powers, cold separatrix Tₑ bias at that age is +33.8 / +67.8 / +130.5 / +120.0 eV. Late warm nonpositive nₑ counts average 25.2 / 41.5 / 128.1 / 9.8 cells per frame per run. The four powers share one geometry.

[Site definitions, means and counts](site-errors.md) · [Pairwise contributions](physics/site-pairs.csv) · [Signed transport and uncertainty flags](physics/transport.csv) · [Thermal dips](physics/holes.csv) · [Stability](physics/stability.csv) · [Time and radial series](physics/stability-series.csv)

**Compute and retirement.** The two new fits used 53.13 optimizer H100·h on one 8×H100 node. Verified 1,926 archived objects (17,953,970,657 bytes). Worker and guardian retired, including dedicated resources. Estimated cost **€233.33** including guardian, not an invoice. Two offline builds agreed byte for byte; checked 196 scores, 288 forecast comparisons and 54 site contrasts.

## Historical milestones

### Full validation · 300,000 and 350,000 updates

**1 January 2027 · 22:20 CET.** Both intermediate weights still training, at 364.5k and 368k of 400k. No new autonomous physics yet. λ = 0.3 has the lowest mean +8 µs MSE at three consecutive full scans (250k, 300k, 350k), but the gap to 0.1 has narrowed from 13.37% to 5.85% to 1.38%.

[Training and validation](train-valid.png) · [Validation by compute](progress.png) · [Scores](progress.csv) · [Matched comparisons](matched.csv)

| Updates | λ | Reset +2 µs | Mean 1–4 | +8 µs | +8 µs vs A | Optimizer H100·h |
|---:|---:|---:|---:|---:|---:|---:|
| 300k | 0 | .005283 | .016472 | .030711 | — | 18.82 |
| 300k | 0.1 | .005281 | .016675 | .031404 | +2.26% | 19.99 |
| 300k | 0.3 | .005291 | .016042 | .029565 | −3.73% | 19.82 |
| 300k | 1 | .005305 | .016321 | .030211 | −1.63% | 19.22 |
| 350k | 0 | .005105 | .018105 | .035750 | — | 21.94 |
| 350k | 0.1 | .005104 | .017833 | .035054 | −1.95% | 23.34 |
| 350k | 0.3 | .005103 | .017661 | .034570 | −3.30% | 23.13 |
| 350k | 1 | .005107 | .018310 | .036299 | +1.54% | 22.43 |

At 350k, λ = 0.3 beats A at +8 µs in 10/16 cases and λ = 0.1 in 12/16. All four reset means improve from 300k to 350k, yet all four +8 µs means worsen. On the smaller 360k monitor (256 origins), D leads again at +8 µs (.029621 vs .030504 for λ = 0.3). The full and monitor windows differ.

### Fifth full validation · 250,000 updates

At 2M targets, **A has the lowest reset MSE; λ = 0.3 has the lowest four-step and +8 µs MSE**. At +8 µs, 0.3 improves on A by 7.33% and on 0.1 by 13.37%, each in 12/16 simulations. Neither new fit has terminal physics yet.

| λ | Fit | Reset +2 µs | Mean 1–4 | +8 µs | +8 µs vs A | Optimizer H100·h |
|---:|---|---:|---:|---:|---:|---:|
| 0 | A · m222 | .005735 | .020253 | .040043 | — | 15.69 |
| 0.1 | mr-010 | .005774 | .021245 | .042837 | +6.98% | 16.64 |
| 0.3 | mr-030 | .005760 | .019301 | .037108 | −7.33% | 16.51 |
| 1 | D · mo-d | .005767 | .020254 | .039869 | −0.44% | 16.02 |

### Halfway · 200,000 updates

At 1.6M targets, **λ = 0.3 has the lowest reset MSE, D the lowest four-step and +8 µs MSE**. The two intermediate weights differ by only 0.56% at +8 µs (0.3 wins 9/16 cases). Both are within 1% of the unpenalized control at that lead. No autonomous physics results yet for either new fit.

| λ | Fit | Reset +2 µs | Mean 1–4 | +8 µs | +8 µs vs A | Optimizer H100·h |
|---:|---|---:|---:|---:|---:|---:|
| 0 | A · m222 | .006288 | .020567 | .038948 | — | 12.55 |
| 0.1 | mr-010 | .006301 | .020718 | .039223 | +0.71% | 13.30 |
| 0.3 | mr-030 | .006265 | .020562 | .039003 | +0.14% | 13.21 |
| 1 | D · mo-d | .006285 | .020367 | .038253 | −1.78% | 12.81 |

[Training and validation](train-valid.png) · [Validation by compute](progress.png) · [Scores](progress.csv) · [Matched comparisons](matched.csv)

### Third full validation · 150,000 updates

The full scan confirmed the 140k monitor reversal. λ = 0.1 beat 0.3 in **16/16** simulations on all three measures. Its +8 µs error was 13.77% lower. At 100k the same 16 simulations all favored 0.3. Neither advantage held through 200k.

| λ | Fit | Reset +2 µs | Mean 1–4 | +8 µs | +8 µs vs A | Optimizer H100·h |
|---:|---|---:|---:|---:|---:|---:|
| 0 | A · m222 | .006939 | .022296 | .041485 | — | 9.41 |
| 0.1 | mr-010 | .006928 | .022027 | .040787 | −1.68% | 9.98 |
| 0.3 | mr-030 | .007032 | .024570 | .047302 | +14.02% | 9.90 |
| 1 | D · mo-d | .007005 | .023753 | .045096 | +8.70% | 9.60 |

### Second full validation · 100,000 updates

At 800,000 targets, λ = 0.3 has the lowest mean on all three measures. Its +8 µs MSE is **15.82% lower than A and 12.90% lower than 0.1**, winning both comparisons on all 16 simulations.

| λ | Fit | Reset +2 µs | Mean 1–4 | +8 µs | +8 µs vs A | Optimizer H100·h |
|---:|---|---:|---:|---:|---:|---:|
| 0 | A · m222 | .008101 | .032358 | .065790 | — | 6.27 |
| 0.1 | mr-010 | .008133 | .031622 | .063588 | −3.35% | 6.64 |
| 0.3 | mr-030 | .007994 | .028434 | .055384 | −15.82% | 6.60 |
| 1 | D · mo-d | .008025 | .030497 | .061061 | −7.19% | 6.39 |

**The ordering changes with training.** On the same 256 fixed monitor origins, 0.3 beat 0.1 at +8 µs in 16/16 simulations at 100k. At 140k, 0.1 beats 0.3 in 14/16 (.041762 vs .043847). Monitor scores are not full validation scans.

### First full validation · 50,000 updates

At 400,000 training targets per fit, λ = 0.1 lowers +8 µs MSE by **5.28% vs A** (14/16 simulations) and **8.44% vs 0.3** (10/16). D has the lowest mean at this checkpoint, 3.13% below 0.1 at +8 µs. This is the first of eight planned scans; no autonomous physics results yet for the two new fits.

| λ | Fit | Reset +2 µs | Mean 1–4 | +8 µs | +8 µs vs A | Optimizer H100·h |
|---:|---|---:|---:|---:|---:|---:|
| 0 | A · m222 | .010486 | .035801 | .066506 | — | 3.10 |
| 0.1 | mr-010 | .010426 | .034507 | .062996 | −5.28% | 3.29 |
| 0.3 | mr-030 | .010505 | .036712 | .068806 | +3.46% | 3.28 |
| 1 | D · mo-d | .010382 | .033628 | .061025 | −8.24% | 3.17 |

Full scans cover all 16 validation simulations: 12,144 reset and 12,096 four-step origins. A/D curves extend to 400k from earlier fits. New curves end at the last verified monitor.

### Preflight · 1 January 2027

Both fits started at 16:03 CET. Both passed exact restart, matched the A/D initial weights and draw stream, and reproduced the same step-zero scores. The disposable probe used 8 warmups and 100 timed updates per fit, concurrent on four H100s each. Probe time is not included in optimizer hours.

| Weight | Training targets/s | Evaluation predictions/s | Peak GiB/GPU | Relative loss discrepancy | Gradient cosine |
|---|---:|---:|---:|---:|---:|
| 0.1 | 127.31 | 1,105.6 | 1.60 | .000249 | .999988 |
| 0.3 | 133.37 | 1,108.2 | 1.60 | .000255 | .999988 |

Discrepancies compare BF16 distributed training against FP32. These short timings are not sustained speed measurements. The two objectives differ, so compare unpenalized validation MSE, not raw training losses.

### Completed controls

Historical terminal 400k checkpoints. Validation MSE excludes the penalty. +8 µs is the fourth lead, not the four-step mean.

| Fit | λ | Training reset | Validation reset | Mean 1–4 | +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|---:|
| A · m222 | 0 | .004749 | .004926 | .015373 | .028712 | 25.09 |
| D · mo-d | 1 | .004752 | .004931 | .015204 | .028172 | 25.63 |

Mean normalized absolute errors over six physical quantities, measured on the same 16 validation simulations at each site. Lower is better. Both controls have complete support at these sites, not necessarily every radius.

| Fit | Cold edge | Cold separatrix | Cold SOL | Warm edge | Warm separatrix | Warm SOL | Warm stable |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | .5295 | .4770 | .6073 | .2180 | .2896 | .2522 | 0/16 |
| D | .4464 | .6936 | .6006 | .1724 | .2733 | .2822 | 5/16 |

Neither control passes a cold whole-grid check. D supports all 16 cold and warm profiles and matches warm particle flux within 20% in 13/16 runs. Ion heat flux accounts for 95% of the net increase in cold Separatrix Error. [Signed decomposition](../m-overlap/physics/README.md#which-quantity-changed-the-error)

## Reproduction

Run `compare.py CONTROLS D_CONTROLS NEW OUT --deployment d711f628823cbdfbd48fb996297bbba0a61c8750 --physics m222 mr-010 mr-030 mo-d` with the verified evidence directories, E1 and the repository on the Python path, and Matplotlib 3.11.2. The reducer checks the coefficient, initialization, full input contract and draw stream. Compare scores only at shared steps and identical evaluation scope. Never substitute a live monitor score for a full scan or a terminal physics result.

[Replay diagnostics](replays.py) take the same paths and deployment, with a fresh destination. The default requires all four terminal ledgers. `--controls-only` checks historical A/D. Profile scores use common support across the selected roster; each of the six pairwise contrasts separately intersects the two models’ supported runs. First-step and late warm validity, radial alternation and four-power thermal drift follow the [stability definitions](../m-overlap/physics/stability.md).
