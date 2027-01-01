# E5 · M222 realizability weight

[Plan](PLAN.md) · [Single-step loss formulas](objectives.md) · [Implementation](https://github.com/spolu/tokamak/commit/d711f628823cbdfbd48fb996297bbba0a61c8750) · [Comparison code](compare.py) · [Prior physics analysis](../m-overlap/physics/stability.md)

The unit-weight penalty improved warm physical validity, but cold Separatrix Error increased. Do smaller weights preserve the benefit at lower cost to transport accuracy? Two new fits test λ = 0.1 and 0.3. All four models use fixed 2×2×2 patches, 3,615,240 parameters, C4 B8, seed 17 and the same startup-weighted draws. Only one-step MSE and the weighted realizability term contribute gradients.

## Full validation · 300,000 and 350,000 updates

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

## Fifth full validation · 250,000 updates

At 2M targets, **A has the lowest reset MSE; λ = 0.3 has the lowest four-step and +8 µs MSE**. At +8 µs, 0.3 improves on A by 7.33% and on 0.1 by 13.37%, each in 12/16 simulations. Neither new fit has terminal physics yet.

| λ | Fit | Reset +2 µs | Mean 1–4 | +8 µs | +8 µs vs A | Optimizer H100·h |
|---:|---|---:|---:|---:|---:|---:|
| 0 | A · m222 | .005735 | .020253 | .040043 | — | 15.69 |
| 0.1 | mr-010 | .005774 | .021245 | .042837 | +6.98% | 16.64 |
| 0.3 | mr-030 | .005760 | .019301 | .037108 | −7.33% | 16.51 |
| 1 | D · mo-d | .005767 | .020254 | .039869 | −0.44% | 16.02 |

## Halfway · 200,000 updates

At 1.6M targets, **λ = 0.3 has the lowest reset MSE, D the lowest four-step and +8 µs MSE**. The two intermediate weights differ by only 0.56% at +8 µs (0.3 wins 9/16 cases). Both are within 1% of the unpenalized control at that lead. No autonomous physics results yet for either new fit.

| λ | Fit | Reset +2 µs | Mean 1–4 | +8 µs | +8 µs vs A | Optimizer H100·h |
|---:|---|---:|---:|---:|---:|---:|
| 0 | A · m222 | .006288 | .020567 | .038948 | — | 12.55 |
| 0.1 | mr-010 | .006301 | .020718 | .039223 | +0.71% | 13.30 |
| 0.3 | mr-030 | .006265 | .020562 | .039003 | +0.14% | 13.21 |
| 1 | D · mo-d | .006285 | .020367 | .038253 | −1.78% | 12.81 |

[Training and validation](train-valid.png) · [Validation by compute](progress.png) · [Scores](progress.csv) · [Matched comparisons](matched.csv)

## Third full validation · 150,000 updates

The full scan confirmed the 140k monitor reversal. λ = 0.1 beat 0.3 in **16/16** simulations on all three measures. Its +8 µs error was 13.77% lower. At 100k the same 16 simulations all favored 0.3. Neither advantage held through 200k.

| λ | Fit | Reset +2 µs | Mean 1–4 | +8 µs | +8 µs vs A | Optimizer H100·h |
|---:|---|---:|---:|---:|---:|---:|
| 0 | A · m222 | .006939 | .022296 | .041485 | — | 9.41 |
| 0.1 | mr-010 | .006928 | .022027 | .040787 | −1.68% | 9.98 |
| 0.3 | mr-030 | .007032 | .024570 | .047302 | +14.02% | 9.90 |
| 1 | D · mo-d | .007005 | .023753 | .045096 | +8.70% | 9.60 |

## Second full validation · 100,000 updates

At 800,000 targets, λ = 0.3 has the lowest mean on all three measures. Its +8 µs MSE is **15.82% lower than A and 12.90% lower than 0.1**, winning both comparisons on all 16 simulations.

| λ | Fit | Reset +2 µs | Mean 1–4 | +8 µs | +8 µs vs A | Optimizer H100·h |
|---:|---|---:|---:|---:|---:|---:|
| 0 | A · m222 | .008101 | .032358 | .065790 | — | 6.27 |
| 0.1 | mr-010 | .008133 | .031622 | .063588 | −3.35% | 6.64 |
| 0.3 | mr-030 | .007994 | .028434 | .055384 | −15.82% | 6.60 |
| 1 | D · mo-d | .008025 | .030497 | .061061 | −7.19% | 6.39 |

**The ordering changes with training.** On the same 256 fixed monitor origins, 0.3 beat 0.1 at +8 µs in 16/16 simulations at 100k. At 140k, 0.1 beats 0.3 in 14/16 (.041762 vs .043847). Monitor scores are not full validation scans.

## First full validation · 50,000 updates

At 400,000 training targets per fit, λ = 0.1 lowers +8 µs MSE by **5.28% vs A** (14/16 simulations) and **8.44% vs 0.3** (10/16). D has the lowest mean at this checkpoint, 3.13% below 0.1 at +8 µs. This is the first of eight planned scans; no autonomous physics results yet for the two new fits.

| λ | Fit | Reset +2 µs | Mean 1–4 | +8 µs | +8 µs vs A | Optimizer H100·h |
|---:|---|---:|---:|---:|---:|---:|
| 0 | A · m222 | .010486 | .035801 | .066506 | — | 3.10 |
| 0.1 | mr-010 | .010426 | .034507 | .062996 | −5.28% | 3.29 |
| 0.3 | mr-030 | .010505 | .036712 | .068806 | +3.46% | 3.28 |
| 1 | D · mo-d | .010382 | .033628 | .061025 | −8.24% | 3.17 |

Full scans cover all 16 validation simulations: 12,144 reset and 12,096 four-step origins. A/D curves extend to 400k from earlier fits. New curves end at the last verified monitor.

## Preflight · 1 January 2027

Both fits started at 16:03 CET. Both passed exact restart, matched the A/D initial weights and draw stream, and reproduced the same step-zero scores. The disposable probe used 8 warmups and 100 timed updates per fit, concurrent on four H100s each. Probe time is not included in optimizer hours.

| Weight | Training targets/s | Evaluation predictions/s | Peak GiB/GPU | Relative loss discrepancy | Gradient cosine |
|---|---:|---:|---:|---:|---:|
| 0.1 | 127.31 | 1,105.6 | 1.60 | .000249 | .999988 |
| 0.3 | 133.37 | 1,108.2 | 1.60 | .000255 | .999988 |

Discrepancies compare BF16 distributed training against FP32. These short timings are not sustained speed measurements. The two objectives differ, so compare unpenalized validation MSE, not raw training losses.

## Completed controls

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

Run `compare.py CONTROLS D_CONTROLS NEW OUT --deployment d711f628823cbdfbd48fb996297bbba0a61c8750 --physics m222 mo-d` with the verified evidence directories, E1 and the repository on the Python path, and Matplotlib 3.11.2. Include new model IDs in `--physics` only after terminal verification. The reducer checks the coefficient, initialization, full input contract and draw stream. Compare scores only at shared steps and identical evaluation scope. Never substitute a live monitor score for a full scan or a terminal physics result.

[Replay diagnostics](replays.py) take the same paths and deployment, with a fresh destination. The default requires all four terminal ledgers. `--controls-only` checks historical A/D. Profile scores use common support across the selected roster; each of the six pairwise contrasts separately intersects the two models’ supported runs. First-step and late warm validity, radial alternation and four-power thermal drift follow the [stability definitions](../m-overlap/physics/stability.md).
