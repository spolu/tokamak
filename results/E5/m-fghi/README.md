# E5 · M222 · Four one-step losses

[All eight M222 objectives](../m222/README.md) · [Experiment plan and formulas](PLAN.md) · [Frozen implementation](https://github.com/spolu/tokamak/tree/284e29e7bf1a15f906d0a40c4aad095b7406c73c/e1/forecast) · [MSE control A](../m-patch/README.md) · [Earlier stability evidence](../m-overlap/physics/stability.md)

**2 January 2027 · complete.** F (relative L2) gave the lowest forecast MSE, cutting +8 µs error **12.29%** versus A. But its cold Separatrix Error more than doubled (.4770 → 1.0875). G passed the most warm power tests (17/21), yet its cold particle flux nearly vanished. **No fit passed the warm physics screen.**

[Training and validation](train-valid.png) · [Validation by compute](progress.png) · [Scores](progress.csv) · [Matched comparisons](matched.csv) · [Autonomous forecasts](physics/physics.png) · [Site errors and support](site-errors.md)

## Terminal forecast · 400,000 updates

Best full reset and terminal checkpoints coincided at 3.2M targets for all five fits. Unpenalized standardized MSE over 16 validation simulations: 12,144 reset and 12,096 four-step origins. Wins count lower +8 µs MSE than A.

| Fit | Reset +2 µs | Mean 1–4 | +8 µs | +8 µs vs A | Wins | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|---:|
| A · MSE | .004926 | .015373 | .028712 | — | — | 25.09 |
| F · Relative L2 | .004770 | .013711 | .025182 | −12.29% | 14/16 | 15.30 |
| G · Radial MSE | .006619 | .018348 | .032874 | +14.50% | 0/16 | 15.10 |
| H · Temperature variance | .004936 | .015330 | .028574 | −0.48% | 7/16 | 15.27 |
| I · Ion heat | .004924 | .015374 | .028705 | −0.02% | 8/16 | 15.86 |

F cut reset MSE 3.15% and four-step mean MSE 10.81%. G raised reset MSE 34.38%. One seed, four geometries × four powers, no sealed test. F–I used two H100s each versus four for historical A. Identical initialization and draws do not guarantee identical reduction order.

## Terminal physics · uninterrupted FP32

Each fit completed 16 cold and 16 warm trajectories (12,640 and 1,600 predictions). Cold starts use G₀ and null padding; warm starts use four observations before the final 100 frames. No resets or corrections. All beat persistence on reset MSE. Each failed every whole-grid check, cold and warm: **0/16 stable warm runs**. Eligibility requires beating persistence, 16 stable runs including midplane and density checks, and all 21 power tests.

| Fit | Midplane passes cold / warm (of 16) | Warm power edge / sep / SOL (of 7 each) | Total | Tₑ + Tᵢ only | Warm nonpositive T∥e cells, first / last 50¹ |
|---|---:|---:|---:|---:|---:|
| A | 9 / 8 | 5 / 5 / 5 | 15/21 | 0/6 | 39.3 / 119.0 |
| F | 4 / 15 | 7 / 6 / 2 | 15/21 | 3/6 | 213.7 / 313.6 |
| G | 11 / 14 | 4 / 6 / 7 | 17/21 | 3/6 | 43.8 / 76.5 |
| H | 6 / 3 | — | — | — | 29.5 / 192.5 |
| I | 6 / 5 | 6 / 5 / 5 | 16/21 | 2/6 | 106.8 / 291.3 |

¹ Mean per frame per run. Midplane counts compare the final 100 frames. [Power tests](physics/power.csv) compare the 16-run median absolute log power ratio to the training 90th percentile, independently of grid failure. H lacked a warm density ratio on `00225`: 15/16 supported for every test, **no resolved median**, not zero passes. F gained both edge temperature tests and separatrix Tₑ versus A but lost SOL nₑ and both spectral tests there. G passed all seven SOL tests.

[Screen results](physics/screens.csv) · [Grid violations](physics/violations.csv) · [Warm validity](physics/validity.csv) · [Amplitude and correlation](physics/amplitude.csv) · [Thermal dips](physics/holes.csv)

### Final 100 frames · six site errors

Lower is better. Normalize absolute errors by the 16-run mean absolute Gkeyll value per quantity and site, then average nₑ, Tₑ, Tᵢ, turbulent Γ and conductive Qₑ and Qᵢ equally. Nonpositive density excludes a site, never scored as zero. **Available → matched** across all five fits, usable counts in parentheses out of 16. Single entries are identical on both supports.

| Fit | Cold edge | Cold Separatrix Error | Cold SOL | Warm edge | Warm Separatrix Error | Warm SOL |
|---|---:|---:|---:|---:|---:|---:|
| A | .5295 (16) | .4770 (16) | .6073 (16) → .6231 (13) | .2180 (16) | .2896 (16) → .2654 (15) | .2522 (16) |
| F | .6597 (16) | 1.0875 (16) | .5786 (16) → .6398 (13) | .0982 (16) | .2805 (16) → .2909 (15) | .2907 (16) |
| G | 1.1145 (16) | .7424 (16) | .7613 (16) → .8424 (13) | .1892 (16) | .3858 (16) → .4034 (15) | .1824 (16) |
| H | .4976 (16) | .5516 (16) | .8475 (16) → .9086 (13) | .2205 (16) | .3727 (15) | .6401 (16) |
| I | .5467 (16) | .4730 (16) | .5735 (13) | .1824 (16) | .2796 (16) → .2805 (15) | .2982 (16) |

F's apparent cold SOL and warm separatrix gains over A reverse on the five-fit intersection. I lacks three cold SOL sites; H lacks one warm separatrix site. [Per-run support](site-errors-by-run.csv) · [Pairwise changes and contributions](physics/site-pairs.csv)

### Coverage, signed transport and heating

[Supported radii](physics/rollouts.csv) out of 544 (34 × 16), complete profiles in parentheses. Γ counts within 20% of Gkeyll at the separatrix. Heat errors are mean absolute differences of **signed** Qᵢ, kW/m². All use the final 100 frames, except heating.

| Fit | Cold radii (profiles) | Warm radii (profiles) | Cold Γ | Warm Γ | Qᵢ error cold / warm | Cold ΔTᵢ (eV) |
|---|---:|---:|---:|---:|---:|---:|
| A | 542 (14) | 542 (14) | 7/16 | 8/16 | 1.69 / 1.43 | +2.72 |
| F | 532 (11) | 544 (16) | 5/16 | 10/16 | 5.56 / 1.68 | +34.20 |
| G | 499 (2) | 542 (15) | 0/16 | 12/16 | 1.36 / 2.55 | −2.25 |
| H | 522 (8) | 531 (11) | 5/16 | 6/15 | 2.65 / 2.11 | — |
| I | 483 (9) | 537 (9) | 2/16 | 8/16 | 1.81 / 1.50 | −1.08 |

- F's Qᵢ term accounts for +.4720 of the +.6105 cold Separatrix Error increase. I did not reduce final Qᵢ error versus A in either window. Its cold sign agreed in 8/16 versus A's 9/16. Warm H has 15 cases; all other heat means have 16.
- G's cold Γ was negative and below 0.3% of Gkeyll in magnitude in all 16 runs; mean Qₑ was −.001 vs +16.87 kW/m². Low absolute Qᵢ error alone does not establish transport. [Signed transport](physics/transport.csv) retains sampling and drift flags (B = Gkeyll, C = forecast).
- **Separate cold age, 800–998 µs:** mean separatrix Tᵢ response to 1 minus 0.1 MW across four geometries was +59.35 eV in Gkeyll. F came closest. H supported only 2/4 pairs, so no mean. No auxiliary stability plot: I lacked a complete four-power cold Tₑ bin at frames 200–249 (κ 1.8, δ +.60, 1 MW). No interpolation.

## Verification and retirement

Two builds of the [forecast](compare.py) and [replay](replays.py) reports produced byte-identical tables and figures. Checked 245 scores and 480 paired comparisons against source metrics. Both replay builds stopped at the unsupported temperature bin **after** producing the reported diagnostics. Reproduce the published tables and figure with `replays.py --without-stability`. This omits the separate four-power time series only. All warm stability checks remain in the report. The four concurrent fits used **61.53 optimizer H100·h** excluding A, staging and evaluation. Verified 958 objects per fit; total **3,845 objects, 35,906,534,147 bytes**. Worker and guardian retirement verified, temporary access revoked. **€283.00 estimated**, including guard, not an invoice.

## Historical milestones · 1 January 2027

Production began at 20:39:55 CET. Initial training and validation measurements matched A exactly. At 22:20 all four were training. F led the first full validation at +8 µs, beating A, G, H and I in all 16 simulations against each.

### First full validation · 50,000 updates

All fits at 400,000 training targets. Unpenalized standardized MSE over 16 validation simulations. Wins count simulations with strictly lower +8 µs error than A, not independent geometries.

| Fit | Reset +2 µs | Mean 1–4 | +8 µs | +8 µs vs A | Wins | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|---:|
| A · MSE | .010486 | .035801 | .066506 | — | — | 3.10 |
| F · Relative L2 | .009531 | .028528 | .051771 | −22.15% | 16/16 | 1.92 |
| G · Radial MSE | .014670 | .038802 | .066583 | +0.12% | 9/16 | 1.88 |
| H · Temperature variance | .010526 | .036470 | .067667 | +1.75% | 5/16 | 1.90 |
| I · Ion heat | .010462 | .035186 | .064817 | −2.54% | 11/16 | 1.96 |

F cuts reset error by 9.11% (15/16 wins) and four-step mean error by 20.32% (16/16) against A. G increases reset error by 39.90%, losing all 16 comparisons. H and I target physical statistics; short forecast MSE alone cannot establish whether those improve.

**80k monitor, 256 fixed origins only.** F still has the lowest mean +8 µs error (.061559 vs A .077468, −20.54%, 13/16 wins). G now beats A by 13.92% at this lead despite 31.31% higher reset MSE. H and I trailed A by 5.86% and 11.00%. These were interim measurements, not full scans.

At 22:20 F/G/H/I had reached 83.5k/85k/84k/81.5k of 400k. Aggregate throughput was 463 targets/s over their respective last 500 updates. One utilization snapshot averaged 80.6% across the node.

One node ran four independent fits concurrently on disjoint pairs of H100s. No rollout gradient, realizability penalty, masking or clipping. The common M222, C4, B8, seed-17 initialization and all 40 ordered training intervals match A. Each new rank receives four contiguous targets. Historical A used four ranks and two targets per rank, so floating-point reduction order can differ.

### First 500 production updates

| Fit | Training targets/s | Updates verified |
|---|---:|---:|
| F | 116.68 | 500 |
| G | 117.99 | 500 |
| H | 115.30 | 500 |
| I | 113.12 | 500 |

Aggregate 463.09 targets/s across independent fits. GPU utilization averaged 83.5% in one eight-device snapshot, not over the full training interval.

### Simultaneous preflight

Eight warmups, 100 timed updates per fit. Disposable probes, not training progress. All four passed exact replay, including gradients and optimizer state. Peak allocation 2.92 GiB per GPU. Relative loss discrepancy compares BF16 and FP32 on the same batch for each objective. Gradient cosine compares reduced parameter gradients.

| Fit | GPUs | Targets/s | Eval frames/s | Loss discrepancy | Gradient cosine | Projected optimizer h |
|---|---|---:|---:|---:|---:|---:|
| F · Relative L2 | 0–1 | 119.39 | 555.66 | 0.0115% | .999984 | 7.45 |
| G · Radial MSE | 2–3 | 117.56 | 555.38 | 0.0174% | .999987 | 7.56 |
| H · MSE + temperature variance | 4–5 | 115.11 | 556.73 | 0.0249% | .999984 | 7.72 |
| I · MSE + signed ion heat | 6–7 | 112.77 | 554.80 | 0.0245% | .999987 | 7.88 |

Throughput totals **464.83 training targets/s** across eight GPUs. Projection assumes 3.2M targets per fit and excludes staging, scoring, checkpoint publication and autonomous physics. The admission estimate, including safety allowance, was 10.80 hours with 23.55 hours left before production cutoff. Concurrent durations are not additive.

### Frozen training-only coefficients

The calibration process used a separate FP32 model at the common initialization and the first 64 training examples, with no parameter updates. The mean per-example output-gradient norm of standardized MSE was **0.00653192**. Both auxiliaries contribute 10% of this norm on average at calibration. The coefficients stay fixed, not the gradient ratio.

| Auxiliary | Mean unweighted output-gradient norm | Coefficient |
|---|---:|---:|
| H · log temperature variance | 50.3783 | 1.2965729056 × 10⁻⁵ |
| I · signed ion heat | 270,020.6150 | 2.4190436540 × 10⁻⁹ |

The small coefficients reflect the large gradients of the regularized observables at initialization. They do not measure transport accuracy. G assigns 34.67% of total loss weight to the outer six radial cells, compared with 16.67% under uniform MSE. These are weights, not shares of observed error.

Instantaneous temperature variance and ion heat are training proxies, not the 100-frame evaluation statistics.
