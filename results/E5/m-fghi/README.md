# E5 · M222 · Four one-step losses

[Experiment plan and formulas](PLAN.md) · [Frozen implementation](https://github.com/spolu/tokamak/tree/284e29e7bf1a15f906d0a40c4aad095b7406c73c/e1/forecast) · [MSE control A](../m-patch/README.md) · [Earlier stability evidence](../m-overlap/physics/stability.md)

**1 January 2027 · 22:20 CET · all four fits training.** F leads at the first full validation. At +8 µs it beats A, G, H and I in all 16 simulations against each. No post-training physics yet. Production began at 20:39:55 CET. Initial training and validation measurements matched A exactly.

[Training and validation](train-valid.png) · [Validation by compute](progress.png) · [Scores](progress.csv) · [Matched comparisons](matched.csv)

## First full validation · 50,000 updates

All fits at 400,000 training targets. Unpenalized standardized MSE over 16 validation simulations. Wins count simulations with strictly lower +8 µs error than A, not independent geometries.

| Fit | Reset +2 µs | Mean 1–4 | +8 µs | +8 µs vs A | Wins | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|---:|
| A · MSE | .010486 | .035801 | .066506 | — | — | 3.10 |
| F · Relative L2 | .009531 | .028528 | .051771 | −22.15% | 16/16 | 1.92 |
| G · Radial MSE | .014670 | .038802 | .066583 | +0.12% | 9/16 | 1.88 |
| H · Temperature variance | .010526 | .036470 | .067667 | +1.75% | 5/16 | 1.90 |
| I · Ion heat | .010462 | .035186 | .064817 | −2.54% | 11/16 | 1.96 |

F cuts reset error by 9.11% (15/16 wins) and four-step mean error by 20.32% (16/16) against A. G increases reset error by 39.90%, losing all 16 comparisons. H and I target physical statistics; short forecast MSE alone cannot establish whether those improve.

**80k monitor, 256 fixed origins only.** F still has the lowest mean +8 µs error (.061559 vs A .077468, −20.54%, 13/16 wins). G now beats A by 13.92% at this lead despite 31.31% higher reset MSE. H and I trail A by 5.86% and 11.00%. Wait for the 100k full scan before interpreting these changes.

At the latest verified update F/G/H/I reached 83.5k/85k/84k/81.5k of 400k. Aggregate throughput was 463 targets/s over their respective last 500 updates. One utilization snapshot averaged 80.6% across the node.

One node runs four independent fits concurrently on disjoint pairs of H100s. No rollout gradient, realizability penalty, masking or clipping. The common M222, C4, B8, seed-17 initialization and all 40 ordered training intervals match A. Each new rank receives four contiguous targets. Historical A used four ranks and two targets per rank, so floating-point reduction order can differ.

## First 500 production updates

| Fit | Training targets/s | Updates verified |
|---|---:|---:|
| F | 116.68 | 500 |
| G | 117.99 | 500 |
| H | 115.30 | 500 |
| I | 113.12 | 500 |

Aggregate 463.09 targets/s across independent fits. GPU utilization averaged 83.5% in one eight-device snapshot, not over the full training interval.

## Simultaneous preflight

Eight warmups, 100 timed updates per fit. Disposable probes, not training progress. All four passed exact replay, including gradients and optimizer state. Peak allocation 2.92 GiB per GPU. Relative loss discrepancy compares BF16 and FP32 on the same batch for each objective. Gradient cosine compares reduced parameter gradients.

| Fit | GPUs | Targets/s | Eval frames/s | Loss discrepancy | Gradient cosine | Projected optimizer h |
|---|---|---:|---:|---:|---:|---:|
| F · Relative L2 | 0–1 | 119.39 | 555.66 | 0.0115% | .999984 | 7.45 |
| G · Radial MSE | 2–3 | 117.56 | 555.38 | 0.0174% | .999987 | 7.56 |
| H · MSE + temperature variance | 4–5 | 115.11 | 556.73 | 0.0249% | .999984 | 7.72 |
| I · MSE + signed ion heat | 6–7 | 112.77 | 554.80 | 0.0245% | .999987 | 7.88 |

Throughput totals **464.83 training targets/s** across eight GPUs. Projection assumes 3.2M targets per fit and excludes staging, scoring, checkpoint publication and autonomous physics. The admission estimate, including safety allowance, was 10.80 hours with 23.55 hours left before production cutoff. Concurrent durations are not additive.

## Frozen training-only coefficients

The calibration process used a separate FP32 model at the common initialization and the first 64 training examples, with no parameter updates. The mean per-example output-gradient norm of standardized MSE was **0.00653192**. Both auxiliaries contribute 10% of this norm on average at calibration. The coefficients stay fixed, not the gradient ratio.

| Auxiliary | Mean unweighted output-gradient norm | Coefficient |
|---|---:|---:|
| H · log temperature variance | 50.3783 | 1.2965729056 × 10⁻⁵ |
| I · signed ion heat | 270,020.6150 | 2.4190436540 × 10⁻⁹ |

The small coefficients reflect the large gradients of the regularized observables at initialization. They do not measure transport accuracy. G assigns 34.67% of total loss weight to the outer six radial cells, compared with 16.67% under uniform MSE. These are weights, not shares of observed error.

Use the same unpenalized validation MSE for all five fits, never the raw training objectives. At termination, report the actual checkpoint, 16 cold and 16 warm FP32 trajectories per new fit, physical failures and six site errors. Instantaneous temperature variance and ion heat are training proxies, not the 100-frame evaluation statistics.
