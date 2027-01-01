# E5 · M222 · Four one-step losses

[Experiment plan and formulas](PLAN.md) · [Frozen implementation](https://github.com/spolu/tokamak/tree/284e29e7bf1a15f906d0a40c4aad095b7406c73c/e1/forecast) · [MSE control A](../m-patch/README.md) · [Earlier stability evidence](../m-overlap/physics/stability.md)

**1 January 2027 · all four fits training.** Production began at 20:39:55 CET. At 20:41:25, all four had 500 verified updates (4,000 targets each). Initial training and validation measurements matched A exactly. The first trained monitor is at 10k updates, the first full validation at 50k. No post-training physics yet.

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
