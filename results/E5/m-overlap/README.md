# E5 · Overlap and moment realizability

[Plan](PLAN.md) · [M patch controls](../m-patch/README.md) · [Training and validation](train-valid.png) · [Validation by exposure and compute](progress.png) · [Scores](progress.csv) · [Paired changes](matched.csv)

## 31 December · First fixed monitor, 10,000 updates

**C and E are training.** At 80,000 targets, overlap with MSE (C) lowered reset MSE by 6.7% vs A and 6.8% vs B. Adding the realizability term (E) raised reset MSE by 0.28% vs C. This is the first monitor after warmup, not a full scan or a test of physical admissibility. No result for D or FCN3-style: the second host could not start.

| Fit | Training reset | Validation reset | Four-step mean | +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| A · 222 | .025040 | .024713 | .065437 | .107783 | .614 |
| B · 122 | .025168 | .024739 | .065866 | .110269 | .724 |
| C · O222 | .023248 | .023055 | .061771 | .102916 | .724 |
| E · O222 + realizability | .023310 | .023119 | .063196 | .105834 | .729 |

All columns compare the same 10,000 updates. C beat A on reset in 16/16 simulations and on the fourth step in 11/16. E beat C in 5/16 and 6/16 respectively. All reported errors are standardized MSE without the training penalty. Monitors use 16 fixed origins per simulation: 3,520 training and 256 validation. Full validation starts at 50,000 updates. Historical A and B curves extend to 400,000. One seed per fit.

**Preflight.** Concurrent four-rank probes passed numerical checks and exact restart. C/E measured 125.4/122.3 training targets/s and 620.0/616.9 evaluation predictions/s. Peak allocated memory: 2.80 GiB per GPU. Relative loss differences vs FP32 were 0.0204%/0.0222%, gradient cosines both above .99998. These rates are probes, not end-to-end throughput.

[Reducer](compare.py) · [Training source](https://github.com/spolu/tokamak/commit/9dbfc75dbf7cc9697e34e4eef817cf92fc4a90f5)
