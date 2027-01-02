# E5 · XXL-D at two training durations

**Both fits started on 2 January 2027.** Each uses its own eight-H100 SXM node. Both passed the disposable preflight. Training started from scratch after each probe. No terminal physics results yet.

[Study plan](PLAN.md) · [Measured probes](benchmark.csv) · [Historical M-D / L-D / XL-D](../e5-scale/README.md) · [Training implementation](../../../e1/e5_xxl_d.py)

## Measured preflight · physical B8, one target per GPU

| Fit | Targets/s | Scoring predictions/s | Checkpoint + readback | Projected optimizer h | Projected H100·h |
|---|---:|---:|---:|---:|---:|
| XXL-D 3.2M | 99.82 | 312.33 | 21.56 s | 8.91 | 71.24 |
| XXL-D 1.6M | 99.45 | 312.90 | 10.14 s | 4.47 | 35.75 |

Each measurement covers 100 timed updates after eight warmups. Both probes matched the original six-block XXL initialization and the first 108 global D draws. Both restored the next update exactly. Relative BF16/DDP loss discrepancy vs FP32 was 0.0084%, gradient cosine 0.999989, peak allocation 5.75 GiB per GPU. Projections exclude validation, checkpoints and physics. The two checkpoint timings are single observations, not a measured schedule effect.

## How to read the comparison

Both fits use 95,958,088 parameters, C4 B8 H1, seed 17, standardized MSE plus realizability at weight 1, and the same 85/10/5 startup sampling. They share the first 1.6M ordered draws. The short fit warms up for 4k updates and decays through 200k; the long fit warms up for 8k and decays through 400k. At equal exposure the learning rates differ. The halfway checkpoint is not a substitute for the short fit.

[Benchmark reducer](benchmark.py) · [Forecast reducer](compare.py) · [Terminal physics reducer](replays.py) · [Frozen deployment](https://github.com/spolu/tokamak/commit/2f97dd5ba8355b76cc5e21f4bd8823bb5a40313d)
