# Deep XXL · Production launch

**25 December 2026, 16:48:07 CET.** The 12-block model started training from scratch on eight H100 SXMs with an independently verified shutdown guard. The two earlier probes stopped before production. No probe updates enter training. All three attempts use separate storage prefixes.

[Plan](README.md) · [Training revision](https://github.com/spolu/tokamak/commit/b06296db4bb7a89785e23057802abd12e536f8fa) · [Previous checks](preflight.md) · [Matched comparison code](compare.py)

## What changed

| Training-only probe | Second | Third |
|---|---:|---:|
| Targets/s · 100 updates after 8 warmups | 45.15 | 51.75 |
| BF16 predictions/s · 17,600 predictions | 150.25 | 156.71 |
| Save and verify 2.30 GB checkpoint | 124.36 s | 17.49 s |
| Gradient cosine vs FP32 | 0.999981 | 0.999981 |
| Maximum absolute weight difference on replay | 0 | 0 |
| Hours projected after admission | 24.21 | 20.44 |

Training throughput improved 14.6%. Save and verification time fell 85.9%. We allowed cuDNN attention under strict deterministic algorithms, omitted redundant fills of buffers written before use and checked up to four 16 MiB storage ranges concurrently. The reader pins the object version and hashes all bytes in order. Hosts, storage traffic and multiple settings differed; this is not an isolated timing ablation.

The guest verified the original six-block CPU initialization and the first attempt’s 12-block initialization. All eight ranks reproduced all seven checks: model and optimizer before the step, forward prediction, gradients before and after reduction, and model and optimizer after the step. The restarted draw, LR, loss and gradient norm also matched exactly. Peak allocation was 20.31 GiB per device. The FP32 vs BF16 relative objective difference was 0.00135%.

## Workload

The worker authenticated and packed 440,000,094,157 bytes from 220 training and 16 validation simulations. No test access. The calibration, transforms, persistence reference, 3.2M-target ordered stream and run configurations matched the comparison contract. The first matched full validation against the six-block relative L2 control is at 50,000 optimizer updates (400k vs 200k examples). At equal exposure the comparison is 400k vs 400k examples, or 50k vs 100k updates. The XL B8 comparison matches both clocks. Do not equate any of these with a depth-only comparison.

The first 500 production updates (4,000 targets) sustained **51.18 targets/s**. Independent readback verified the run identity, initial monitor, update numbers, target counts, finite losses and gradient norms, and each scheduled LR. At 16:50 CET all eight GPU utilization samples were between 88% and 99%. The first trained monitor comes at 10k updates, not at launch.

The estimate allows 17.18 h of optimizer work, 1.82 h of scoring, 0.19 h of checkpointing and 1.25 h of other work and headroom. There were 25.39 h available at admission. This is a timing estimate, not a result on forecast quality or autonomous physics.
