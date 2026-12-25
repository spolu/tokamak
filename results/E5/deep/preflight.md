# Deep XXL · Exact restart check failed

**25 December 2026. Zero production updates.** The 12-block model completed the training-only probe on a dedicated eight-H100 SXM host. Saving and reading back the checkpoint succeeded. Replaying the next optimizer step after restoring it did **not** reproduce identical parameters. The admission gate rejected the fit. There was no second attempt, validation score, checkpoint selection or physics replay.

[Training revision](https://github.com/spolu/tokamak/commit/4de22291888c6d22372b3bbfe74c497c458bd518) · [Probe](../../../e1/forecast/e5_probe.py) · [Design](README.md)

## What the probe measured

| Check | Result |
|---|---:|
| Global batch / ranks / local batch | 8 / 8 / 1 |
| Ordered sampler vs independent replay | Match through 108 updates |
| FP32 relative L2 objective | 1.27233851 |
| BF16 DDP relative L2 objective | 1.27233768 |
| Relative difference | 0.0000656% |
| Gradient cosine | 0.9999811 |
| Training throughput | 65.162 targets/s |
| BF16 scoring throughput | 153.316 predictions/s |
| Peak PyTorch allocation per device | 20.31 GiB |
| Checkpoint / save and readback | 2,300,078,715 bytes / 54.33 s |
| Maximum absolute parameter difference after the repeated step | **1.4901161193847656 × 10⁻⁸** |
| Exact next update | **Failed** |

All 220 training and 16 validation inputs were authenticated and packed, 440,000,094,157 bytes. The training-only calibration, normalization and persistence records matched E5. The CPU check reproduced the original six-block initialization. The new model has 191,632,456 parameters. The worker used PyTorch 2.11.0+cu130, CUDA 13.0 and NCCL 2.28.9. All GPU pairs reported NV18 links.

**Two distinct numerical checks.** The initial FP32 comparison uses four independent, disjoint pairs, then averages their gradients explicitly. The same examples feed BF16 DDP, one per rank. This passed the 2% relative objective and 0.98 gradient-cosine thresholds. For throughput, the probe discarded eight warmup updates before timing 100 updates and 17,600 training-window predictions. The 220 training runs split 28/28/28/28/27/27/27/27 across ranks. The score rate uses the global count and slowest rank.

The restart check saves model, optimizer, scheduler, sampler and every rank’s RNG state after step 108. It takes one more update, restores the local checkpoint and repeats that update. The ordered draw and LR checks passed. The reported difference is the maximum over parameters and ranks, not a forecast error or a difference between two stored copies. The record does not pinpoint the first divergent operation. Nondeterministic arithmetic is a hypothesis, not a confirmed cause. A diagnostic retry should compare the pre-step weights and optimizer, forward outputs, gradients before and after reduction, and the final optimizer update, retaining the zero-difference requirement.

## Timing, not a completed fit

The measurements imply **17.35 hours after admission**, including 13.64 h for 3.2M training targets, 1.86 h for scoring with a 20% allowance, 0.60 h for 40 checkpoints and 1.25 h for terminal physics and overhead. This excludes staging and preflight. There was enough time left on the lease. No model quality or end-to-end speed claim follows from the estimate.

```python
hours = (3_200_000 / 65.16207355 + 1.2 * 854_987 / 153.3163168 + 40 * 54.32733568) / 3600 + 1.25
```

## Verification and release

The private archive contains eight objects totaling 2,300,303,499 bytes, including the disposable probe checkpoint. The guest verified its write before testing recovery. A separate conditional readback of all checkpoint bytes matched the original SHA-256 and object version. No production artifacts exist. The worker and independent watchdog retired by 14:05:54 CET. A separate inventory check confirmed both hosts, dedicated volumes, temporary addresses, security groups and watchdog credentials absent. Estimated leases: **€7.53** (€7.51 worker, €0.02 watchdog), excluding persistent storage and tax. The other experiments used separate resources.

## Second attempt

**25 December · exact restart passed on all eight ranks.** The [deterministic retry](https://github.com/spolu/tokamak/commit/29ffece8845ea4c66edb0ee8107dace4fcbd92df) also reproduced the original deep initialization and all 108 ordered draws. No rank had a different prediction, local gradient, reduced gradient, weight tensor or AdamW state. Both pre- and post-update state checks matched. The maximum absolute parameter difference was **zero**. Several numerical settings changed together, so this does not identify which accounted for the first discrepancy.

| Training-only probe | First | Second |
|---|---:|---:|
| Targets/s | 65.16 | 45.15 |
| Predictions/s | 153.32 | 150.25 |
| Checkpoint and verification (s) | 54.33 | 124.36 |
| Gradient cosine | 0.999981 | 0.999981 |
| Exact replay | No | Yes |
| Projected time from admission | 17.35 h | 24.21 h |

The second attempt had only 20.60 h left. The estimate included 19.69 h of training, 1.90 h of scoring, 1.38 h of checkpointing and 1.25 h of allowances. The timing gate blocked production before the first update. Saving even the entire checkpoint overhead would not have made the run fit.

The eight private objects totaled 2,300,304,275 bytes. An independent conditional read verified the full 2,300,078,715-byte checkpoint. Worker and guardian retired by 16:26:15 CET. We independently rechecked both hosts, volumes, temporary addresses, groups and watchdog credentials. Estimated leases €8.15 for this attempt, **€15.68 combined** before persistent storage and tax.
