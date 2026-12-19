# E1 · H=1 context and batch scans

**Frozen 18 December 2026.** Optimize only next-frame standardized MSE. Also evaluate four free predictions without gradients. Use the same Axial-T, train32 transforms, 32 training runs, 16 validation runs, AdamW, seed 17 and unmasked native fields as the [200k H=1 control](h1-200k.md). Test cases remain sealed.

## Early stops · 19 December, 07:54 CET

Both size-32 settings were stopped by request. Context 32 logged 153,600 training examples, with its last saved model and score at 152k. Batch 32 saved a model at 128k; the last score was at 124k. For both scans the last full evaluation shared by every setting is **100k**. Neither stopped fit was selected or resumed.

All four original workers were deleted after verification, including the 70 recovery checkpoints and 501 total objects from the two interrupted fits. The original scan leases cost an estimated €63.74 before tax and storage. The new [one-, two- and three-frame comparison](short-context.md) uses the same context-scan eligibility, batch size, seed and schedule. The plots below preserve the earlier snapshot.

## Partial results · 19 December, 07:40 CET

**The context curves nearly coincide at equal training-example counts, but separate at equal GPU time.** With a 30-minute training budget, context 4 reached 112k examples versus 20k for context 32. Their fixed-window reset validation MSEs were 0.02022 and 0.04396. At 100k examples the same two models scored 0.02061 and 0.02035, respectively.

| [Compute · measured H100 minutes](scans-compute.png) | [Data · sampled training examples](scans-partial.png) |
|---|---|
| ![Loss by H100 training time](scans-compute.png) | ![Loss by sampled training examples](scans-partial.png) |

[Estimated matrix FLOPs](scans-flops.png) · [Input frames processed](scans-input.png) · [Aggregate CSV](scans-partial.csv) · [Plot code](scans_partial.py)

Every view uses the same checkpoints. Curves stop at the last measurement. The numbers below each plot show fixed-window validation at the dotted budget, using the last measured checkpoint **at or below** that budget, never an interpolated loss. Full validation appears as hollow circles. Compare settings within each row: the two scans use different eligible origins.

- **GPU time:** cumulative `training_s` on one H100 PCIe, including sampling, forward/backward, AdamW and scheduler updates. Excludes setup, scoring and checkpoint transfers. This measures training time, not the lease or a hardware FLOP counter.
- **Training examples:** `batch × updates`. Each predicts one target. Repeated samples count again. These are not distinct dataset frames.
- **Input frame uses:** `examples × context length`. Overlapping histories count each use. This excludes targets and static inputs; it is not storage I/O. For example, contexts 4 and 8 both trained on the same 200,000 sampled targets. They processed 800,000 and 1,600,000 input frames respectively. [Batch results](batch-scan.md).
- **Estimated compute:** useful forward and backward matrix multiplies in the six-block Axial-T, including all three spatial axes and the causal temporal triangle. Count two FLOPs per multiply-add, excluding input gradients for the raw encoders. Exclude elementwise operations, optimizer work and kernel overhead. The estimate is 225, 449, 900 and 1,806 GFLOP per training example for contexts 4, 8, 16 and 32. At fixed context, batch size changes hardware utilization and updates, not these model FLOPs per example.

## Context · batch 4

| Real frames | History span | Updates | Eligible train +2 µs | Eligible valid +2 µs | Eligible valid four-step |
|---:|---:|---:|---:|---:|---:|
| 4 | 6 µs | 50,000 | 26,102 | 12,144 | 12,096 |
| 8 | 14 µs | 50,000 | 26,102 | 12,144 | 12,096 |
| 16 | 30 µs | 50,000 | 26,102 | 12,144 | 12,096 |
| 32 | 62 µs | 50,000 | 26,102 | 12,144 | 12,096 |

Restrict every model to origins with 32 consecutive inputs and the requisite targets. Supply **only the latest requested suffix** of the past. This keeps targets, revision transitions and available transients identical across the four fits without padding. Extend the temporal rotary positions; keep all learned parameter shapes fixed. Fit the eight-frame reference again on this restricted support. A larger context costs more per target, so compare against predicted frames and measured training time separately.

### Early context check · 12,000 predicted frames

All four runs reached update 3,000 with matching sampler states and learning rates. Independent checkpoint readback verified all four models and AdamW states. These are **fixed-window** scores at 6% of the training budget, not full validation or final rankings.

| Context | Training frames/s | Peak GiB | H=1 train | H=1 valid | H=4 train | H=4 valid | Valid +8 µs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 63.81 | 21.20 | 0.057611 | 0.056544 | 0.084534 | 0.084360 | 0.109633 |
| 8 | 38.26 | 23.83 | 0.058271 | 0.057267 | 0.083309 | 0.083074 | 0.105796 |
| 16 | 22.99 | 29.01 | 0.057753 | 0.056636 | 0.082063 | 0.081592 | 0.103414 |
| 32 | 12.58 | 39.29 | 0.057905 | 0.056736 | 0.083892 | 0.083137 | 0.107085 |

The 4-frame model processed 5.07× as many targets per training second as the 32-frame model. Reset validation MSE varied by less than 0.0008 across the four contexts. The 16-frame model had the lowest four-step mean and fourth-step MSE at this checkpoint.

### First full context comparison · 40,000 predicted frames

At 20% of the training budget, extending the history from 4 to 32 frames reduced **+8 µs validation MSE by 8.87%** (14 of 16 runs) and the four-step mean by 5.44% (12 of 16). It did not improve reset MSE. The 32-frame model used 5.07× the training time to reach this checkpoint. The final ranking is still open.

| Context | Reset train | Reset validation | Valid four-step mean | Valid +8 µs | Training GPU-min |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.032080 | 0.030913 | 0.069214 | 0.108249 | 10.45 |
| 8 | 0.032465 | 0.031281 | 0.068003 | 0.104282 | 17.42 |
| 16 | 0.032180 | 0.031047 | 0.066293 | 0.100930 | 29.00 |
| 32 | 0.032270 | 0.031067 | 0.065450 | 0.098651 | 53.01 |

All models used the same 10,000 updates, with matching sampler states and learning rates. Independent readback verified all four checkpoints and score files. Full validation uses 12,144 reset and 12,096 four-step origins. Training time excludes setup, checkpoint transfers and evaluation.

### Full context comparison · 100,000 predicted frames

At half the training budget, **8 frames had the lowest validation MSE on all three metrics**. The reset difference between 8 and 32 frames was just 0.000022. At +8 µs, context 8 scored 3.66% lower than context 32 (12 of 16 runs lower), with about one third the training time. Context 32 no longer beat context 4 at +8 µs: its MSE was 0.83% higher, with eight runs favoring each. This is a single-seed intermediate comparison, not a final context choice.

| Context | Reset train | Reset validation | Valid four-step mean | Valid +8 µs | Training GPU-min |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.020343 | 0.020136 | 0.048565 | 0.077588 | 26.15 |
| 8 | 0.020055 | 0.019890 | 0.047462 | 0.075369 | 43.58 |
| 16 | 0.020134 | 0.019998 | 0.049093 | 0.079507 | 72.54 |
| 32 | 0.019974 | 0.019912 | 0.048666 | 0.078234 | 132.53 |

Verified all four 25,000-update checkpoints and full score files on the same support as the 40k comparison. Sampler states and learning rates matched.

## Batch · context 8

| Physical batch | Updates | Warmup updates | Training frames |
|---:|---:|---:|---:|
| 4 | 50,000 | 1,000 | 200,000 |
| 8 | 25,000 | 500 | 200,000 |
| 16 | 12,500 | 250 | 200,000 |
| 32 | 6,250 | 125 | 200,000 |

Use the original eight-frame support: 26,870 training and 12,528 validation origins at +2 µs, 12,480 validation origins at four steps. Reuse the verified [direct H=1 control](h1-200k.md) for batch 4. For larger batches, concatenate consecutive groups of four draws from that same sampler **before** the forward pass. No gradient accumulation. All settings see the same ordered training examples. The number of optimizer updates varies. The two scans use different eligible origins: compare settings within a scan, not across the two tables.

### First full batch comparison · 40,000 predicted frames

Batch 4 had the lowest reset validation MSE. Batch 16 had the lowest four-step mean and fourth-step MSE. At +8 µs it improved on batch 4 by **20.17%**, with lower error on all 16 validation runs. This is an early checkpoint: batch 4 had already taken four times as many updates as batch 16.

| Batch | Updates | Reset train | Reset validation | Valid four-step mean | Valid +8 µs | Frames/s | Peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 10,000 | 0.033170 | 0.032329 | 0.074584 | 0.117615 | 37.94 | 23.83 |
| 8 | 5,000 | 0.037966 | 0.036719 | 0.072713 | 0.107595 | 42.70 | 29.02 |
| 16 | 2,500 | 0.049070 | 0.047540 | 0.072358 | 0.093898 | 44.38 | 39.32 |
| 32 | 1,250 | 0.060843 | 0.059177 | 0.078776 | 0.095169 | 45.32 | 59.88 |

All four batches fit without activation recomputation. Going from 16 to 32 increased training throughput by only 2.1% and raised peak allocation by 20.56 GiB. Independent readback verified all four checkpoint digests, matching sampler states, learning rates, input markers and normalization.

### Full batch comparison · 100,000 predicted frames

Batch 4 now leads on all three full validation metrics. It also leads on the fixed windows at the last checkpoint within 30 H100 training minutes, despite processing fewer examples than batch 32 (68k vs 80k). All four runs used matching inputs, sampler states and learning rates at 100k examples. The batch-4 model had eight times as many parameter updates as batch 32.

| Batch | Updates | Reset train | Reset validation | Valid four-step mean | Valid +8 µs | Training GPU-min |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 25,000 | 0.021034 | 0.020915 | 0.052091 | 0.084327 | 43.93 |
| 8 | 12,500 | 0.023872 | 0.023525 | 0.054114 | 0.084992 | 39.04 |
| 16 | 6,250 | 0.029916 | 0.029226 | 0.061204 | 0.092542 | 37.55 |
| 32 | 3,125 | 0.041387 | 0.040183 | 0.066702 | 0.090140 | 36.78 |

## Shared measurements

- Sample a uniform run, then a uniform eligible origin, with replacement. Train for 200,000 targets. Warm up linearly over 4,000 targets to 0.0003; decay by cosine to 0.00003. Weight decay 0.01. BF16 autocast, FP32 parameters and loss. Two disposable capacity updates, then reset seeds. No compiler, custom kernels or activation recomputation. Skip a setting rather than silently shrink an infeasible batch.
- Log every optimizer update. Every 4,000 predicted frames, checkpoint and score 16 fixed windows per run on train and validation. Track **H=1 reset**, **H=4 mean** and **fourth lead alone**. No future observations in feedback. Average windows within each run, then runs equally.
- Full reset scores on training and validation and full four-step validation at 40k, 100k and 200k predicted frames. Report 200k separately from selection by minimum full reset validation MSE (earlier on ties). Report fluctuation correlation and retained RMS alongside MSE. The batch comparison reuses the control's measured scores, not interpolated values.
- Private immutable output prefixes: `e1/scan-01/context-{4,8,16,32}/` and `e1/scan-01/batch-{8,16,32}/`. Up to four temporary single-H100 workers in Paris, reusing verified read-only staging across the two rounds. Release workers after verifying their assigned results.

## Execution plan

Start the longest contexts first, only after the current three fits are verified. No more than four GPUs. One job at a time per GPU: context 32 alone, context 16 then batch 32, context 8 then batch 16, context 4 then batch 8. Reinitialize from scratch for each setting. A worker does not wait for other workers before release. At €2.8923 per GPU-hour including disk and IPv4, the four lease limits of 16, 12, 8 and 7 hours give a combined scan ceiling of €124.37 before tax and persistent storage.

[Training revision](https://github.com/spolu/tokamak/commit/ed215e6b7fca2080994fb9d1dc8091d50dba3910) · [Schedule](../../e1/forecast/scan.py) · [Window construction](../../e1/forecast/panels.py) · [Pairing tests](../../e1/tests/test_scan.py) · [Plot code](scan_loss.py)
