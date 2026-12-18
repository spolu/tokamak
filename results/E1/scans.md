# E1 · H=1 context and batch scans

**Frozen 18 December 2026.** Optimize only next-frame standardized MSE. Also evaluate four free predictions without gradients. Use the same Axial-T, train32 transforms, 32 training runs, 16 validation runs, AdamW, seed 17 and unmasked native fields as the [200k H=1 control](h1-200k.md). Test cases remain sealed.

## Context · batch 4

| Real frames | History span | Updates | Eligible train +2 µs | Eligible valid +2 µs | Eligible valid four-step |
|---:|---:|---:|---:|---:|---:|
| 4 | 6 µs | 50,000 | 26,102 | 12,144 | 12,096 |
| 8 | 14 µs | 50,000 | 26,102 | 12,144 | 12,096 |
| 16 | 30 µs | 50,000 | 26,102 | 12,144 | 12,096 |
| 32 | 62 µs | 50,000 | 26,102 | 12,144 | 12,096 |

Restrict every model to origins with 32 consecutive inputs and the requisite targets. Supply **only the latest requested suffix** of the past. This keeps targets, revision transitions and available transients identical across the four fits without padding. Extend the temporal rotary positions; keep all learned parameter shapes fixed. Fit the eight-frame reference again on this restricted support. A larger context costs more per target, so compare against predicted frames and measured training time separately.

## Batch · context 8

| Physical batch | Updates | Warmup updates | Training frames |
|---:|---:|---:|---:|
| 4 | 50,000 | 1,000 | 200,000 |
| 8 | 25,000 | 500 | 200,000 |
| 16 | 12,500 | 250 | 200,000 |
| 32 | 6,250 | 125 | 200,000 |

Use the original eight-frame support: 26,870 training and 12,528 validation origins at +2 µs, 12,480 validation origins at four steps. Reuse the verified [direct H=1 control](h1-200k.md) for batch 4. For larger batches, concatenate consecutive groups of four draws from that same sampler **before** the forward pass. No gradient accumulation. All settings see the same ordered training examples. The number of optimizer updates varies. The two scans use different eligible origins: compare settings within a scan, not across the two tables.

## Shared measurements

- Sample a uniform run, then a uniform eligible origin, with replacement. Train for 200,000 targets. Warm up linearly over 4,000 targets to 0.0003; decay by cosine to 0.00003. Weight decay 0.01. BF16 autocast, FP32 parameters and loss. Two disposable capacity updates, then reset seeds. No compiler, custom kernels or activation recomputation. Skip a setting rather than silently shrink an infeasible batch.
- Log every optimizer update. Every 4,000 predicted frames, checkpoint and score 16 fixed windows per run on train and validation. Track **H=1 reset**, **H=4 mean** and **fourth lead alone**. No future observations in feedback. Average windows within each run, then runs equally.
- Full reset scores on training and validation and full four-step validation at 40k, 100k and 200k predicted frames. Report 200k separately from selection by minimum full reset validation MSE (earlier on ties). Report fluctuation correlation and retained RMS alongside MSE. The batch comparison reuses the control's measured scores, not interpolated values.
- Private immutable output prefixes: `e1/scan-01/context-{4,8,16,32}/` and `e1/scan-01/batch-{8,16,32}/`. Up to four temporary single-H100 workers in Paris, reusing verified read-only staging across the two rounds. Release workers after verifying their assigned results.

## Execution plan

Start the longest contexts first, only after the current three fits are verified. No more than four GPUs. One job at a time per GPU: context 32 alone, context 16 then batch 32, context 8 then batch 16, context 4 then batch 8. Reinitialize from scratch for each setting. A worker does not wait for other workers before release. At €2.8923 per GPU-hour including disk and IPv4, the four lease limits of 16, 12, 8 and 7 hours give a combined scan ceiling of €124.37 before tax and persistent storage.

[Training revision](https://github.com/spolu/tokamak/commit/ed215e6b7fca2080994fb9d1dc8091d50dba3910) · [Schedule](../../e1/forecast/scan.py) · [Window construction](../../e1/forecast/panels.py) · [Pairing tests](../../e1/tests/test_scan.py) · [Plot code](scan_loss.py)
