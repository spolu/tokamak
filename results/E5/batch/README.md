# E5 · XL batch size at fixed optimizer updates

**Closed 26 December 2026. B8 gives better short forecasts, not a more reliable simulator.** After 400,000 AdamW updates, B8 beat B4 on all three forecast metrics in **all 16** validation simulations. It saw twice as many examples and used 48% more optimizer time. At equal exposure the comparison reversed. Neither model qualified for autonomous simulation.

[Physics report](physics/README.md) · [Flux by simulation](physics/flux.png) · [Forecast curves](progress.png) · [All scores](progress.csv) · [Paired comparisons](matched.csv) · [Interim observations](interim.md)

## Two ways to compare the same runs

| Full validation | B4 · 1.6M targets | B8 · 3.2M targets | B8 change |
|---|---:|---:|---:|
| Reset MSE · +2 µs | 0.002970 | **0.002609** | −12.15% |
| Four-step mean MSE | 0.008413 | **0.006977** | −17.07% |
| Fourth lead MSE · +8 µs | 0.016090 | **0.013114** | −18.49% |
| Full training reset MSE | 0.002746 | 0.002339 | −14.82% |
| Validation / training reset | 1.081× | 1.115× | |
| Optimizer minutes · four H100s each | 294.37 | 435.82 | +48.05% |

**Equal updates.** B8 had lower mean validation MSE on each of the three metrics at all eight shared full evaluations. At the endpoint all nine field averages improved on every metric. Electron M1 accounted for 82.4% of the net reset gain and 81.3% at +8 µs. Both models minimized full reset MSE at their actual terminal checkpoints. Neither stopped early.

**Equal examples.** After 1.6M targets, B4 had taken 400k steps and finished its cosine decay. B8 had taken 200k steps and used 217.84 optimizer minutes. Its reset, four-step and +8 µs errors were **18.39%, 30.43% and 32.09% higher** than B4’s, losing every comparison in every simulation. B4 won reset in all 16 cases at every shared exposure (400k, 800k, 1.2M and 1.6M). B8 needed a longer run: 2.8M was its first full evaluation beating terminal B4 on all three means.

**Similar optimizer time.** Near 109 minutes B8 led on all three measures. Near 219 minutes it trailed by 5.8% on reset and led by 4.5% at +8 µs, with only 8/16 wins at that lead. At 257 minutes B4 already beat B8’s 272-minute scores on all three metrics in every case. The [interim results](interim.md) give the exact comparisons. We did not match wall time by design or interpolate between checkpoints.

[![Matched updates and exposure](progress.png)](progress.png)

Lines show 16 fixed windows per simulation. Circles show full validation: 12,144 reset and 12,096 four-step origins. All 16 simulations count equally. Full training reset uses 173,963 origins and is measured only at termination.

## What changes in free runs?

| Terminal check | B4 | B8 |
|---|---:|---:|
| Warm stable runs | **7/16** | 0/16 |
| Warm power | 21/21 | 21/21 |
| Warm radial particle-flux error | 14.6% | **11.3–12.8% bounds** |
| Warm whole-state correction MSE | **2.71 × 10⁻⁷** | 4.62 × 10⁻⁷ |
| Cold final ≥ half Gkeyll flux | **9/16** | 8/16 |
| Cold final inward flux | 7/16 | 8/16 |
| Cold final median absolute separatrix flux error¹ | **3.01** | 8.09 |
| Whole cold trajectory grid passes | 0/16 | 0/16 |

¹ In 10²⁰ m⁻² s⁻¹. B8 improved warm particle transport but failed both electron temperature limits in every warm simulation. Starting from frame zero, B4 had smaller final separatrix flux errors in 14/16 cases. The original [MSE-trained XL 1.6M](../endpoints/README.md) sustained at least half the archived flux in 15/16 cases without a reversal. Prefer B8 here for short-forecast accuracy and B4 for sample efficiency, not either as a cold-start solver replacement. See [physics](physics/README.md) for missing support, shaping and the ion-temperature hole.

## What was held fixed?

| FAFT zero-shift XL | B4 | B8 |
|---|---:|---:|
| Physical targets per update | 4 | 8 |
| H100 SXMs / targets per rank | 4 / 1 | 4 / 2 |
| Total targets | 1,600,000 | 3,200,000 |
| Nominal passes | 8.85 | 17.70 |
| AdamW updates / warmup | 400k / 8k | 400k / 8k |
| Peak LR | 0.00030000 | 0.00042426 |
| Final LR | 0.00003000 | 0.00004243 |
| Distinct targets observed | 180,737 | 180,783 |
| Draws of frames 1 / 2 / 3 | 2,013 / 2,000 / 1,995 | 4,058 / 3,961 / 3,983 |

## Controls

Use six blocks, width 544, 28,049,704 parameters, four input frames, one-step prediction, seed 17 and the original [train220 normalization and startup policy](../PLAN.md). Train from scratch on the same nine standardized fields. Use [objective C](../norms/README.md) for both: for every example and field, divide the spatial L2 norm of the error by the target L2 norm plus 10⁻⁶, then average the ratios equally in FP32. Both fits use BF16 autocast, FP32 parameters and AdamW with weight decay 0.01. No extra physics supervision, clipping, masking or gradient accumulation.

Draw one common ordered sequence. Each B8 update combines two consecutive B4 draws into one physical batch before splitting it across four ranks. Each rank computes its local mean; DDP averages gradients once. Check every recovery interval against a serial replay. Scale the entire B8 LR curve by √2, with no change to the optimizer moments or scheduler clock. The resulting comparison changes exposure, LR and batch together. It cannot identify a batch-only effect.

All comparisons use one seed and the same validation panel. No sealed tests, no intermediate physics sweep. We scored the actual terminal checkpoints, never a substitute chosen for better rollouts.

## Execution and verification

One eight-H100 SXM node hosted independent four-GPU groups (one or two examples per GPU). Both verified all 440,000,094,157 input bytes on the shared train220 + validation16 path, matched the initial XL weights and sampler streams, passed FP32/BF16 parity and reproduced a saved next update exactly. Both started fresh after the probe. The slower group determined lease time; four GPUs sat idle once B4 finished.

**First attempt.** At B8’s first checkpoint the production draw check incorrectly expected four examples; its probe had used eight. Both groups stopped. We verified all 64 stored objects, including one B4 checkpoint and both disposable probe payloads. B4 logged 14k steps and B8 10k. No score or state from this attempt enters the comparison.

**Fresh retry.** The [corrected runner](https://github.com/spolu/tokamak/commit/fee5d7c32bb8126bd2fb9179df7d5bc5543cac00) requires explicit physical batch size at every fingerprint check. Both first production checkpoints passed full independent readback, including the sampler, scheduler and 191 optimizer clocks each. All 24,000 previously logged updates reproduced exactly. The new fits ran from 25 December 16:10 CET; B4 finished at 21:52 and B8 at 00:15 the next day.

We verified 1,926 objects (41,930,585,462 bytes), 80 production checkpoint links, 1,600 log fragments, 16 full validation scores, both training scans and all 32 warm prediction files. Both terminal summaries reproduced. Private logical roots: `e5/xl-batch-01/` (failed), `e5/xl-batch-02/` (complete). No preflight payloads were discarded. All dedicated instances, volumes, temporary addresses, security groups and watchdog credentials were independently verified absent. Final retirement: 26 December 00:17:52 CET.

Estimated leases **€226.10** (€11.59 first attempt, €214.51 retry), excluding persistent storage and tax. This includes €223.59 in GPU-node compute, not just active optimizer time. These are estimates, not an invoice.

[Configuration](../../../e1/xl_batch.py) · [Tests](../../../e1/tests/test_xl_batch.py) · [Sampler](../../../e1/forecast/startup.py) · [Runner](../../../e1/forecast/e5_run.py)

## Reproduction

[Forecast reducer](compare.py) · [Terminal reducer](endpoint.py) · [Pairing tests](../../../e1/tests/test_xl_batch_compare.py)

From `e1/`, use the locked environment with `PYTHONPATH=..` and Matplotlib 3.11.2. The private evidence directory contains both run folders and the shared panel. The ledger, released validation receipts and warm predictions must match that publication. Use a fresh destination. Once public tables exist, omit `--source` to redraw the figures from those tables alone.

```sh
python -m results.E5.batch.compare --source "$EVIDENCE" --dest "$OUT"
python -m results.E5.batch.endpoint --source "$EVIDENCE" "$FIELDS" "$RECEIPTS" "$LEDGER" --dest "$OUT/physics"
```

In `matched.csv`, `change` is B8/B4 − 1 using the two equal-run means. Wins count simulations in which B8 has strictly lower error. The `updates` comparison pairs equal steps. The `targets` comparison pairs each B8 measurement with B4 at twice as many updates, using the same ordered training prefix. Never pair a fixed-window monitor with a full score.
