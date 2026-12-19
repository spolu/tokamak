# E1 · How much can one, two or three observations predict?

[![All seven histories by examples, training time and input-frame uses](context-curves.png)](context-curves.png)

[Full-size curves](context-curves.png) · [365 score records](context-curves.csv) · [Plot code](context_curves.py)

**Context 2 approached context 8 at 40% of the training time.** On full validation at 200k examples, reset MSE was 0.015852 vs 0.015823, and fourth-step MSE was 0.063741 vs 0.062779. Their H100 training times were 34.92 and 87.20 minutes. One seed per setting. The plot uses the saved score records, not a reconstruction from model weights. Context 32 stops at the last measured point; 100k is the last full evaluation for all seven.

**Question.** Does one contemporary snapshot of all nine fields suffice for the next-frame task? Does a second snapshot improve prediction of fluctuations or their evolution through four free steps? This extends the [context scan](scans.md), not the stopped 32-frame or batch-32 fits.

## Why this test

The 4-frame model reached 100k examples in 26.15 training GPU-minutes versus 132.53 for 32 frames. At the same example count, reset validation MSE was 0.020136 vs 0.019912. More optimizer updates per minute can explain a short-context advantage at fixed time without implying that removing history improves accuracy at fixed data.

A one-frame input contains signed momentum and electrostatic potential as well as density and second moments. It can already encode motion. Two frames also expose the recent time difference. A gain from 1 to 2 followed by little gain from longer histories would be consistent with a useful short-time tendency. It would not by itself identify a closure or the physical memory time. Similar one-step MSE could also hide fluctuation damping: check binormal correlation, predicted-to-true RMS and +8 µs loss.

## Frozen extension · 19 December 2026

- Two fresh H=1 fits, not continuations. Context 1 sees only the frame at t. Context 2 sees t−2 µs and t. Neither sees padding, extra observations or future information. Four-step evaluation drops the oldest frame and appends the prediction at each step. For context 1, the second prediction is already conditioned entirely on a generated dynamic state.
- Same 32-frame eligibility, ordered training draws, seed 17, batch 4, train32 transforms and static conditioning as the context scan. No change in support to favor shorter histories. Reset train/validation: 26,102 / 12,144 origins. Four-step validation: 12,096 origins.
- Same six-block Axial-T, no change to parameter shapes. For one temporal token attention has only one possible key, so its softmax is exactly one. The value and output projections remain; temporal query and key projections no longer select between frames. This is a real change in effective capacity even though the parameter count stays fixed.
- 200,000 targets each, 50,000 updates. AdamW with weight decay 0.01; 1,000 updates of linear warmup to 0.0003, cosine to 0.00003. BF16 autocast, FP32 weights and loss, no recomputation. Two disposable capacity updates, then reset seeds.
- Score H=1 reset, four-step mean and fourth step alone on matched fixed train and validation histories every 4k examples. Full evaluations at 40k, 100k and 200k. Select by full reset validation MSE, ties to earlier checkpoints. Report the 200k point independently. Compare by measured training GPU-minutes, examples and input-frame uses. The 32-frame run stopped early and has no 200k point.
- Two dedicated Paris H100 PCIe workers at most, 2.5 hours each, €14.47 combined maximum before tax excluding storage, charged against the same €500 budget. Private objects: `e1/short-01/context-1/` and `e1/short-01/context-2/`. Verify off-instance before deleting each worker and all temporary resources.

## First six fixed-window checks · before adding context 3

Two frames lowered reset validation loss versus one at each checkpoint. The fourth forecast was less consistent. Values below are relative error reductions from adding the second observation: positive favors two frames. Fixed validation uses 16 windows per run on 16 runs; it is not full validation.

| Examples | Reset +2 | Four-step mean | +8 alone |
|---:|---:|---:|---:|
| 4k | 2.64% | 7.79% | 8.94% |
| 8k | 7.58% | 1.69% | −0.38% |
| 12k | 15.22% | 5.06% | −1.88% |
| 16k | 16.38% | 2.88% | −5.20% |
| 20k | 19.09% | −0.77% | −16.77% |
| 24k | 22.52% | 9.20% | −0.70% |

At 24k, **two frames nearly matched four at reset**. Checkpoint readback verified all six 6,000-update models with matching sampler states and learning rates. The three-frame fit was requested after these early observations; it is not part of this table.

| Context | Reset +2 | Four-step mean | +8 alone | Training GPU-min |
|---:|---:|---:|---:|---:|
| 1 | 0.049549 | 0.081421 | 0.106641 | 4.34 |
| 2 | 0.038393 | 0.073929 | 0.107393 | 4.18 |
| 4 | 0.038351 | 0.073168 | 0.105246 | 6.27 |
| 8 | 0.039629 | 0.075055 | 0.107189 | 10.45 |
| 16 | 0.039265 | 0.072902 | 0.103314 | 17.40 |
| 32 | 0.039483 | 0.073243 | 0.103480 | 31.80 |

On the separate four-step windows, two frames reduced first-lead error versus one on all 16 runs at 12k, 16k, 20k and 24k. Electron M1 accounted for 92.9%, 90.4%, 81.0% and 72.4% of that reduction, respectively (channel MSE difference divided by the sum of all nine differences). The advantage weakened with lead time. A recent difference could help track fast changes but could also propagate prediction errors. These early results do not identify a physical memory time.

## Third observation · added 19 December at 08:12 CET

A third fresh fit sees the frames at t−4 µs, t−2 µs and t. It uses exactly the same ordered targets, 32-frame eligibility, static inputs, batch 4, seed, training budget and evaluations as the first two. No changes to the earlier fits. One additional single H100 PCIe in Paris, 2.5-hour cap (€7.24 before tax and storage) under the same budget. Private prefix: `e1/short-01/context-3/`.

Three observations allow two successive differences. They also keep one measured frame in the input when predicting +6 µs; context 2 already depends entirely on generated dynamic fields by then. At +8 µs neither has an observed dynamic frame left. Compare each lead on the same four-step windows; compare reset separately on its own support. A difference in rollout quality alone does not distinguish added historical information from the longer retention of the observed state.

### Examples versus input frames

Every 200k context fit makes 50,000 updates on batches of four. **200,000 next-frame targets** are sampled with replacement from the same 26,102 eligible training origins, not from 200,000 distinct times. Each history reads its own suffix. Processing fewer historical frames per example is not training on fewer labels.

| History | 1 | 2 | 3 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| Input-frame uses at 200k examples | 200k | 400k | 600k | 800k | 1.6M | 3.2M |

### How many distinct frames did the models actually use?

Replaying the seed-17 [sampler](../../e1/forecast/panels.py) on run and frame indices reproduced the saved sampler states at 12k, 20k, 24k, 40k, 100k and 200k examples for histories 4, 8 and 16. The 200k draws covered **26,081 of 26,102 distinct targets**, in identical order. The 21 unsampled targets were eligible; draws are not an epoch-wise shuffle.

| At 200k examples | Context 4 | Context 8 |
|---|---:|---:|
| Optimizer updates | 50,000 | 50,000 |
| Distinct targets | 26,081 | 26,081 |
| Distinct input frames | 26,198 | 26,326 |
| Input-frame uses | 800,000 | 1,600,000 |
| H100 training minutes | 52.30 | 87.20 |
| Full reset MSE | 0.015903 | 0.015823 |
| Full fourth-step MSE | 0.064284 | 0.062779 |

Count each (run, frame) once for distinct coverage. For an origin at t, mark t+1 as the target and t−L+1 through t as inputs for a history of length L. Longer histories overlap heavily: context 8 processed twice as many input-frame uses, but read only 128 more distinct frames. Neither measure is a count of statistically independent observations.

[Schedule](../../e1/forecast/scan.py) · [Temporal attention](../../e1/forecast/model.py) · [Matched-origin and feedback tests](../../e1/tests/test_scan.py)
