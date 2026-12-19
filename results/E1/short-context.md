# E1 · How much can one or two observations predict?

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

[Schedule](../../e1/forecast/scan.py) · [Temporal attention](../../e1/forecast/model.py) · [Matched-origin and feedback tests](../../e1/tests/test_scan.py)
