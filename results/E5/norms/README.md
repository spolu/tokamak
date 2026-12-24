# E5 · Does the training norm change the simulator?

**24 December 2026 · Matched XXL 1.6M loss ablation.** Three independent scratch fits. Reuse the [XXL 1.6M MSE control](../physics/README.md) and its [checkpoint physics](../grid/README.md); never retrain it or substitute the separate 1M run. No physical penalty, shape labels, clipping, synthetic noise, extra channels or multistep training.

**Status: preflight only. No production updates or validation forecasts.** All three training pairs passed parity and exact restart checks. Two dedicated evaluators alone could not cover the planned grid within the lease. [Measured rates and scheduling estimates](preflight.md).

## What changes

Let `y` be a single standardized target field for one example, `e` its prediction error, and `N = 13,824` the spatial cell count. Compute one scalar per example and field, then average the 4 × 9 scalars equally. All loss reductions use FP32. Relative L2 divides by the spatial **target norm**, never by a local density or by the change since the preceding frame.

| Fit | Per-field scalar | GPUs |
|---|---|---|
| Existing control · MSE | `mean(e²)` | Prior 4 × 1 |
| A · RMSE | `sqrt(mean(e²) + 1e−12)` | 0–1 |
| B · MAE | `mean(abs(e))` | 2–3 |
| C · Relative L2 | `‖e‖₂ / (‖y‖₂ + 1e−6)` | 4–5 |

A reduces the influence of high-error fields without replacing spatial squared error with absolute error. B reduces sensitivity to isolated large residuals, including real bursts. C increases the weight of small-norm standardized targets. Monitor all three for numerical failure and loss of turbulence. Raw training objectives have different units and are **not** a common score.

## What stays fixed

Use the [E5 data and schedule](../PLAN.md): FAFT zero-shift XXL (95,958,088 parameters), train220, the same training-only transforms, validation16, four slots, one target, real frame zero and null prehistory, BF16 autocast, FP32 parameters, AdamW, seed 17. Each fit draws 1,600,000 ordered targets in 400,000 global updates of four examples. Two ranks process two examples each. The MSE control used four ranks of one, so reduction order can differ. Verify identical initialization and draws. Warm up for 8,000 updates to 0.0003; decay to 0.00003. No accumulation or recomputation.

Keep the original **MSE** monitors and scoring support regardless of the optimizer loss. Checkpoint every 10,000 updates (40,000 targets), full validation every 50,000 updates (200,000 targets). Select by full reset MSE, report actual terminal state separately. The same three-score early stop applies. Use no test data and never feed the physics scores into updates or selection.

## Live checkpoint evaluation

GPUs 6–7 share the checkpoint queue, one whole panel per task. At full budget that is 40 checkpoints per fit, 120 panels total. Use the existing [grid diagnostics](../../../e1/grid_path.py) on all 16 cases at every checkpoint, FP32 with TF32 disabled. Warm: four observations then 100 predictions. Cold: one initial frame, three null slots, uninterrupted prediction to archive end. Compare the matched final 100 frames. The fit ranks run the standard E5 terminal physics once; the evaluators reuse those files for the terminal grid panel. Archive other checkpoints’ scored windows, clocks and failure records privately.

1. Cold radial turbulent particle flux error (lower is better).
2. Warm radial turbulent particle flux error (lower is better).
3. Cold cases reaching at least half the archived outward separatrix flux, out of 16.
4. Warm fluctuation-power tests within tolerance, out of 21.
5. Warm whole-grid physical passes, out of 16.

Also report the continuous warm correction MSE alongside those five metrics. Apply the same train220 calibration to all four fits and keep the train32 correction units. Require all 34 interior radial cells per profile and all 16 cases for a median. Preserve missing support, sign reversals and numerical stops. Half-flux recovery is not a physical pass. At the endpoints, compare shaping responses as well as absolute profiles.

[Training objectives and assignments](../../../e1/xxl_norms.py) · [Evaluation](../../../e1/norm_grid.py) · [Tests](../../../e1/tests/test_xxl_norms.py) · [Matched aggregate readout](curves.py). Private logical root `e5/norms-01/`. One guarded eight-H100 SXM node; no retry or extension. Require data, full-batch parity, checkpoint restore, throughput and budget checks before production. No second GPU node for evaluation.
