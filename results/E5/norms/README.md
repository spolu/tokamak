# E5 · Does the training norm change the simulator?

**[Closed 25 December 2026 · Scale with relative L2](decision.md).** Use fit C’s per-field objective for new training. Keep standardized MSE for evaluation and checkpoint selection, and the MSE-trained XXL as the cold transport benchmark. Revisit the loss only if scale-up falls short.

Only relative L2 passed the warm physics screen. It also predicted weak inward transport in six cold runs. No model passed the whole-grid limits over an entire cold trajectory. These are single-seed validation results, not sealed tests.

| XXL 1.6M | +8 µs MSE ↓ | Warm stable | Warm power | Cold ≥ half flux | Cold inward |
|---|---:|---:|---:|---:|---:|
| MSE control | 0.014851 | 0/16 | 21/21 | **16/16** | **0/16** |
| A · RMSE | 0.011409 | 0/16 | 20/21 | 7/16 | 9/16 |
| B · MAE | **0.010904** | 5/16 | 21/21 | 1/16 | 1/16 |
| C · Relative L2 | 0.011088 | **16/16** | 21/21 | 9/16 | 6/16 |

Relative L2 and RMSE differ by 0.062% on reset, yet pass 16 and zero warm stability checks respectively. MAE has the lowest four-step and +8 µs errors and the lowest warm radial flux error (10.80%). From frame zero its median final separatrix flux is only 1.50% of Gkeyll’s. The cold columns compare signed turbulent particle flux at the separatrix over the final 100 frames.

[Terminal physics](physics/README.md) · [Per-case flux](physics/flux.png) · [Forecast scores](pairs.md) · [Equal-age traces and gradient weighting](diagnosis/README.md)

## Closeout

All three fits completed 400,000 updates. In each, the actual terminal checkpoint also minimized full reset validation MSE. All 96 new trajectories completed without numerical stops. Verified the three publication ledgers: 2,901 private objects, 163,127,313,196 bytes, including 120 recovery checkpoints. No new evaluation leases or intermediate physics grid.

Estimated worker and watchdog leases: **€321.70** before tax and persistent storage, including both rejected preflights. RMSE €104.18, MAE €104.30, relative L2 €104.00, earlier attempts €9.23 combined. Total uses unrounded amounts. The three-node campaign took 16 h 39 min including cleanup. Each fit stayed within 24 h, including both attempts for RMSE. Independent checks confirmed all five worker/watchdog pairs, dedicated disks, temporary IPs and groups absent and watchdog access revoked by 09:10:37 CET.

The [weighted quadratic follow-up](weighted/README.md) stopped by request before its first production checkpoint. No model score. Its €2.93 brings the total to **€324.63** before tax and storage. All resources retired.

## Experiment design and interim results

**24 December 2026 · Matched XXL 1.6M loss ablation.** Three independent scratch fits. Reuse the [XXL 1.6M MSE control](../physics/README.md) and its [checkpoint physics](../grid/README.md); never retrain it or substitute the separate 1M run. No physical penalty, shape labels, clipping, synthetic noise, extra channels or multistep training.

**Revised deployment · 24 December.** Run each fit on its own two-H100 SXM node. Start available pairs in parallel and sequence the rest in A/B/C order. Keep the validation schedule and terminal physics. Drop the intermediate autonomous checkpoint grid. The [first eight-GPU preflight](preflight.md) passed parity and restart checks but rejected the live-grid schedule before any production update.

**At 1.4M targets, all three alternatives beat the 1.6M MSE endpoint** on reset, four-step mean and +8 µs validation MSE. The three reset scores differ by only 0.36%. RMSE led on both rollout metrics, reversing MAE’s lead at 1.2M. At +8 µs RMSE reduced error by 20.66% versus the MSE endpoint and won all 16 cases.

**All three · full validation at 1M targets.** Every alternative beat the MSE control on all three metrics in all 16 cases. C led on reset, A and B were within 0.01% on the four-step mean, and B led at +8 µs. The large gains at this checkpoint partly reflect a regression in the control.

**All three · full validation at 800k targets.** Reset MSE is nearly identical across A/B/C: **20.27–20.45% below the MSE control**. A has the lowest mean +8 µs error (−22.59% vs control), but B beats A in 11/16 cases. A’s large advantage on one case reverses their ranking by the mean.

**All three · full validation at 600k targets.** MAE and relative L2 reduced +8 µs MSE by **43.45% and 43.65%** versus the matched MSE fit. Both improved all three scores in all 16 validation simulations. They differ by less than 1% on each score. RMSE training improved +8 µs MSE by 36.08%.

## Training curves

[Why do A, B and C look so similar?](similarity.md) Through 640k targets their median spread was 2.2% on validation reset but 13.3% at +8 µs. Their largest gradient spikes occur on different updates.

![Training and validation MSE with full validation checkpoints](training.png)

Every line above uses the same standardized MSE. Each point samples 16 origins per simulation on the training (220 runs) or validation (16 runs) panel. The first point is at 40k targets. Diamonds show full validation only. The figures stop at the most advanced new checkpoint; the CSVs include the complete archived control.

[Raw optimizer losses](objectives.png) use different units and separate axes. Light traces average 500 updates (2,000 targets); dark traces average the last 5,000 updates. Replot both figures with `python -m results.E5.norms.training`.

[Training MSE](training.csv) · [Validation MSE](forecasts.csv) · [Optimizer block means](objectives.csv) · [Plot code](training.py)

## Matched change vs MSE training

[Matched scores and admission checks](pairs.md) · [Plot code](curves.py)

![Validation MSE change at matched target counts. Negative values favor the alternative training objective.](forecasts.png)

## What changes

Let `y` be a single standardized target field for one example, `e` its prediction error, and `N = 13,824` the spatial cell count. Compute one scalar per example and field, then average the 4 × 9 scalars equally. All loss reductions use FP32. Relative L2 divides by the spatial **target norm**, never by a local density or by the change since the preceding frame.

| Fit | Per-field scalar | GPUs |
|---|---|---|
| Existing control · MSE | `mean(e²)` | Prior 4 × 1 |
| A · RMSE | `sqrt(mean(e²) + 1e−12)` | 0–1 |
| B · MAE | `mean(abs(e))` | 0–1 |
| C · Relative L2 | `‖e‖₂ / (‖y‖₂ + 1e−6)` | 0–1 |

A reduces the influence of high-error fields without replacing spatial squared error with absolute error. B reduces sensitivity to isolated large residuals, including real bursts. C increases the weight of small-norm standardized targets. Monitor all three for numerical failure and loss of turbulence. Raw training objectives have different units and are **not** a common score.

## What stays fixed

Use the [E5 data and schedule](../PLAN.md): FAFT zero-shift XXL (95,958,088 parameters), train220, the same training-only transforms, validation16, four slots, one target, real frame zero and null prehistory, BF16 autocast, FP32 parameters, AdamW, seed 17. Each fit draws 1,600,000 ordered targets in 400,000 global updates of four examples. Two ranks process two examples each. The MSE control used four ranks of one, so reduction order can differ. Verify identical initialization and draws. Warm up for 8,000 updates to 0.0003; decay to 0.00003. No accumulation or recomputation.

**Different training losses, one common validation metric.** The [evaluator](../../../e1/forecast/e5_run.py#L100-L141) computes standardized squared error for every model, with the same train220 scales, validation origins, cells, fields and run weights. Compare like-for-like: `100 × (candidate MSE / control MSE − 1)` at the same target count, horizon and scoring scope. A negative change is an improvement. Never compare the optimizer logs across norms.

Keep the original **MSE** monitors and scoring support regardless of the optimizer loss. Checkpoint every 10,000 updates (40,000 targets), full validation every 50,000 updates (200,000 targets). Select by full reset MSE, report actual terminal state separately. The same three-score early stop applies. Use no test data and never feed the physics scores into updates or selection.

## Terminal physics only

Use the [standard E5 replay](../../../e1/freerun/e5_replay.py) once per fit on all 16 validation cases. Run the actual terminal checkpoint, not a reset-selected replacement, in FP32 with TF32 disabled. Warm: four observations then 100 predictions. Cold: one initial frame, three null slots, uninterrupted prediction to archive end. Compare the matched final 100 frames. Retain all intermediate recovery checkpoints, but launch no separate evaluation worker. Compare the five original metrics at the endpoints:

1. Cold radial turbulent particle flux error (lower is better).
2. Warm radial turbulent particle flux error (lower is better).
3. Cold cases reaching at least half the archived outward separatrix flux, out of 16.
4. Warm fluctuation-power tests within tolerance, out of 21.
5. Warm whole-grid physical passes, out of 16.

Also report the continuous warm correction MSE alongside those five metrics. Apply the same train220 calibration to all four fits and keep the train32 correction units. Require all 34 interior radial cells per profile and all 16 cases for a median. Preserve missing support, sign reversals and numerical stops. Half-flux recovery is not a physical pass. At the endpoints, compare shaping responses as well as absolute profiles.

[Training objectives and pair layout](../../../e1/xxl_norms.py) · [Tests](../../../e1/tests/test_xxl_norms.py). Private logical roots `e5/norms-02/{a2,b,c}/`; `e5/norms-01/` and `e5/norms-02/a/` contain retired preflights only. Require data, full-batch parity, checkpoint restore, throughput and budget checks for each fit. At most 24 hours per fit and 72 hours total including cleanup. No automatic extensions or repeated fits.
