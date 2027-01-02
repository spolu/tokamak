# E5 · e5-ensemble · M222 physics evaluation

2 January 2027 · evaluation only. No training, additional seeds, weight tuning, forecast correction or sealed-test access. The three trajectory averages use existing replays. The six other ensembles require new predictions.

**Question.** Does averaging reduce the occurrence of nonphysical moments without suppressing fluctuations, transport or response to heating? The nonmonotone coverage of the realizability sweep motivates this comparison. It cannot isolate floating-point sensitivity or estimate seed variance.

## Fixed design

Use the terminal 400,000-update M222 checkpoints for [A, D, F and I](../m222/README.md). A: standardized MSE. D: MSE plus unit-weight realizability. F: relative L2. I: MSE plus signed conductive ion heat. Identical 2×2×2 patch codec, C4 B8, train220 scales, seed 17 initialization and ordered training examples. Different losses; A and D used four ranks, F and I two.

| Members | Parameter mean | Shared-history mean | Independent trajectory statistics |
|---|---|---|---|
| A + D | `weights-AD` | `stepwise-AD` | `trajectory-AD` |
| F + D | `weights-FD` | `stepwise-FD` | `trajectory-FD` |
| A + F + I + D | `weights-AFID` | `stepwise-AFID` | `trajectory-AFID` |

Every member has weight 1/N. No selection by validation performance.

1. **Weights.** Average corresponding trained FP32 parameter tensors before inference. Require identical nonparameter buffers. No optimizer state, permutation alignment or adaptation. One model call per step.
2. **Stepwise.** Give every member the same four-frame history and static inputs. Average the nine standardized output fields in FP32, then feed only that mean back. N calls per step. No averaging of temperatures, densities after diagnostics, or fluxes at this stage.
3. **Trajectory.** Each member evolves on its own predictions. For each run, window and radius, compute signed physical statistics independently, then average the statistics **before** calculating absolute errors. Require all members at that radius. A missing value stays missing. No new single field trajectory exists; do not assign a forecast MSE, grid, stability or power gate to this estimator. Report all-member checks separately.

## Evaluation and evidence

Verify the four checkpoint digests, identities, validation markers, training transforms, calibration and source streams. Use only the 16 matched E0 validation simulations. For the six autonomous methods run each simulation once from G₀ with three standardized null history slots, and once from four observations preceding the last 100 frames. FP32, TF32 off, no resets, clamps or masks. This gives 192 trajectories and at most 85,440 predicted frames. Preserve numerical stops and distinguish them from unsupported physical measurements. Separately reproduce the original BF16 validation protocol: reset (+2 µs) on 12,144 origins and leads 1–4 (through +8 µs) on 12,096 origins. Equal weight per simulation.

Keep the original warm gate: beat persistence at reset, 16/16 stable, 21/21 fluctuation-power tests. Report cold and warm grid validity, profile coverage, signed separatrix transport, the 1 minus 0.1 MW separatrix ion-temperature response at 800–998 µs, and six final-window site errors. Use the [same definitions](../m222/site-errors.md) and 16 Gkeyll reference runs for denominators. Show available and matched support separately, recomputing each pair's intersection. Common-age diagnostics do not replace the final windows.

One 8×H100 worker, one independent stop guardian, two validation simulations per GPU. Require a reproducible finite probe, measured time budget, full object readback and verified retirement. Store checkpoints, individual trajectories and evidence privately. Publish only aggregate results. These are nine estimators from four related fits, not nine independent replications.

Gkeyll TCV Miller scan, Hoffmann et al. [Dataset](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff).
