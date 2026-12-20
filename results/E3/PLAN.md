# E3 · Free Run

**Planned · no E3 results yet.** Can a model lose track of individual eddies but still sustain the right turbulence and signed transport?

[Protocol and scorecard](../../PROTOCOL.md#e3--free-run) · [E2 closeout](../E2/README.md) · [Frozen checkpoints](../E2/checkpoints.json) · [Gkeyll reference](../E0/validation.md)

## Task dependencies

**Start E3-1, E3-2 and E3-3 together.** E3-4 and E3-5 can overlap. E3-6 through E3-8 share the same predictions; none needs the others' results. E3-9 is the first decision that needs the entire panel.

Use the ID and slug together, e.g. `E3-6-horizon`. Dependencies below are direct prerequisites, not a serial queue. A and B are consecutive Gkeyll windows; C is the model prediction for B.

| ID | Slug | Depends on | Output |
|---|---|---|---|
| E3-1 | `inputs` | Frozen E2 manifest and E0 exports | Verify 14 checkpoints, 16 validation runs, transforms, clocks and common A/B windows. |
| E3-2 | `runner` | E2 model and input definitions | Test the causal replay runner, lead alignment, failure logging and output format on fixtures. |
| E3-3 | `rules` | E0 method and train32 data | Freeze diagnostic code, training-only scales, tolerances, failure rules and ranking weights before scoring C. |
| E3-4 | `baseline` | E3-1, E3-3 | Check A vs B against E0. Record Gkeyll decorrelation times, reference discrepancies and uncertainty flags per run. |
| E3-5 | `rollout` | E3-1, E3-2, E3-3 | Generate each 200 µs trajectory C once. Record invalid states, failure times and support. |
| E3-6 | `horizon` | E3-4, E3-5 | Score field error, fluctuation correlation, retained RMS and first 0.5 crossing by lead. |
| E3-7 | `turbulence` | E3-4, E3-5 | Compare profiles, gradients, fluctuation power, spectra, correlation scales, distributions, extremes and radial boundary errors. |
| E3-8 | `transport` | E3-4, E3-5 | Compare signed particle and conductive heat fluxes by species and radius. |
| E3-9 | `select` | E3-6, E3-7, E3-8 | Apply the frozen eligibility rules and rank by transport error. Advance zero, one or two finalists. |
| E3-10 | `data64` | Verified nested train64 exports from E0 | Check the 64-run panel and its training-only transforms. Independent of E3-1 through E3-9. |
| E3-11 | `fit64` | E3-9, E3-10 | Train each finalist with three independent seeds. Select checkpoints by full reset MSE. |
| E3-12 | `confirm` | E3-11 | Repeat reset and 200 µs scoring for each selected fit, reusing E3-4 and the frozen evaluation methods. |
| E3-13 | `stress` | E3-11 | Test each selected fit at 500 µs and 1 ms where supported. Report drift, balances and failures. |
| E3-14 | `close` | E3-12, E3-13, or E3-9 if none qualify | Report model and seed variation, physical variability, failures and the decision for E4. |

### Parallel execution

- **Preparation:** use the frozen E2 interfaces for E3-1 and E3-2. The diagnostic implementations for E3-6, E3-7 and E3-8 can be developed and tested in parallel under E3-3. Freeze them before opening model results. E3-4 can start without the runner.
- **Screening:** prioritize XL 1M and L 1M together. Batch E3-5 by checkpoint and validation run. All 224 trajectories can run independently; the 100 steps **within** a trajectory are sequential. Key each result by checkpoint, run and forecast origin so the three analyses use identical predictions. As each replay or failure record arrives, pair it with that run's baseline and start all three analyses. Do not rerun inference per metric. E3-9 requires an outcome for every pair, including failures.
- **Data:** E3-10 can overlap screening if the exports are available. It does not block the first comparison. Defer any costly expansion until selection unless separately approved.
- **Confirmation:** if no model qualifies, go directly to E3-14. Otherwise freeze the training budget and seed list before E3-11. Up to six fits can run independently. Start E3-12 and E3-13 together as each fit finishes; neither waits for the other seeds. Use separate initializations for the longer windows. Close only after accounting for every seed and any unsupported windows.

## Initial panel · E3-1 to E3-5

Start with **FAFT zero-shift XL 1M** (`faft-zero-xl-1m`) and **L 1M** (`faft-zero-l-1m`). These are the forecast reference and lower-cost comparison, not preselected physics finalists. Apply the same evaluation to every selected checkpoint before ranking.

| Frozen panel | Checkpoints | Comparison |
|---|---:|---|
| 200k, reference size | 6 | Axial-T M, Local-T, FNO-T, AFNO-T, shifted FAFT and FAFT zero-shift |
| 200k, other widths | 2 | Axial-T S and L; M already counted |
| 400k and 1M | 6 | FAFT zero-shift M, L and XL at each training budget |

Verify the checkpoint byte count, SHA-256, architecture, split and training transforms before replay. Do not resume training or select new weights based on rollout results. The 200k `faft` control uses the historical analytical shift. Axial-T XL has no final selection. The [four replay clips](../E2/eddies.md) are illustrations, not the E3 panel.

**Common support:** 16 validation runs, two held-out geometry groups, both triangularity signs and all four heating powers. Weight runs equally; show both groups separately. Keep the 16 test runs sealed. Use [E0's paired windows](../E0/train8-method.md#support-and-averaging) at native timestamps:

| Window | Source | Purpose |
|---|---|---|
| A | Gkeyll, 100 frames immediately before B | Earlier 200 µs from the same run |
| B | Gkeyll, final 100 frames | Common 200 µs target |
| C | Model, 100 predictions aligned to B | Free evolution, not repeated one-step forecasts |

Require 32 consecutive historical frames at the origin, expose only the last four of A. Predict all nine fields every 2 µs. Append predictions directly, retaining static geometry and prescribed controls. No resets, future diagnostics, clipping or masking. **+10 µs is the first forecast with no observed dynamic input.** This gives 224 free trajectories and 22,400 predicted frames for the full initial panel, not 22,400 independent samples.

## Predictability and physical fidelity · E3-6 to E3-8

**How long do the eddies match?** Keep E1's full reset score on its original 12,144 origins separate from the first lead of C. For each field, track standardized MSE, fluctuation correlation and retained RMS through the rollout. Remove each field's own binormal mean before comparing fluctuations. Report +2, 4, 8, 16, 32, 64 and 128 µs. Use all saved leads to find the first correlation below 0.5. Compare it with the corresponding Gkeyll fluctuation decorrelation time. Flag missing crossings and undefined correlations rather than replacing them with zero.

**What survives after decorrelation?** Apply the same [physical diagnostics](../E0/train8-method.md#observables) to the cell-averaged moments in A, B and C. Compare C vs B against A vs B at the outboard midplane, separately for edge, separatrix and SOL (r/a = 0.9, 1.0, 1.2).

- Measure mean profiles and gradients, signed particle and conductive heat fluxes by species, fluctuation power, spectra, correlation scales, distributions and extremes.
- Inspect small-eddy power in the high-frequency bands and map errors by radial cell, including both boundaries. Compare FNO-T's spatial Fourier mixing against the other mixers on identical support.
- Record nonfinite predictions, nonpositive densities, invalid directional temperatures, first failure time and affected support. Never repair a failed trajectory with observations or silently drop a run. Keep native Gkeyll diagnostics as a separate reconstruction check.
- Compute one discrepancy per run and radius. Report the median and P90 across runs. Divide median C–B discrepancy by median A–B discrepancy when the denominator is resolved. **1× means typical error matches observed window-to-window variability**, not a pass threshold or a noise floor. Use absolute errors and frozen training tolerances near zero. Preserve E0's drift, sampling and uncertainty flags.

## Selection and confirmation · E3-9 to E3-14

Use the rules frozen in E3-3. For signed fluxes, average first and take the absolute difference second. Do not tune the rules on validation outcomes.

1. Require reset skill over persistence, stable free runs and realistic fluctuation power. A forecast that decays to the mean can have low late MSE and still fail.
2. Rank eligible models by validation error in mean signed heat and particle fluxes, scaled per observable. Advance **at most two**. If none qualify, report the failures rather than promoting the lowest-MSE model.
3. **Only after screening:** train the finalists on the nested 64-run panel with three independent seeds. Keep H=1, C=4 and physical B=4.

For each selected fit, repeat reset and free-run scoring on the same validation panel. In parallel, stress-test 500 µs and 1 ms where contiguous records permit. Use earlier starting points, no resets and matched subwindows to measure profile drift, transport and particle/energy balance. Report unavailable support explicitly. Separate seed variation from physical variability.

The first stage needs no new fits. Confirmation needs verified train64 exports, a training budget and seed choices. E3 does not open the tests or establish end-to-end speedup; those belong to E6–E8.
