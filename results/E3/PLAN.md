# E3 · Free Run

**[E3-1 setup](setup.md) and [E3-2 free runs](free-runs.md) complete · [E3-2b](restart-errors.md) complete through 32 µs · [E3-3 radial comparison](fig11.md) and [shaping](shaping.md) available for FAFT zero-shift XL 1M.** Can a model lose track of individual eddies but still sustain the right turbulence and signed transport?

[Protocol and scorecard](../../PROTOCOL.md#e3--free-run) · [E2 closeout](../E2/README.md) · [Frozen checkpoints](../E2/checkpoints.json) · [Gkeyll reference](../E0/validation.md)

## Task dependencies

| Task | Depends on | Output |
|---|---|---|
| `E3-1-setup` | E0 exports and frozen E2 checkpoints | Verified inputs, tested replay runner and frozen scoring rules. |
| `E3-2-free-runs` | E3-1 | Gkeyll baselines and 200 µs model trajectories, including failure records. |
| `E3-2b-paired-restarts` | E3-2, native kinetic checkpoints and approved budget | Matched solver-restart and small-perturbation controls. |
| `E3-3-physical-fidelity` | E3-2 and E3-2b controls | Forecast horizon, turbulence and signed transport scorecards. |
| `E3-4-confirmation` | E3-3, complete panel | Selection, conditional train64 fits, confirmation, stress tests and closeout. |

**Rollout and scoring can overlap.** Each trajectory needs its own baseline and predictions or failure record. E3-2 stored the entire panel before E3-3. Use those records without repeating inference.

## E3-1 · Setup

[Verification and selection rules](setup.md) · [Frozen thresholds and code hashes](setup.json) · [Implementation](../../e1/freerun/)

Three workstreams:

- **Inputs:** verify the checkpoint panel, validation exports, transforms, native clocks and common windows below.
- **Runner:** test causal feedback, lead alignment, failure logging and the output format on fixtures.
- **Rules:** implement and test the three scoring methods in parallel. Freeze the diagnostic code, training-only scales, tolerances, failure rules and ranking weights before evaluating model predictions.

For E3-2, start with **FAFT zero-shift XL 1M** (`faft-zero-xl-1m`) and **L 1M** (`faft-zero-l-1m`). These are the forecast reference and lower-cost comparison, not preselected physics finalists. Apply the same evaluation to every selected checkpoint before ranking.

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

## E3-2 · Free runs

[Results](free-runs.md) · [Gkeyll correlation plot](correlation.png) · [Aggregate data](free-runs.json). All 224 trajectories reached +200 µs with no numerical stops. This is not a physical-fidelity pass.

- **Baseline:** check A vs B against E0 once per validation run. Record decorrelation times, reference discrepancies and uncertainty flags.
- **Replay:** prioritize XL 1M and L 1M together. Generate C once per checkpoint and run. Key the predictions or failure record by checkpoint, run and forecast origin. Trajectories are independent; the 100 steps within each are sequential.

Require 32 consecutive historical frames at the origin, expose only the last four of A. Predict all nine fields every 2 µs. Append predictions directly, retaining static geometry and prescribed controls. No resets, future diagnostics, clipping or masking. **+10 µs is the first forecast with no observed dynamic input.** This gives 224 free trajectories and 22,400 predicted frames for the full initial panel, not 22,400 independent samples.

## E3-2b · Paired restarts

[Matched field errors, clocks and closeout](restart-errors.md) · [Restart correlations](restart-correlations.md) · [Cost and alignment check](paired-restarts.md) · [Aggregate preflight](paired-restarts.json). The original A/B comparison measures consecutive-window variability, not divergence from a shared origin. Add unchanged and slightly perturbed Gkeyll continuations, comparing both with the corresponding archived and neural trajectories. Keep this panel separate from the frozen E3-2 windows. Use four branches from each of two matched 0.5 MW states. Run two unchanged replicas and opposite tiny perturbations through 16 native intervals (32 µs), not the full 200 µs proposal.

## E3-3 · Physical fidelity

Run all three analyses concurrently on the same E3-2 outputs. Never repeat inference per metric.

**Forecast horizon.** Keep E1's full reset score on its original 12,144 origins separate from the first lead of C. For each field, track standardized MSE, fluctuation correlation and retained RMS through the rollout. Remove each field's own binormal mean before comparing fluctuations. Report +2, 4, 8, 16, 32, 64 and 128 µs. Use all saved leads to find the first correlation below 0.5. Compare it with the corresponding Gkeyll fluctuation decorrelation time. Flag missing crossings and undefined correlations rather than replacing them with zero.

**Turbulence.** [Figure 11 comparison](fig11.md): density and potential RMS, density and flux skewness, signed transport and profiles for the forecast reference only. This does not select a model. For the full panel, measure mean profiles and gradients, fluctuation power, spectra, correlation scales, distributions and extremes. Inspect small-eddy power in the high-frequency bands and map errors by radial cell, including both boundaries. Compare FNO-T's spatial Fourier mixing against the other mixers on identical support.

**Transport.** Compare signed particle and conductive heat fluxes by species and radius. Average first and take the absolute difference second.

Apply the same [physical diagnostics](../E0/train8-method.md#observables) to the cell-averaged moments in A, B and C. Compare C vs B against A vs B at the outboard midplane, separately for edge, separatrix and SOL (r/a = 0.9, 1.0, 1.2).

- Record nonfinite predictions, nonpositive densities, invalid directional temperatures, first failure time and affected support. Never repair a failed trajectory with observations or silently drop a run. Keep native Gkeyll diagnostics as a separate reconstruction check.
- Compute one discrepancy per run and radius. Report the median and P90 across runs. Divide median C–B discrepancy by median A–B discrepancy when the denominator is resolved. **1× means typical error matches observed window-to-window variability**, not a pass threshold or a noise floor. Use absolute errors and frozen training tolerances near zero. Preserve E0's drift, sampling and uncertainty flags.

## E3-4 · Confirmation

Select only after E3-3 accounts for every checkpoint and run, including failures. Use the [rules frozen in E3-1](setup.md#selection). Do not tune them on validation outcomes.

1. Require reset skill over persistence, stable free runs and realistic fluctuation power. A forecast that decays to the mean can have low late MSE and still fail.
2. Rank eligible models by validation error in mean signed heat and particle fluxes, scaled per observable. Advance **at most two**. If none qualify, report the failures rather than promoting the lowest-MSE model.
3. **Only for qualifying finalists:** verify the nested train64 exports and training-only transforms. Freeze the training budget and seed list. Train each finalist with three independent seeds, keeping H=1, C=4 and physical B=4. Up to six fits can run concurrently. Select checkpoints by full reset MSE.
4. As each fit finishes, repeat reset and 200 µs scoring on the same validation panel. In parallel, stress-test 500 µs and 1 ms where contiguous records permit. Use earlier starting points, no resets and matched subwindows to measure profile drift, transport and particle/energy balance.
5. Close after accounting for every seed, failure and unsupported window. Separate seed variation from physical variability and record the decision for E4. If no model qualifies, skip training and close with the screening results.

Train64 readiness checks can overlap screening if exports already exist. Defer costly expansion until selection unless separately approved. E3 does not open the tests or establish end-to-end speedup; those belong to E6–E8.
