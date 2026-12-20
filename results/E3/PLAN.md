# E3 · Free Run

**Planned · no E3 results yet.** Can a model lose track of individual eddies but still sustain the right turbulence and signed transport?

[Protocol and scorecard](../../PROTOCOL.md#e3--free-run) · [E2 closeout](../E2/README.md) · [Frozen checkpoints](../E2/checkpoints.json) · [Gkeyll reference](../E0/validation.md)

## 1. Evaluate the existing models first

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

## 2. Separate predictability from physical fidelity

**How long do the eddies match?** Keep E1's full reset score on its original 12,144 origins separate from the first lead of C. For each field, track standardized MSE, fluctuation correlation and retained RMS through the rollout. Remove each field's own binormal mean before comparing fluctuations. Report +2, 4, 8, 16, 32, 64 and 128 µs. Use all saved leads to find the first correlation below 0.5. Compare it with the corresponding Gkeyll fluctuation decorrelation time. Flag missing crossings and undefined correlations rather than replacing them with zero.

**What survives after decorrelation?** Apply the same [physical diagnostics](../E0/train8-method.md#observables) to the cell-averaged moments in A, B and C. Compare C vs B against A vs B at the outboard midplane, separately for edge, separatrix and SOL (r/a = 0.9, 1.0, 1.2).

- Measure mean profiles and gradients, signed particle and conductive heat fluxes by species, fluctuation power, spectra, correlation scales, distributions and extremes.
- Inspect small-eddy power in the high-frequency bands and map errors by radial cell, including both boundaries. Compare FNO-T's spatial Fourier mixing against the other mixers on identical support.
- Record nonfinite predictions, nonpositive densities, invalid directional temperatures, first failure time and affected support. Never repair a failed trajectory with observations or silently drop a run. Keep native Gkeyll diagnostics as a separate reconstruction check.
- Compute one discrepancy per run and radius. Report the median and P90 across runs. Divide median C–B discrepancy by median A–B discrepancy when the denominator is resolved. **1× means typical error matches observed window-to-window variability**, not a pass threshold or a noise floor. Use absolute errors and frozen training tolerances near zero. Preserve E0's drift, sampling and uncertainty flags.

## 3. Decide which models advance

Before evaluating C, freeze the diagnostic implementation, numerical failure rules, training-only flux scales, aggregation weights and tolerances for realistic fluctuation power. Use the same signed means for all models: average first, take the absolute difference second. Do not tune the rules on validation outcomes.

1. Require reset skill over persistence, stable free runs and realistic fluctuation power. A forecast that decays to the mean can have low late MSE and still fail.
2. Rank eligible models by validation error in mean signed heat and particle fluxes, scaled per observable. Advance **at most two**. If none qualify, report the failures rather than promoting the lowest-MSE model.
3. **Only after screening:** train the finalists on the nested 64-run panel with three independent seeds. Keep H=1, C=4 and physical B=4. Repeat reset and free-run scoring on the same validation panel. Separate seed variation from physical variability.
4. Stress-test 500 µs and 1 ms where contiguous records permit. Use earlier starting points, no resets and matched subwindows to measure profile drift, transport and particle/energy balance. Report unavailable support explicitly.

The first stage needs no new fits. Confirmation needs verified train64 exports, a training budget and seed choices. E3 does not open the tests or establish end-to-end speedup; those belong to E6–E8.
