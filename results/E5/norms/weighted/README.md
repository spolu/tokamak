# E5 · D: target-weighted quadratic error

**25 December 2026 · worker launch.** The RTX pair started staging 220 training and 16 validation simulations at 13:40 CET. [Training objective](https://github.com/spolu/tokamak/commit/9d0643f4c4479ac8d3a5ca5a1bf40c05cb39cd8b) · [Device check](https://github.com/spolu/tokamak/commit/222c96ad1067a9765e1ed4814cbd7a14abf0295e). An H100-only preflight check was caught and corrected before GPU allocation. Production requires fresh on-node parity, restart and throughput checks. GPU compute €5.76/h per pair, excluding other resources, storage and tax.

**Plan before training.** One new FAFT XXL scratch fit. Does inverse target weighting preserve the warm physical gains of relative L2 while a quadratic residual preserves cold transport? The [first three fits](../physics/README.md) separate forecast skill, admissibility and transport. D is not a blend and adds no physics penalty.

For one standardized field of one example, let `N = 13,824`, `r² = mean((prediction − target)²)` and `s = (‖target‖₂ + 10⁻⁶) / √N`. The stabilizer is in norm units, exactly as for C. Use the same target standardization, not a local density, a frame increment or a predicted state.

| Spatial residual | No target weighting | Inverse target RMS |
|---|---|---|
| Quadratic | MSE · r² | **D · r² / s** |
| Linear in RMS | A · √(r² + 10⁻¹²) | C · r / s |

Average 36 per-example, per-field scalars equally in FP32. D's output gradient before that average is `2 × error / (N × s)`. It scales with error magnitude at fixed target and uses one inverse power of the target RMS, not two. B (cellwise MAE) remains a separate comparison. Do not compare raw loss magnitudes.

## Fixed design

- Same 95,958,088-parameter zero-shift model, train220, seed 17, initial weights, ordered 1,600,000 sampled targets, four frames with null prehistory and one-step prediction. Same AdamW schedule: 400,000 global updates of four examples, 8,000 warmup, peak 0.0003. Two RTX PRO 6000 Blackwell GPUs on a single node, two examples per GPU, BF16 autocast with FP32 weights and reductions. The original two-H100 SXM type was out of stock. D keeps the rank layout of A/B/C but changes GPU architecture and interconnect. The archived MSE control used four H100 ranks. Floating-point reduction order and throughput can differ; this is not a hardware-matched comparison.
- Same training-only scales and validation16. Require independent input, initial-weight, sampler, precision parity, exact restore and throughput checks before production. No gradient accumulation, recomputation, clipping of predicted fields, extra supervision, compilation or intermediate physical replay. No sealed tests.
- Save every 10,000 updates with standard MSE monitors. Evaluate full reset and four-step validation every 50,000 updates. Keep the original three-score stopping rule. Report the lowest full reset MSE and the actual terminal checkpoint separately. Evaluate the latter once warm and cold, not a checkpoint selected by physical performance.
- Compare with [all four existing endpoints](../pairs.md). First check warm stability in 16/16 and power in 21/21. Then check cold signed separatrix flux, recovery of at least half the reference in each case, whole-trajectory validity, all 34 interior radial cells in all 16 cases, profile errors and shaping responses. Retain all failures and incomplete support. Report warm correction MSE in train32 units. Do not promote a candidate on short forecasts alone.

[Objective](../../../../e1/xxl_norms.py) · [Tests](../../../../e1/tests/test_xxl_norms.py) · Private logical root `e5/norms-03/d/`. One guarded lease only; no automatic retry.
