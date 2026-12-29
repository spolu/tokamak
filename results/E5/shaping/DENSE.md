# E5 · Dense shaping grid

**Complete the frozen Deep XL MSE map, not a held-out evaluation.** Use 15 elongations κ = 1.10…1.80 by 0.05, 17 triangularities δ = −0.600…+0.600 by 0.075 (including zero), and 0.1, 0.5, 1, 5 MW. This gives 255 geometries and 1,020 coordinates. [Grid](../../../e1/shaping_grid.py) · [Native initializer](../../../e1/shaping_native.py) · [220-run pilot](https://github.com/spolu/tokamak/tree/4ec1462221d40572e1852015074c63777886ea40/results/E5/shaping).

| Coordinates | Count | Source of neural prediction |
|---|---:|---|
| Available training | 220 | Reuse the complete 2 ms pilot, including flagged cases |
| Missing training archives | 4 | New rollout |
| Validation and test positions | 16 + 16 | New rollouts using only coordinates from the public scan table |
| Intermediate shapes | 764 | New rollouts |

No new evaluation of Gkeyll outcomes on held-out data. Test archives, test initial conditions and targets remain sealed. No refit or selection. Shape IDs `s000`…`s254` and point IDs `d0000`…`d1019` are indices in ascending κ, δ, then power order. They are **not** five-digit Gkeyll run IDs.

## Native inputs before GPU admission

Generate the initial state and eleven geometry channels with the original Gkeyll frame-zero revision `75c25360e3deae1c3209b9c8ba1b8a197560d170` and TCV deck. Use the original mesh, P1 basis, maps, projections, Poisson solve and boundary conditions. Replace only the execution section with initial-condition application, frame-zero configuration-space diagnostics and release. No time advance or distribution archive. Use native modal cell means, not products of primitive means, geometry interpolation or a zero potential substitution.

The initial Maxwellian does not depend on source power. Across 56 training shapes and 220 archived starts, all normalized FP32 model inputs except the power control agree within each shape. Maximum pre-rounding difference was below 1.5 × 10⁻¹³ training standard deviations. Use the 1 MW initialization at each shape and supply the actual power separately at inference. Cross-check all powers on an anchor. Generate all 255 geometries, including 56 with training references, and require agreement with all 220 training starts. The 220 old trajectories are not rerun. Check every channel separately in the frozen units, RMS ≤ 5 × 10⁻⁵ and maximum absolute difference ≤ 0.002. Require finite states, positive initial densities and temperatures, positive Jacobian and field magnitude, and positive definite contravariant metric. Reject incomplete coverage. Verify off-host digests before retirement.

## Inference and comparison

Use the terminal MSE checkpoint at update 400,000, C8 FP32 as in the pilot. Seven literal standardized null slots and the real native G₀, then predictions alone. Each new trajectory requests 1,000 steps (2 ms). Repeat the timing and prefix check on all eight devices before admission. Freeze shape, power, geometry and normalization. No resets, clipping, outcome-based reruns or interpolation. Keep the first numerically failed frame but do not feed it back. Account for all points even when a window is unavailable.

[Dense replay](../../../e1/shaping_dense.py) uses eight disjoint lanes of 100 points. Recheck the pilot identity and train-only scales, and require the expected shape, control triple, source version, initializer digest and native G₀ digest for each point. Time 64 synchronized predictions after eight warmups on each H100. Require exact replay of the first eight, then discard the probes. Allow 30% above the time implied by the slowest concurrent rate plus 1,500 s for diagnostics, output and coordination. Retain the full trajectory and the last two disjoint windows where available. No reference endpoint is assigned to a synthetic prediction.

The common model map uses frames 901–1,000. At each of 34 radii, show nₑ, Tₑ, Tᵢ, signed turbulent electron E×B flux, and conductive Qₑ and Qᵢ with the [pilot definitions](PLAN.md). A nonpositive density blocks the entire radius-window. Keep short-sampling and drift flags. Only show differences when a genuine Gkeyll reference exists at the same age. The 220-run matched-time view stays separate. These maps do not establish physical fidelity off the training grid.

Private logical artifacts: `e5/shaping-native-01/` and `e5/shaping-dense-01/`. Public code and aggregate statistics only. Antoine C. D. Hoffmann et al. [TCV scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use; publication approval and co-authorship unconfirmed.
