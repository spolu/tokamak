# E5 · XXL-D · training duration at fixed width

Does a larger model recover the cold particle transport lost at [XL-D](../e5-scale/README.md)? Does a full 3.2M-target schedule help compared with a 1.6M-target fit that has already decayed its learning rate?

| Independent fit | Targets | AdamW updates | Warmup | Equivalent passes | Ranks × local batch |
|---|---:|---:|---:|---:|---:|
| `xxd-32` | 3,200,000 | 400,000 | 8,000 | 17.70 | 8 × 1 |
| `xxd-16` | 1,600,000 | 200,000 | 4,000 | 8.85 | 8 × 1 |

## Fixed controls

- Two scratch fits of the original six-block [XXL](../../../e1/forecast/e5.py), not Deep XXL. FAFT zero shift, width 1,024, 32 temporal heads, 95,958,088 parameters. Nonoverlapping 2×2×2 patches, 1,728 tokens/frame.
- C4, physical B8, H1 only. Predict nine standardized moments and potential channels in total at +2 µs. D = standardized MSE plus the [realizability penalty](../m-real/objectives.md) at λ = 1.0. No autoregressive training, masking, clipping or forecast correction. The penalty is not part of evaluation MSE.
- Verified E0 exports only. Same train220 normalization, 180,783 eligible targets, 16 validation simulations. Use actual G₀, literal standardized zeros before G₀, first target G₁. Uniform simulation, then 85% ordinary, 10% first 100 and 5% first 20. Match the ordered draws of M-D through each recovery boundary. Same initialization and seed 17 for both XXL fits.
- Each fit warms up for 2% of its own updates to 0.0003 × √2, then follows a cosine to 10% of peak. Weight decay 0.01. No gradient accumulation or recomputation. Deterministic BF16 autocast, FP32 parameters and loss. Unchanged E5 early stopping: three successive full reset scores more than 1% above the preceding best.
- One eight-H100 SXM host per fit. Each must pass its own disposable preflight on the production layout before training. Check speed and remaining lease, ordered first 108 global draws, FP32 versus BF16/DDP relative loss discrepancy ≤2%, gradient cosine ≥0.98, peak allocation below 90%, exact next-update recovery. Reset seed and optimizer afterward. Do not select settings by probe outcomes.

## Comparisons

1. **Equal exposure.** Short terminal vs long at 200k updates. The long fit is still mid-schedule. This contrast tests the schedule at fixed exposure, not extra training.
2. **Complete schedules.** Short vs long terminal scores and physical diagnostics. This comparison changes exposure and learning-rate schedule together. Never substitute the long midpoint for the short fit.
3. **Scale.** Compare with M-D, L-D and XL-D at shared exposures and against optimizer H100-hours. The smaller fits used four ranks, not eight. Same ordered draws do not imply identical reductions. One seed and four validation geometries: descriptive comparisons only.

Log every 500 steps, checkpoint and monitor every 10k, full validation every 50k. Score all 16 runs: 12,144 reset and 12,096 four-step origins. Report best and terminal separately. Include full training reset at termination. From each actual terminal checkpoint, run 16 cold and 16 warm FP32 trajectories without TF32. Cold starts at G₀; warm uses the four observed frames before the last 100 targets. Compare both final 100-frame windows and cold G400–499 separately.

Keep numerical stops, grid, midplane, stability and all 21 power checks separate. Report the six [site errors](../e5-scale/site-errors.md), available and matched counts, joint and pair-specific intersections, profile coverage, signed particle and heat flux, weak reversals and the common-age separatrix ion-temperature response to 1 vs 0.1 MW. No missing value is zero. No sealed tests.

Hoffmann et al. · [Gkeyll TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff). Aggregate results only.
