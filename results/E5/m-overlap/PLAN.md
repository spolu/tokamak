# E5 · Overlap and moment realizability · 31 December

Can local encoding preserve the strengths of [M222](../m-patch/README.md) without imposing a fixed two-cell radial boundary? Can a soft moment constraint improve physical admissibility without damping turbulence? Four new fits. No retraining of A or B. No hard positivity decoder.

| Fit | Spatial input → readout | Objective | Tokens/frame | Parameters | Placement |
|---|---|---|---:|---:|---|
| A · existing m222 | 222 → direct | MSE | 1,728 | 3,615,240 | historical four ranks |
| B · existing m122 | 122 → direct | MSE | 3,456 | 3,596,388 | historical four ranks |
| C · mo-c | O222 → mean | MSE | 3,264 | 3,618,312 | node 1, GPUs 0–3 |
| E · mo-e | O222 → mean | MSE + realizability | 3,264 | 3,618,312 | node 1, GPUs 4–7 |
| D · mo-d | 222 → direct | MSE + realizability | 1,728 | 3,615,240 | node 2, GPUs 0–3 |
| FCN3 · mo-fcn3 | grouped convolution → interpolation + grouped convolution | MSE | 1,728 | 3,585,797 | node 2, GPUs 4–7 |

**Contrasts.** C−A tests overlap with unchanged loss; C−B tests local packing at similar token counts. D−A and E−C test the same penalty on two architectures. E−D tests overlap with the penalty. Report the difference of those loss effects, not a population interaction estimate. FCN3−A tests a complete change of encoder and decoder at fixed latent grid, not the effects of either component separately. A and B use the completed four-rank fits, never the superseded eight-rank control.

## Architectures

- **[O222](../../../e1/forecast/overlap.py).** Pack 2×2×2 cells at stride 1×2×2. Pairs start at x = 0–10 and 12–34. No wrapping, padding or pair straddling the separatrix. Keep global radial attention over 34 positions and the closed-field endpoint connection on the first 11. Decode eight native cells and average the two estimates at every shared radius in FP32 before loss or feedback. Use one estimate at x = 0, 11, 12, 35. Save the RMS difference of the two pre-merge predictions over y,z for each field, shared radius (1–10, 13–34) and rollout frame, in standardized units. No agreement penalty.
- **[FCN3-style](../../../e1/forecast/conv_interp.py).** Adapt the per-field local encoding and interpolation-first decoding from [FourCastNet 3, §C.3–4](https://arxiv.org/abs/2507.12144) to the rectangular TCV grid. Not the full weather model. Grouped 4³ stride-two convolutions produce 16 features per dynamic field and four per static field. Concatenate a four-feature projection of the controls. Keep the 18×12×8 M processor. Upsample the first 144 normalized output channels to cell centers with separable trilinear interpolation (3/4, 1/4); apply grouped 3³ local convolution to nine fields. Periodic y, zero-shift periodic z only on closed lines, nearest endpoint extension elsewhere. Local kernels can mix across the separatrix. No spherical transforms, stochastic inputs, output constraint or transposed convolution.

The grouped encoder uses fewer multiply-adds than the 222 linear encoder. Counting two FLOPs per multiply-add, four dynamic frames, one static encoding and one prediction, encoder + decoder arithmetic is approximately 299 MFLOP for A and 253 MFLOP for FCN3 including interpolation. This excludes bias, padding, layout conversions and memory traffic. The same six FAFT blocks dominate FLOPs. Compare measured throughput and optimizer H100-hours separately.

## [Loss](../../../e1/forecast/realizability.py)

Use native-grid standardized MSE for all fits. D and E add the following term at weight 1.0, computed in FP32 after inverse normalization and nondimensionalization. For each species set $n_* = \sigma_{train}(M_0)$ and $v_*^2 = \sigma_{train}(M_{2\parallel})/n_*$. Define

$$a=\frac{M_0}{n_*},\quad b=\frac{M_1}{n_*v_*},\quad c=\frac{M_{2\parallel}}{n_*v_*^2},\quad d=\frac{M_{2\perp}}{n_*v_*^2}.$$

$$\lambda_-=(a+c)/2-\sqrt{((a-c)/2)^2+b^2},\qquad L_{real}=\operatorname{mean}_{batch,grid,species}\frac{[10^{-4}-\lambda_-]_+^2+[10^{-4}-d]_+^2}{2}.$$

The matrix condition jointly targets density and parallel temperature. No division by predicted density. The penalty does **not** guarantee positive moments. Keep both species, all radii and invalid reference cells in the ordinary forecast loss. No clipping, correction, masks or radius-specific weights. Selection and evaluation always use the original MSE, never the augmented training loss.

## Controls and readout

[Run definitions](../../../e1/m_overlap.py). Six FAFT-zero M blocks, width 192, temporal attention 6×32, spatial width 96, MLP 768. Four input frames, H=1. Use E5 train220 and validation16, training-only scales, real frame zero, standardized zero padding. No test observations. Seed 17, identical ordered startup draws (85% ordinary, 10% first 100, 5% first 20). Physical B8, two contiguous samples per rank. No accumulation, graph compilation or activation recomputation. Match C and E initialization exactly and D to historical A. AdamW peak 0.0003×√2, 8k warmup, cosine to 10%, decay .01. Maximum 400k updates / 3.2M targets per fit, unchanged E5 early stopping.

Synchronized four-rank probes on each node: eight warmups, 100 timed updates, train-only scoring, FP32 reference versus BF16 DDP (loss difference ≤2%, gradient cosine ≥.98), peak allocation <90%, exact next-step recovery and immutable checkpoint readback. Enforce the remaining lease at measured concurrent rates. Never splice, shorten, reassign or add fits. Report optimizer time separately from node wall time.

Checkpoint and monitor every 10k updates, full validation every 50k. Compare equal exposures and optimizer GPU-hours, training versus validation, best full reset and actual terminal checkpoint. Replay the terminal model in FP32 on all 16 cold and 16 warm cases. Keep [original physical screens](../m-patch/PLAN.md), numerical stops, unsupported values, common age and final windows, stripe minimum and parity, signed heat and particle transport, heating response and power. Report first-step and late failures separately; check whether positivity improves by suppressing fluctuations. One seed per fit. No dense-grid claim from the validation panel.
