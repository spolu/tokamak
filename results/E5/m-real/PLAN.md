# E5 · M222 realizability weight · 1 January 2027

**Question.** Does a weaker one-step penalty reduce nonphysical moments without the cold transport and thermal drift seen at unit weight? Keep architecture, initialization, ordered draws and optimization fixed. [Prior stability analysis](../m-overlap/physics/stability.md) · [Loss definition](../m-overlap/PLAN.md#loss)

| Fit | Weight λ | Source | GPUs |
|---|---:|---|---|
| A · `m222` | 0 | Existing four-rank [patch control](../m-patch/README.md) | Historical |
| `mr-010` | 0.1 | Fresh fit from the same initialization | 0–3 |
| `mr-030` | 0.3 | Fresh fit from the same initialization | 4–7 |
| D · `mo-d` | 1 | Existing [realizability control](../m-overlap/README.md) | Historical |

## Training

One node, two concurrent four-rank fits. M222: fixed 2×2×2 patches, 1,728 tokens, six FAFT-zero blocks, width 192, 3,615,240 parameters. C4 history, B8 physical batch (two samples per rank), seed 17. Train220 only for scales and optimization. Same 85/10/5 startup draws, true initial frame with literal standardized zeros for missing history. Unchanged 8,000-update warmup, AdamW, cosine schedule, maximum 400,000 updates / 3.2M targets per fit, original early stopping. No new seeds or test access.

Minimize **standardized next-frame MSE + λ × [realizability](../../../e1/forecast/realizability.py)**. Same dimensionless smallest-eigenvalue and perpendicular second-moment squared hinges, both species, margin 0.0001. H1 only. No rollout gradients, other auxiliary losses, masking, clipping or inference changes. Record the coefficient in the [lane policy](../../../e1/m_overlap.py), probe and checkpoint contract. Confirm both lanes against the original A/D initialization and sampler before admitting production. Require simultaneous timing, BF16 vs FP32 parity, exact restart and memory headroom. No sequential fallback.

## Evaluation

- Checkpoint and fixed monitors every 10k updates. Full validation every 50k: reset (12,144 origins), four-step mean and fourth step +8 µs (12,096 origins), ordinary standardized MSE only. Compare at equal exposure and by optimizer H100-hours, including paired wins. Report best reset and actual terminal checkpoint separately.
- At each terminal checkpoint: full training reset, then 16 uninterrupted cold and 16 warm validation replays in FP32. Final 100 frames matched within run; separate cold age 800–998 µs. Preserve every failure and gap. Keep the original grid, midplane, density and power gates. No substitution of best-reset weights.
- Compare first versus late electron parallel temperature and density violations, supported profiles, signed particle and heat flux, cold temperature bias, power response and six [site errors](../m-overlap/physics/README.md#six-site-errors) (cold/warm × edge, separatrix and SOL). Report available and shared support. Inspect κ=1.8, δ=+0.60 separately without excluding other cases. One seed per setting: descriptive, not a population ranking.

Data: Gkeyll TCV Miller scan, Hoffmann et al. [Dataset](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff). Large artifacts remain private.
