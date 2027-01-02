# E5 · K and L · 2 January 2027

**Can one M222 model keep the forecast gains from stepwise F+D while retaining D’s physical stability?** [Averaging predictions](../e5-ensemble/README.md) helped; averaging parameters did not. The stepwise F+D reference reached .023135 MSE at +8 µs, passed all 21 warm power tests and was stable on only 1/16 warm runs. D was stable on 5/16. Keep that distinction: averaging objectives is not equivalent to averaging predictions.

## Fixed objectives

Let $M$ be standardized nine-field MSE, $F$ the [relative L2 loss](../../../e1/forecast/relative.py) and $R$ the original [unit-weight realizability penalty](../../../e1/forecast/realizability.py). For each example and field, $F$ divides the spatial L2 norm of the standardized prediction error by the target norm plus $10^{-6}$, then averages over fields and examples. $R$ uses the same smallest-eigenvalue and perpendicular second-moment squared hinges as D, with margin $10^{-4}$. It encourages admissibility, not a guarantee.

| Fit | One-step training objective | GPUs | Status |
|---|---|---:|---|
| A · `m222` | $M$ | 4 | Existing |
| F · `mf-f` | $F$ | 2 | Existing |
| D · `mo-d` | $M + R$ | 4 | Existing |
| K · `mk-k` | $0.5 M + 0.5 c F + R$ | 4 | New, GPUs 0–3 |
| L · `mk-l` | $c F + R$ | 4 | New, GPUs 4–7 |

**Calibration.** Set $c$ once, before the distributed probe or any optimizer update. Use the first eight global training draws of eight examples each, in two-example rank slices. Evaluate the shared seed-17 initialization in FP32, TF32 off, with the original training-only scales. For each of the 64 examples, take the L2 norm of each forecast-loss gradient with respect to the standardized nine-field output, excluding $R$. Divide the mean norm for $M$ by the mean norm for $F$. Freeze this ratio for both lanes and bind it, the calibration digest, mixing fraction and penalty policy to the probe and checkpoint identity. Equal weights in K mean equal average gradient magnitudes **at initialization**, not equal losses or constant influence throughout training. L has no MSE term. F versus L changes the relative scale as well as adding the penalty.

[Calibration and losses](../../../e1/forecast/kl.py) · [Lane policies](../../../e1/m_kl.py) · [M222 controls](../m222/README.md)

## Training and evaluation

- One 8×H100 node; two concurrent four-rank fits. Global physical B8 **per fit**, C4, H1 only. Fixed 2×2×2 patches, 1,728 tokens/frame, six FAFT-zero blocks, width 192, 3,615,240 parameters. Same seed, initialization, ordered train220 draws, 85/10/5 startup sampling and zero-padded histories as A, F and D. No new seeds or tests.
- Same AdamW schedule: 8,000-step warmup, peak $3\cdot10^{-4}\sqrt{2}$, cosine to 10%, weight decay .01. Maximum 400k updates / 3.2M targets per fit, original early stopping. Require synchronized timing, BF16 parity, memory headroom, exact restart and enough lease time before production. No sequential fallback.
- Checkpoint and monitor every 10k. Full validation every 50k: reset (12,144 origins), four-step mean and fourth step +8 µs (12,096 origins). Ordinary standardized MSE, equal weight per simulation. Compare at matched updates and by optimizer H100-hours. Report selected and terminal checkpoints separately.
- At the **actual terminal** checkpoint, score full training reset and 16 cold plus 16 warm validation replays per fit. Uncorrected FP32, no clamps or masks. Report numerical completion, grid and midplane limits, density support, stability, power, transport and common-age heating. Retain the warm gate: beat persistence, 16/16 stable, 21/21 power checks.
- Report cold and warm Edge, Separatrix and SOL errors on [available and shared support](../e5-ensemble/site-errors.md). Recompute intersections for each comparison. Keep stopped runs and gaps visible. Compare with [stepwise F+D](../e5-ensemble/available.csv) as an existing two-forward benchmark, not another trained fit. No inference from averaged weights or new ensembles.

One seed per fit and four validation geometries. No claim of robustness across seeds or a causal decomposition of the ensemble gains. Hoffmann et al. [Gkeyll TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff).
