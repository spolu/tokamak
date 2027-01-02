# E5 · e5-scale · capacity at fixed realizability weight

**Question.** Does increasing width improve physical validity and cold transport, or only short forecasts? Compare the existing [M-D control](../m-real/README.md) with two new independent fits. No new M fit, other losses, extra seeds, ensembles or sealed-test evaluations.

| Fit | Run | Width | Spatial width | Parameters | H100 ranks |
|---|---|---:|---:|---:|---|
| M-D | `mo-d` | 192 | 96 | 3,615,240 | 4 historical |
| L-D | `scale-l` | 320 | 160 | 9,711,752 | 0–3 |
| XL-D | `scale-xl` | 544 | 288 | 28,049,704 | 4–7 |

## Fixed study design

- Six FAFT zero-shift blocks. Nonoverlapping 2×2×2 patches, 1,728 tokens/frame. [L and XL](../../E2d/big/PLAN.md) retain their original widths, attention heads and complete 32-channel Fourier groups.
- D = single-step standardized nine-field MSE plus the [realizability penalty](../m-real/objectives.md) at weight 1.0. Same FP32 eigenvalue calculation, margin and train220 scales. No forecast correction, masking or clipping. Validation excludes the penalty.
- Verified E0 exports only: same 220 training runs and 16 validation simulations. Four history slots, literal standardized zeros before G₀, first target G₁. Sample a uniform run, then 85% ordinary, 10% first 100 and 5% first 20. Match the ordered draws of `mo-d` at every recovery boundary. Seed 17 from scratch, not identical weights across widths.
- Physical B8 = four contiguous two-example slices. 400,000 AdamW updates (3.2M targets) per fit unless the original E5 early stop triggers. Warm up 8,000 updates to 0.0003 × √2, cosine to 10% of peak, decay 0.01. BF16 autocast with FP32 parameters and objective; deterministic algorithms. No gradient accumulation, recomputation or compilation.

## Engineering measurements

One eight-H100 SXM host. Disposable simultaneous two-rank probes (0–1 and 4–5), then simultaneous four-rank probes (0–3 and 4–7). Keep B8 fixed: four then two examples per GPU. Each probe checks FP32 vs BF16/DDP relative loss discrepancy ≤2%, gradient cosine ≥0.98, exact checkpoint restart, initialization, first 108 global draws, memory below 90%, eight warmups and 100 timed updates. Record aggregate targets/s per fit, predictions/s, peak memory and save time. Report speedup and efficiency (speedup / 2); host contention differs between layouts.

Use the measured concurrent four-rank rates to check the remaining lease, including validation, uploads, terminal physics and verification. Both fits must pass before starting production. Fresh processes reset all streams. Do not select training layout, parameters or endpoints by probe loss. Record optimizer hours separately from wall time.

## Validation and physics

- Every 500 updates log training. Checkpoint and monitor every 10k. Full validation every 50k: 12,144 reset and 12,096 four-step origins. Compare all three pairs on matched exposures, and plot against optimizer H100-hours separately. Report mean error and per-simulation wins. Record best full reset and actual terminal step separately.
- Full training reset at termination, then uncorrected FP32 rollouts from the actual terminal checkpoint, TF32 off: 16 cold and 16 warm per new fit. Cold starts from G₀; warm from four observations immediately preceding the last 100 frames. Compare cold and warm final 100; separately report common-age cold G400–499.
- Record numerical stops, whole-grid and midplane limits, first and late nonpositive counts, 21 power checks and the unchanged warm gate. Track density support, complete profiles, signed separatrix particle and conductive heat fluxes, and the 1 minus 0.1 MW separatrix ion-temperature response at matched age.
- Report edge, separatrix and SOL errors for both starts. Average six absolute physical discrepancies normalized by their respective 16-run mean absolute Gkeyll values, then average runs. Show counts, available support and the three-model intersection at each site. Recompute support for each pair. A gap is never zero. All 16 runs count for forecast MSE. One seed and four geometries; effects are descriptive.

Hoffmann et al., Gkeyll TCV Miller scan · [Dataset](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff). Only aggregate results are public.
