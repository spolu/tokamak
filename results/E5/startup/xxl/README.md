# XXL and Deep XXL · signed separatrix flux

Same 16 validation simulations, row order, axes, Gkeyll reference values and windows as the [XL C4 comparison](../c4/README.md). Circles are six-block XXL; squares are twelve-block Deep XXL. A ratio of 1 matches Gkeyll, 0 means no net turbulent flux and negative values point inward. The dashed line marks 0.5. The axis is logarithmic above 1.5.

## Relative L2 · six vs twelve blocks

[![XXL relative L2 and Deep XXL flux ratios](deep-vs-relative.png)](deep-vs-relative.png)

## MSE reference vs Deep XXL

[![XXL MSE and Deep XXL flux ratios](deep-vs-mse.png)](deep-vs-mse.png)

| Terminal fit | Cold ≥half at 800–998 µs | Cold ≥half at end | Cold ≥half at end, κ=1.8 | Warm ≥half | Full cold grid passes |
|---|---:|---:|---:|---:|---:|
| XXL MSE | 16/16 | 16/16 | 8/8 | 16/16 | 0/16 |
| XXL relative L2 | 15/16 | 9/16 | 7/8 | 16/16 | 0/16 |
| Deep XXL relative L2 | 16/16 | 15/16 | 8/8 | 16/16 | 0/16 |

Deep XXL retains 70–131% of Gkeyll’s final cold flux in all eight κ=1.8 simulations. Its only reversal is `00047` (κ=1.2, δ=−0.15, 5 MW). The six-block relative fit instead has six inward fluxes at κ=1.2. These examples show why the [XL C4 high-elongation failure](../c4/README.md#why-do-the-18-cases-differ) cannot be attributed to elongation alone. Passing the half-flux threshold does not guarantee accurate magnitude, radial profiles or physical validity.

All models trained for 400,000 AdamW updates with four input slots and seed 17. The six-block models saw 1.6M targets at batch four; Deep saw 3.2M at batch eight. The comparisons do not isolate depth. Cold starts use G₀ only. Warm starts use four observations before the final 100 predictions. Final ages differ across simulations.

[Original terminal report](https://github.com/spolu/tokamak/tree/35bc31d00bf0e233b4b90dcd3d0e7d87486babff/results/E5/deep/physics) · [Source CSV](https://raw.githubusercontent.com/spolu/tokamak/35bc31d00bf0e233b4b90dcd3d0e7d87486babff/results/E5/deep/physics/separatrix.csv) · [Renderer](../xxl_flux.py)

Run `python -m results.E5.startup.xxl_flux --source PATH_TO_SOURCE_CSV` in the E1 reporting environment. The renderer verifies the source digest, recomputes every ratio and checks all 48 Gkeyll rows against the C4 data before plotting. No inference or checkpoint selection.
