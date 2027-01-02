# E5 · K and L

[Plan](PLAN.md) · [Loss and calibration](../../../e1/forecast/kl.py) · [Training configuration](../../../e1/m_kl.py) · [Forecast reducer](compare.py) · [Physics reducer](replays.py)

**Can one trained model recover the gains from averaging F and D predictions?** Compare two new four-GPU fits on the same M222 backbone. K balances MSE and relative L2, L uses relative L2 without MSE. Both add D’s unit-weight realizability penalty. The [stepwise ensemble](../e5-ensemble/README.md) is a two-forward reference, not a third new fit.

## Launch · 2 January 2027

Both fits started concurrently on one 8×H100 node. [Frozen deployment](https://github.com/spolu/tokamak/commit/ef67e8969d5ebb06e7d120aee1bad0cd5fe415c4). No K/L validation results yet.

**Frozen scale: $c=2.03321172259754$.** On the first 64 training examples, mean output-gradient norms were .006531917 for MSE and .003212610 for relative L2. The initialization and ordered draws matched A, F and D. With $M$ = MSE, $F$ = relative L2 and $R$ = realizability, K uses $0.5 M + 1.016606 F + R$ and L uses $2.033212 F + R$ (rounded). The equal weighting applies at initialization only.

| Fit | GPUs × local batch | Training targets/s | Scoring frames/s | BF16 loss gap | Gradient cosine | Exact restart |
|---|---|---:|---:|---:|---:|---|
| K | 4 × 2 | 140.14 | 1,109 | .0179% | .999985 | Yes |
| L | 4 × 2 | 142.58 | 1,104 | .0131% | .999983 | Yes |

Concurrent 100-update probe after eight warmup updates. Discarded probe weights; production starts from the original seed. Rates exclude staging and replay. Relative loss gap and cosine compare BF16 training with FP32.

## Existing validation benchmarks

| Predictor | Reset MSE | Four-step MSE | +8 µs MSE | Warm stable | Power | Cold / warm profiles |
|---|---:|---:|---:|---:|---:|---:|
| A · MSE | .004926 | .015373 | .028712 | 0/16 | 15/21 | 14 / 14 |
| F · Relative L2 | .004770 | .013711 | .025182 | 0/16 | 15/21 | 11 / 16 |
| D · MSE + R | .004931 | .015204 | .028172 | 5/16 | 18/21 | 16 / 16 |
| Stepwise F+D | .004331 | .012647 | .023135 | 1/16 | 21/21 | 15 / 16 |

Stepwise F+D reduced +8 µs MSE 8.1% versus F and passed all 21 power checks. Yet 15 of its 16 warm runs exceeded the limit on nonpositive parallel electron temperature. Track accuracy and stability separately. [Original fits](../m222/) · [All ensemble comparisons](../e5-ensemble/)

## Measurement rules

All forecast comparisons use ordinary standardized MSE over the same validation simulations, never the training objective. Fixed 10k monitors and full 50k scans have different origin sets. Monitor values are not full validation scores. The optimizer clock counts training time × four H100s per new fit, excluding evaluation. F trained on two H100s with the same global B8 and draw sequence.

Compare actual terminal replays at each site on all supported runs and on common support. Match each pair separately. Include stepwise F+D as a separate benchmark without mixing its support into the five-fit panel. The warm gate requires lower reset MSE than persistence, all 16 stable and all 21 power checks. No changes to the physical tolerances, no inference correction and no sealed tests.

Hoffmann et al. [Gkeyll TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff).
