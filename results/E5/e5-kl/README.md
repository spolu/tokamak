# E5 · K and L

[Plan](PLAN.md) · [Loss and calibration](../../../e1/forecast/kl.py) · [Training configuration](../../../e1/m_kl.py) · [Forecast reducer](compare.py) · [Physics reducer](replays.py)

**Can one trained model recover the gains from averaging F and D predictions?** Compare two new four-GPU fits on the same M222 backbone. K balances MSE and relative L2, L uses relative L2 without MSE. Both add D’s unit-weight realizability penalty. The [stepwise ensemble](../e5-ensemble/README.md) is a two-forward reference, not a third new fit.

## Interim · 130k of 400k updates · 2 January 2027

**L leads at +8 µs on the 100k full scan. K has the lowest reset MSE.** Both beat D at +8 µs on all 16 simulations. L improves on F by 6.9% (11/16 wins) and on K by 6.6% (7/16 wins). Four 5 MW cases account for 86% of L’s mean gain over K. On the other 12, L’s mean is 1.8% lower.

| Fit | +8 µs at 50k | Reset at 100k | Four-step at 100k | +8 µs at 100k | H100·h at 100k |
|---|---:|---:|---:|---:|---:|
| A | .066506 | .008101 | .032358 | .065790 | 6.27 |
| F | **.051771** | .007511 | .023821 | .044468 | 3.83 |
| D | .061025 | .008025 | .030497 | .061061 | 6.39 |
| K | .061390 | **.007453** | .023686 | .044318 | 6.41 |
| L | .053583 | .007484 | **.022642** | **.041381** | 6.38 |

The ranking changed between full scans. On the smaller 130k monitor, F leads again at +8 µs: L trails by 2.7%, K by 6.4%. No K/L stability, power or transport measurements until terminal replay. The 400k ensemble results below are not matched to these checkpoints.

[Scores](progress.csv) · [Paired changes and wins](matched.csv) · [Progress plot](progress.png)

![Validation MSE by update and optimizer H100-hours](progress.png)

## Launch · 2 January 2027

Both fits started concurrently on one 8×H100 node. [Frozen deployment](https://github.com/spolu/tokamak/commit/ef67e8969d5ebb06e7d120aee1bad0cd5fe415c4).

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
