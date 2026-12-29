# The ion-temperature dip at the separatrix

[**One-page PDF**](ion-temperature-hole.pdf) · [Original Figure 2](../report/FAFT-TCV.pdf#page=2) · [Plot](hole.png) · [Deep XL MSE 3.2M](https://github.com/spolu/tokamak/blob/88ea1e109aaa23e9b815e35cc059136cb5be11b4/results/E5/deep-xl/physics/README.md#shaping-and-ion-temperature-hole) · [1.6M results](../../E5/physics/README.md#ion-temperature-hole) · [Protocol](../../../PROTOCOL.md#ion-temperature-hole-test)

**29 December 2026 · FAFT Deep XL MSE 3.2M predicts a +16.2 eV rebound where Gkeyll gives +13.1 eV.** Antoine Hoffmann pointed out the missing ion-temperature “hole” in the bottom-right panel of Figure 2 (κ = 1.8, δ = +0.60, 1 MW). The original XL 1M forecast gives −0.2 eV. Deep XL reproduces the upward turn but overestimates its strength. At 0.1 MW it comes within 1.2 eV of Gkeyll at both measurement radii, yet the inner drop drifts too much to classify the result as a hit.

![Warm forecasts at 1 MW and 0.1 MW. Left: Gkeyll and FAFT ion temperatures. Right: rebound over five 40 µs blocks. Deep XL MSE (purple diamonds) peaks one block before Gkeyll at 1 MW.](hole.png)

## What the original forecast missed

At the outboard midplane, measure the rise `H` from 0.50 cm inside to 1.17 cm outside the separatrix. The two directional changes contribute unequally: `H = (ΔT∥ + 2ΔT⊥) / 3`. All values below are in eV for run `00254`. Deep XL observes eight preceding frames; the other warm forecasts observe four. All predict the same final 100 frames (200 µs) without resets. Repetition uses each model’s actual history.

| Source | ΔT∥ | ΔT⊥ | Rebound H |
|---|---:|---:|---:|
| Gkeyll, final 200 µs | −68.0 | +53.6 | **+13.1** |
| Repeat the four input frames | −79.4 | +50.2 | +7.0 |
| FAFT L 400k | −56.8 | +41.3 | +8.6 |
| FAFT XL 400k | −64.9 | +46.5 | **+9.4** |
| FAFT XL 1M, original report | −65.5 | +32.4 | **−0.2** |
| FAFT XL 1.6M | −67.1 | +49.6 | **+10.7** |
| FAFT XXL 1.6M | −66.6 | +56.6 | **+15.5** |
| Repeat the eight Deep XL inputs | −74.4 | +40.5 | +2.2 |
| **FAFT Deep XL MSE 3.2M** | **−71.9** | **+60.3** | **+16.2** |

**The difference is mainly perpendicular warming.** Its contribution to the rebound is +21.6 eV for the original XL 1M, +33.0 eV for XL 1.6M, +37.7 eV for XXL 1.6M and +40.2 eV for Deep XL, against +35.7 eV for Gkeyll. Deep XL predicts 198.6 eV inside and 214.8 eV outside, respectively 3.9 and 0.7 eV below Gkeyll. The larger inner error makes the rebound too strong.

**The rebound changes during the forecast.** In five consecutive 40 µs blocks, Gkeyll gives 4.7, 3.8, 13.8, 22.5 and 20.6 eV. Deep XL gives 12.0, 20.2, 23.5, 9.6 and 15.8 eV. Its peak comes one block early. The Gkeyll target drifts and lacks independent temporal support, so this example is **inconclusive** under the block test. A close 200 µs mean is not a resolved hit.

The [Deep XL MSE fit](https://github.com/spolu/tokamak/blob/88ea1e109aaa23e9b815e35cc059136cb5be11b4/results/E5/deep-xl/README.md) is `dxl-mse`: 12 blocks, 96.01M parameters, batch eight, startup-reweighted sampling and standardized MSE. We use its **3.2M-target endpoint** (400,000 updates), not the 2.4M minimum-reset checkpoint, the relative-L2 fit or six-block XL 3.2M. The [six-block XL and XXL 1.6M fits](../../E5/PLAN.md) have 28.05M and 95.96M parameters. All three used the same 220 training runs and seed 17, but history, sampling, batch and training exposure differ. This is not a depth-only comparison. The older fits used 32 runs, including a nearby shape (κ = 1.7, δ = +0.60) with a +9.5 eV rise at 1 MW.

## A stronger example at lower power

At **0.1 MW** with the same geometry (`00252`), both new warm forecasts resolve a dip. XL matches the rebound to 0.05 eV, though both of its absolute temperatures are about 8 eV too high. Repeating the four inputs gives +13.75 eV. XL 400k previously gave a resolved +9.22 eV.

**Does the dip develop from frame zero?** In the cold runs the initial state has a 48.39 eV *drop* between the two radii. No further observations enter the model. In the final 200 µs, XXL produces a resolved **+10.59 eV rise** at 0.1 MW. Both temperatures are still 16–19 eV too high. XL’s cold result is inconclusive. The [cold profiles](../../E5/physics/holes.png) compare the same target frames as the warm forecasts, separately from the common-age window.

| Final rebound H, eV | Warm · 0.1 MW | Cold · 0.1 MW | Warm · 1 MW | Cold · 1 MW |
|---|---:|---:|---:|---:|
| Gkeyll target | +7.94 | +7.94 | +13.07 | +13.07 |
| XL 1.6M | **+7.99** | +9.61 | +10.68 | +5.92 |
| XXL 1.6M | **+12.68** | **+10.59** | +15.54 | +11.28 |
| Deep XL MSE 3.2M | +9.20 | +17.90 | +16.24 | +19.40 |

Bold indicates a resolved hit, not a tolerance on magnitude. At 0.1 MW, Deep XL’s warm temperatures are 122.37 and 131.58 eV, versus 122.52 and 130.46 eV in Gkeyll. In both Deep XL starts, the outer rise is resolved but the **inner drop fails the drift check**. At 1 MW, cold Deep XL predicts 121.7 and 141.1 eV, about 81 and 74 eV too low. Capturing an upward turn does not imply accurate absolute temperatures.

## Across all 16 validation runs

| Forecast | Median / P90 absolute H error (eV) | Hits | Misses | False positives | Correct absences | Inconclusive |
|---|---:|---:|---:|---:|---:|---:|
| Warm XL 1.6M | 3.53 / 9.87 | 1 | 0 | 0 | 3 | 12 |
| Warm XXL 1.6M | 3.98 / 10.83 | 1 | 0 | 0 | 2 | 13 |
| Warm Deep XL MSE 3.2M | 4.56 / 13.31 | 0 | 0 | 0 | 1 | 15 |
| Cold final XL 1.6M | 8.15 / 14.99 | 0 | 0 | 3 | 0 | 13 |
| Cold final XXL 1.6M | 5.40 / 8.76 | 1 | 0 | 0 | 2 | 13 |
| Cold final Deep XL MSE 3.2M | 9.87 / 14.31 | 0 | 0 | 1 | 0 | 15 |

Deep XL beats repeating its eight inputs in 5/16 runs. Its median warm error is **4.56 eV versus 2.49 eV** for repetition. The 1.6M models also trail their own four-frame baseline (3.11 eV). All three improve on the XL 400k and XL 1M median errors (5.29 and 5.16 eV) but exceed the preceding Gkeyll window’s 2.67 eV. All 16 warm runs per model fail whole-grid stability checks. See [1.6M checks](../../E5/physics/README.md#physical-checks) and [Deep XL checks](https://github.com/spolu/tokamak/blob/88ea1e109aaa23e9b815e35cc059136cb5be11b4/results/E5/deep-xl/physics/README.md#radial-transport-and-physical-admissibility). The [E3 decision](../README.md) is unchanged.

## Physical interpretation

Hoffmann et al. describe a [local minimum in earlier TCV simulations](https://arxiv.org/pdf/2510.11874v2#page=10): hot eddies arriving along field lines can raise ion temperature outside a quieter region just inside the last closed flux surface. In the [Miller scan, §VI](https://arxiv.org/pdf/2605.01117v3#page=11), they propose that at low power, positive triangularity increases the distance along a field line between trapped ions and cold recycled ions, weakening cooling. The second argument concerns broader profile flattening, not a prediction of the precise dip at 1 MW. Our decomposition locates the forecast error; it cannot distinguish the mechanisms.

## Data and reproduction

No new inference, training or sealed tests. The build combines the E3 [profiles](profiles.csv) and [recovery measurements](recovery.csv), E5 [1.6M profiles](../../E5/physics/profiles.csv) and [blocks](../../E5/physics/holes.csv), and Deep XL MSE [profiles](deep/profiles.csv) and [blocks](deep/holes.csv). It matches each Gkeyll reference to E3. `A` and `B` are the penultimate and final 100 Gkeyll frames. Warm `I` averages four or eight observed frames as appropriate; cold `I` holds frame zero. [1.6M errors](../../E5/physics/hole-errors.csv) · [Deep XL errors](https://github.com/spolu/tokamak/blob/88ea1e109aaa23e9b815e35cc059136cb5be11b4/results/E5/deep-xl/physics/hole-errors.csv) · [Previous one-page version](https://github.com/spolu/tokamak/blob/ee29e135decd9000130fb34d6ad4e33b105022c2/results/E3/hole/ion-temperature-hole.pdf).

Use the [original weights](../fig11.md#what-the-plots-measure) on temperatures reconstructed from cell-averaged moments. The [hole test](../../../PROTOCOL.md#ion-temperature-hole-test) requires a resolved inner drop `D` (cells 5 → 10) and outer rise `H` (10 → 15). Evaluate uncertainty on the paired differences, not independent radii. Keep all finite estimates in the error summaries. A blank block SE means unresolved sampling or a held-input baseline. The test followed inspection of Figure 2; the counts are exploratory.

From `results/E3/hole/`, run `uv run --offline --no-project build.py` to redraw the figure and PDF from the aggregates (omit `--offline` for a first install). For the Deep XL extracts, run `python extract_deep.py OUT` with the verified output of the [pinned terminal reducer](https://github.com/spolu/tokamak/blob/88ea1e109aaa23e9b815e35cc059136cb5be11b4/results/E5/deep-xl/physics/README.md#reproduction). The [extractor](extract_deep.py) checks both source hashes and keeps only MSE results. For the 1.6M tables, follow the [E5 reproduction instructions](../../E5/physics/README.md#tables-and-reproduction). To regenerate only the original E3 CSVs, use the [E3 input layout](../fidelity/README.md#reproduction) plus the original train8 pilot exports. From `e1/`:

```sh
PYTHONPATH=.. uv run --locked python -B -m results.E3.hole.measure RECEIPTS FULL PANEL EVIDENCE PILOT
```

Use `--cached` only with the verified Figure 11 tails in place of `FULL`. [Measurement code](measure.py) · [PDF source](note.typ) · [Build checks](build.py).

Scientific discussion draft, not for publication. Data: Antoine C. D. Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion 66, 046022 (2026)](https://doi.org/10.1088/1741-4326/ae4eff). Publication or presentation requires prior approval and co-authorship.
