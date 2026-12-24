# The ion-temperature dip at the separatrix

[**One-page PDF**](ion-temperature-hole.pdf) · [Original Figure 2](../report/FAFT-TCV.pdf#page=2) · [Plot](hole.png) · [1.6M results](../../E5/physics/README.md#ion-temperature-hole) · [Protocol](../../../PROTOCOL.md#ion-temperature-hole-test)

**24 December 2026 · Both 1.6M models recover the rise that Antoine Hoffmann noticed was missing in Figure 2.** In the bottom-right panel (κ = 1.8, δ = +0.60, 1 MW), Gkeyll’s ion temperature falls toward the separatrix, then rises by 13.1 eV. The original XL 1M forecast gives −0.2 eV. Starting from the same four frames, XL 1.6M gives **+10.7 eV** and XXL 1.6M **+15.5 eV**. The clearest evidence that a dip can develop without inheriting it comes from a different case: XXL at 0.1 MW.

![Warm forecasts at 1 MW and 0.1 MW. Left: Gkeyll and FAFT profiles. Right: rebound over five 40 µs blocks. At 1 MW, XXL reaches the late rebound earlier than Gkeyll.](hole.png)

## What the original forecast missed

At the outboard midplane, measure the rise `H` from 0.50 cm inside to 1.17 cm outside the separatrix. The two directional changes contribute unequally: `H = (ΔT∥ + 2ΔT⊥) / 3`. All values below are in eV for run `00254`. Warm forecasts use four observed frames, followed by 100 predictions without resets over the same final 200 µs.

| Source | ΔT∥ | ΔT⊥ | Rebound H |
|---|---:|---:|---:|
| Gkeyll, final 200 µs | −68.0 | +53.6 | **+13.1** |
| Repeat the four input frames | −79.4 | +50.2 | +7.0 |
| FAFT L 400k | −56.8 | +41.3 | +8.6 |
| FAFT XL 400k | −64.9 | +46.5 | **+9.4** |
| FAFT XL 1M, original report | −65.5 | +32.4 | **−0.2** |
| FAFT XL 1.6M | −67.1 | +49.6 | **+10.7** |
| FAFT XXL 1.6M | −66.6 | +56.6 | **+15.5** |

**The difference is mainly perpendicular warming.** Its contribution to the rebound rises from +21.6 eV in XL 1M to +33.0 eV in XL 1.6M and +37.7 eV in XXL 1.6M, against +35.7 eV in Gkeyll. The two new models still underestimate absolute temperature at both radii by 4.9–7.6 eV.

**The rebound changes during the forecast.** In five consecutive 40 µs blocks, Gkeyll gives 4.7, 3.8, 13.8, 22.5 and 20.6 eV. XXL rises earlier and finishes at 20.0 eV; XL finishes at 13.0 eV. The Gkeyll target drifts and lacks independent temporal support, so this example is **inconclusive** under the block test. A close 200 µs mean is not a resolved hit.

The [new XL and XXL fits](../../E5/PLAN.md) have 28.05M and 95.96M parameters. They share the same 220 training runs, seed 17 and 1.6 million ordered next-frame targets. These are independent endpoints, not intermediate checkpoints of the longer XL schedule. The older 32-run fits used different schedules and excluded early startup targets. A nearby training shape (κ = 1.7, δ = +0.60) already showed a +9.5 eV rebound at 1 MW. We cannot attribute the improvement to more data alone.

## A stronger example at lower power

At **0.1 MW** with the same geometry (`00252`), both new warm forecasts resolve a dip. XL matches the rebound to 0.05 eV, though both of its absolute temperatures are about 8 eV too high. Repeating the four inputs gives +13.75 eV. XL 400k previously gave a resolved +9.22 eV.

**Does the dip develop from frame zero?** In the cold runs the initial state has a 48.39 eV *drop* between the two radii. No further observations enter the model. In the final 200 µs, XXL produces a resolved **+10.59 eV rise** at 0.1 MW. Both temperatures are still 16–19 eV too high. XL’s cold result is inconclusive. The [cold profiles](../../E5/physics/holes.png) compare the same target frames as the warm forecasts, separately from the common-age window.

| Final rebound H, eV | Gkeyll | Warm XL 1.6M | Warm XXL 1.6M | Cold XL 1.6M | Cold XXL 1.6M |
|---|---:|---:|---:|---:|---:|
| 0.1 MW | +7.94 | **+7.99** | **+12.68** | +9.61 | **+10.59** |
| 1 MW | +13.07 | +10.68 | +15.54 | +5.92 | +11.28 |

Bold indicates a resolved hit, not a tolerance on magnitude. At 1 MW, cold XXL’s +11.28 eV rise hides absolute temperatures about 65 eV too low at both radii.

## Across all 16 validation runs

| Forecast | Median / P90 absolute H error (eV) | Hits | Misses | False positives | Correct absences | Inconclusive |
|---|---:|---:|---:|---:|---:|---:|
| Warm XL 1.6M | 3.53 / 9.87 | 1 | 0 | 0 | 3 | 12 |
| Warm XXL 1.6M | 3.98 / 10.83 | 1 | 0 | 0 | 2 | 13 |
| Cold final XL 1.6M | 8.15 / 14.99 | 0 | 0 | 3 | 0 | 13 |
| Cold final XXL 1.6M | 5.40 / 8.76 | 1 | 0 | 0 | 2 | 13 |

Both warm medians improve on XL 400k (5.29 eV) and XL 1M (5.16 eV), but neither beats repeating the inputs (3.11 eV) or the preceding Gkeyll window (2.67 eV). The new models beat both references on the **parallel** contribution, not the perpendicular one. All 16 warm runs per new model fail the [whole-grid stability checks](../../E5/physics/README.md#physical-checks). The local successes do not establish reliable simulation or change the [E3 decision](../README.md).

## Physical interpretation

Hoffmann et al. describe a [local minimum in earlier TCV simulations](https://arxiv.org/pdf/2510.11874v2#page=10): hot eddies arriving along field lines can raise ion temperature outside a quieter region just inside the last closed flux surface. In the [Miller scan, §VI](https://arxiv.org/pdf/2605.01117v3#page=11), they propose that at low power, positive triangularity increases the distance along a field line between trapped ions and cold recycled ions, weakening cooling. The second argument concerns broader profile flattening, not a prediction of the precise dip at 1 MW. Our decomposition locates the forecast error; it cannot distinguish the mechanisms.

## Data and reproduction

No new inference, training or sealed tests. The build joins the original E3 [profiles](profiles.csv) and [recovery measurements](recovery.csv) to the E5 [1.6M profiles](../../E5/physics/profiles.csv) and [per-run observations and blocks](../../E5/physics/holes.csv). It checks the Gkeyll references and warm inputs against E3. `A` and `B` are the penultimate and final 100 Gkeyll frames. The warm baseline averages four observed frames; the cold baseline holds frame zero. [All E5 windows and errors](../../E5/physics/hole-errors.csv) · [Previous one-page version](https://github.com/spolu/tokamak/blob/7a1fb4d9aee3d6d3e22eb618140db7d65f20670b/results/E3/hole/ion-temperature-hole.pdf).

Use the [original weights](../fig11.md#what-the-plots-measure) on temperatures reconstructed from cell-averaged moments. The [hole test](../../../PROTOCOL.md#ion-temperature-hole-test) requires a resolved inner drop `D` (cells 5 → 10) and outer rise `H` (10 → 15). Evaluate uncertainty on the paired differences, not independent radii. Keep all finite estimates in the error summaries. A blank block SE means unresolved sampling or the four-frame baseline. The test followed inspection of Figure 2; the counts are exploratory.

From `results/E3/hole/`, run `uv run --offline --no-project build.py` to redraw the figure and PDF from the aggregates (omit `--offline` for a first install). For the 1.6M tables, follow the [E5 reproduction instructions](../../E5/physics/README.md#tables-and-reproduction). To regenerate only the original E3 CSVs, use the [E3 input layout](../fidelity/README.md#reproduction) plus the original train8 pilot exports. From `e1/`:

```sh
PYTHONPATH=.. uv run --locked python -B -m results.E3.hole.measure RECEIPTS FULL PANEL EVIDENCE PILOT
```

Use `--cached` only with the verified Figure 11 tails in place of `FULL`. [Measurement code](measure.py) · [PDF source](note.typ) · [Build checks](build.py).

Scientific discussion draft, not for publication. Data: Antoine C. D. Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion 66, 046022 (2026)](https://doi.org/10.1088/1741-4326/ae4eff). Publication or presentation requires prior approval and co-authorship.
