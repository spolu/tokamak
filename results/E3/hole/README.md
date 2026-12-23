# The ion-temperature dip at the separatrix

[**One-page PDF**](ion-temperature-hole.pdf) · [Original Figure 2](../report/FAFT-TCV.pdf#page=2) · [Plot](hole.png) · [Data](recovery.csv) · [Protocol](../../../PROTOCOL.md#ion-temperature-hole-test)

**Antoine Hoffmann pointed out that the neural forecast in Figure 2 misses a “hole” in ion temperature.** In the bottom-right panel (κ = 1.8, δ = +0.60, 1 MW), the Gkeyll profile falls toward the separatrix, then rises again outside it. We went back to the stored nine-field forecasts. Two other fits reproduce much of the average rebound, but neither the time evolution nor the broader validation panel supports a general claim of predictive skill.

![Gkeyll and two FAFT XL forecasts. At 1 MW the 400k fit captures a dip but misses its late growth. At 0.1 MW, Gkeyll and XL 400k both show a resolved dip.](hole.png)

## What the original forecast missed

At the outboard midplane, measure the rise `H` from 0.50 cm inside to 1.17 cm outside the separatrix. The two directional changes contribute unequally: `H = (ΔT∥ + 2ΔT⊥) / 3`. All values below are in eV for run `00254`.

| Source | ΔT∥ | ΔT⊥ | Rebound H |
|---|---:|---:|---:|
| Gkeyll, final 200 µs | −68.0 | +53.6 | **+13.1** |
| Repeat the four input frames | −79.4 | +50.2 | +7.0 |
| FAFT L 400k | −56.8 | +41.3 | +8.6 |
| FAFT XL 400k | −64.9 | +46.5 | **+9.4** |
| FAFT XL 1M, original report | −65.5 | +32.4 | **−0.2** |

**XL 1M gets the parallel drop nearly right.** Its perpendicular contribution is only +21.6 eV versus +35.7 eV in Gkeyll, almost exactly cancelling the parallel drop. XL 400k captures more of that contribution (+31.0 eV). Its temperature is still 7.8 eV too low at the inner sample and 11.5 eV too low at the outer one.

The XL fits used independent schedules on the same 32 training runs. The closest training shape (κ = 1.7, δ = +0.60) already shows a +9.5 eV rebound at 1 MW. The signal exists in training, and part of it is present in the validation input. Neither fact proves that the model learned to generate the dip.

## A stronger example at lower power

At **0.1 MW** with the same validation geometry (`00252`), Gkeyll and XL 400k both pass the local dip test. The inward-side drops are 13.5 and 10.0 eV; the rebounds are **7.9 and 9.2 eV**, versus 13.8 eV from repeating the inputs. This local agreement coexists with a [whole-grid failure](../fidelity/validity.csv) for perpendicular ion temperature.

At **1 MW**, in contrast, the five consecutive 40 µs Gkeyll rebounds are 4.7, 3.8, 13.8, 22.5 and 20.6 eV. XL 400k stays between 8.3 and 10.5 eV. The target drifts and has too little independent temporal support for a resolved classification. The 13.1 eV rebound is a window mean, not a stationary estimate.

Across all 16 validation runs, median absolute rebound errors are **5.29 eV for XL 400k and 5.16 eV for XL 1M**, above both input repetition (3.11 eV) and the preceding Gkeyll window (2.67 eV). XL 400k has one hit, one correct absence, three false positives and eleven inconclusive comparisons. The original [E3 decision](../README.md) stands.

## Physical interpretation

Hoffmann et al. describe a [local minimum in earlier TCV simulations](https://arxiv.org/pdf/2510.11874v2#page=10): hot eddies arriving along field lines can raise ion temperature outside a quieter region just inside the last closed flux surface. In the [Miller scan, §VI](https://arxiv.org/pdf/2605.01117v3#page=11), they propose that at low power, positive triangularity increases the distance along a field line between trapped ions and cold recycled ions, weakening cooling. The second argument concerns broader profile flattening, not a prediction of the precise dip at 1 MW. Our decomposition locates the forecast error; it cannot distinguish the mechanisms.

## Data and reproduction

This retrospective check uses existing E3 replays, not new fits, inference or sealed tests. [Profiles](profiles.csv) give the 19 plotted radial cells. [Recovery](recovery.csv) covers both XL schedules in all 16 validation runs, the other four M/L fits in the 1 MW example, and the four closest positive-triangularity training runs. `A` and `B` are the penultimate and final 100 Gkeyll frames; `input` averages the four frames immediately before B, without pretending that repetitions add independent samples.

Use the [original weights](../fig11.md#what-the-plots-measure) on temperatures reconstructed from cell-averaged moments. The [hole test](../../../PROTOCOL.md#ion-temperature-hole-test) requires a resolved inner drop `D` (cells 5 → 10) and outer rise `H` (10 → 15). Evaluate uncertainty on the paired differences, not independent radii. Keep all finite estimates in the error summaries. A blank block SE means unresolved sampling or the four-frame baseline. The test followed inspection of Figure 2; the counts are exploratory.

From `results/E3/hole/`, run `uv run --offline --no-project build.py` to redraw the figure and PDF from the aggregates (omit `--offline` for a first install). To regenerate the CSVs, use the [E3 input layout](../fidelity/README.md#reproduction) plus the original train8 pilot exports. From `e1/`:

```sh
PYTHONPATH=.. uv run --locked python -B -m results.E3.hole.measure RECEIPTS FULL PANEL EVIDENCE PILOT
```

Use `--cached` only with the verified Figure 11 tails in place of `FULL`. [Measurement code](measure.py) · [PDF source](note.typ) · [Build checks](build.py).

Scientific discussion draft, not for publication. Data: Antoine C. D. Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion 66, 046022 (2026)](https://doi.org/10.1088/1741-4326/ae4eff). Publication or presentation requires prior approval and co-authorship.
