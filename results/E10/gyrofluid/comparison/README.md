# E10 · Radial profiles against Gkeyll

**The neural models have a clear lead on demonstrated duration and transport.** The four-moment solver can keep smooth starting profiles close to Gkeyll for tens of microseconds. It has not reproduced the particle and heat fluxes that maintain them. No saved comparison here has the same start, shape, clock and averaging window for both a neural and a fluid forecast. Do not divide their errors to estimate an advantage.

[Gyrofluid and pilot errors](pilots.csv) · [Validation medians and bounds](validation.csv) · [Neural scorecard](https://github.com/spolu/tokamak/blob/e1d67e957ea044de04880eeecbd04ecca723ed57/results/E5/scorecard/README.md) · [Published XXL radial curves](https://github.com/spolu/tokamak/blob/main/results/E5/physics/tail-profiles.png) · [Deep XL shaping atlas](https://tokamak-tcv.s3-website.fr-par.scw.cloud/shaping/)

## What changes from the initial profile?

The [shared-node solver](../node/README.md) reached 32 µs from frame zero in both inspected training cases at both timesteps. At this last common clock it beat simply keeping the initial Gkeyll profile in **3 of 12** comparisons at each timestep, but only **2 of 12 at both**: negative-triangularity electron density and ion temperature. The third win was electron heat flux at the fine step and particle flux at the coarse step. No flux improved consistently. These are paired descriptive comparisons, not independent samples.

![Per-profile errors against holding the initial values at 32 microseconds](history.png)

### Two cold pilots, κ = 1.7, 1 MW per species

Relative radial L1 errors across all 34 interior midplane radii, **single snapshots** at 32 µs. Fine = 2,000 SSPRK3 steps per native interval, coarse = 1,000. The starting profile has essentially no flux.

| Shape and prediction | nₑ | Tₑ | Tᵢ | Γ | Qₑ | Qᵢ |
|---|---:|---:|---:|---:|---:|---:|
| NT −.60 · hold initial | 3.4% | 5.5% | 3.2% | 100% | 100% | 100% |
| NT · fine | 3.0% | 10.5% | 1.8% | 101% | 94% | 102% |
| NT · coarse | 3.1% | 10.5% | 1.9% | 92% | 215% | 268% |
| PT +.60 · hold initial | 2.5% | 6.0% | 4.1% | 100% | 100% | 100% |
| PT · fine | 6.7% | 22.3% | 4.2% | 201% | 333% | 242% |
| PT · coarse | 6.6% | 22.3% | 4.3% | 196% | 191% | 154% |

The **[projected field](../projected/README.md)** has a different start. It uses measured NT slopes at 8 µs and forecasts **only to 10 µs**. Fine errors are .47%, .59%, .08%, 17.1%, 791% and 96.2%, respectively. The 791% is a reversal against a tiny early electron heat flux, not a developed-transport estimate. Keeping the starting Tₑ profile unchanged gives .39%, better than the solver. Projection did not recover the radial instability.

### Same two shapes, later times

Only the Deep XL MSE shaping pilot supplies these matched neural references here. Compare cold-start forecasts with each case’s final 100 Gkeyll frames. NT and PT end at different ages. No gyrofluid curve spans either window.

| Training case and reference interval | nₑ | Tₑ | Tᵢ | Γ | Qₑ | Qᵢ |
|---|---:|---:|---:|---:|---:|---:|
| NT · 1,120–1,318 µs | 5.6% | 42.8% | 26.8% | 30.2% | 58.5% | 67.8% |
| PT · 870–1,068 µs | 9.7% | 32.8% | 36.1% | 27.9% | 32.4% | 54.8% |

These are training coordinates, not validation. In the linked atlas choose **Matched time**, κ = 1.7, δ = −.60 or +.60 and 1 MW. Do not compare the fixed 2 ms layer with an earlier archive window.

## Neural references · 16 validation simulations

Different fits lead on different criteria in the [30-fit comparison](https://github.com/spolu/tokamak/blob/e1d67e957ea044de04880eeecbd04ecca723ed57/results/E5/scorecard/README.md). Six-block XXL MSE has the lowest cold edge and separatrix scores among fits covering those sites in all 16 cases. Six-block XXL relative L2 alone passes the warm physics screen. Twelve-block Deep XXL relative L2 leads short forecasts. The site scores are not radial L1. The table below recalculates **median per-case radial L1** for the same six profiles.

| Forecast · final 100 frames | Complete | nₑ | Tₑ | Tᵢ | Γ | Qₑ | Qᵢ |
|---|---:|---:|---:|---:|---:|---:|---:|
| XXL MSE · cold | 16/16 | 7.4% | 24.2% | 15.8% | 19.4% | 25.4% | 77.6% |
| Deep XXL relative L2 · cold | 15/16 | 7.6–8.5% | 9.9–11.9% | 15.4–22.2% | 17.9–19.4% | 27.8–29.8% | 81.5–83.2% |
| XXL relative L2 · warm | 16/16 | 2.7% | 4.0% | 2.3% | 13.9% | 16.1% | 40.3% |
| Deep XXL relative L2 · warm | 16/16 | 2.7% | 2.3% | 1.4% | 12.5% | 13.1% | 30.3% |

Warm starts use four observed frames for XXL and Deep XXL, eight for Deep XL, then 100 predictions without resets. A cold start uses frame zero and null history. None of the 30 fits passed the full cold grid threshold on any of the 16 cases. Deep XXL passed only 3/16 warm stability checks despite its low median errors. Even XXL MSE, with 16 complete cold profiles, got the wrong sign for the mean separatrix Tᵢ response to 0.1 → 1 MW (−2.17 eV vs +59.35 eV in Gkeyll). No transfer to new shapes or powers follows from these results.

## Reproduction

Read-only comparison of earlier runs, no new model evaluations, solver steps or fit selection. [Reducer](../../../../e1/gyrofluid/comparison.py) · [Tests](../../../../e1/tests/test_gyrofluid_comparison.py) · [Offline viewer template](view.html) · [Error plot](plot.py).

- Use the E0 [midplane stencil](../../../../e1/freerun/radial.py) on each trajectory’s own potential. Radius −3.50 to +7.50 cm relative to the separatrix; z index 8. Γ is the turbulent electron E×B covariance. Qₑ and Qᵢ are signed conductive heat fluxes including species grad-B drift, not total energy. Center jointly over y and all frames of each window. No interpolation, floors or omitted tails.
- For each quantity, sum absolute model minus reference differences and divide by the sum of absolute reference values. A nonpositive species density anywhere in a radius-window blocks it, with no full-profile score unless all 34 radii are usable. Fractions in the CSVs, percentages here. Missing validation scores bound the median by placing them first at zero, then at infinity. Bounds are not confidence intervals. No errors are assigned to unsupported cells in the viewer.
- Fine cold curves use the original-revision replay for the first interval, then verified E0 at each archived clock, matching the [node scores](../node/errors.csv). The measured contrast uses native replay frames 4–5, matching the [projection scores](../projected/errors.csv). Holding the corresponding starting Gkeyll profile is an offline baseline. The plot adds the published coarse-step errors at frame 16.
- From the repository root with the E1 environment and the private archives mounted, run:

```sh
PYTHONPATH=e1:. python -B -m gyrofluid.comparison \
  "$PRIVATE" "$PROJECTED_JOB" "$NODE_JOB" "$SHAPING_RUN" "$PRIVATE/output" \
  "$XXL_MSE" "$XXL_RELATIVE" "$DEEP_XXL_RELATIVE" "$DEEP_XL_MSE"
python results/E10/gyrofluid/comparison/plot.py history.png
```

The jobs contain the original verified archives and extracted results. The fit roots contain a completed result ledger and local metric mirrors. The output must be a new private directory. Open its self-contained `index.html` locally. The viewer contains **83 comparisons**: 32 cold snapshots, one measured endpoint, two late training windows and three windows for each of 16 validation cases. Only the aggregate error tables, plot, code and empty template belong in Git.

Two builds matched byte for byte. Independent checks reproduced 1,566 error or gap entries, 288 published XXL MSE errors and 1,428 endpoint readings from full fluid states and Gkeyll fields. Browser checks covered 166 profile/difference views and seven widths.

Reference: Antoine C. D. Hoffmann and the Gkeyll team, [TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) and [paper](https://doi.org/10.1088/1741-4326/ae4eff).
