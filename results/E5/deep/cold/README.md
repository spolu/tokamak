# Deep XXL from frame zero

[**All graphs · 12-page PDF**](cold-start.pdf) · [Radial errors](statistics.png) · [All 16 runs](runs.png) · [Physical checks](validity.png) · [Three-model report](../report/TCV-XXL.pdf)

Deep XXL sustains outward turbulent particle flux at the separatrix in **15/16 final windows**. This misses two failures: ion heat transport can be wrong even when particle flux looks right, and **no full cold run passes the whole-grid physical checks**.

[![Three late histories: agreement, temperature drift and flux reversal](examples.png)](examples.png)

These examples compare the same model at κ = 1.2. Temperatures and signed flux ratios below refer to the final 200 µs at the outboard separatrix.

- **00050 · 1 MW, δ = +0.15.** Cold particle flux reaches 109% of Gkeyll. Ion temperature is 188 vs 180 eV. Across the radius, errors are 16.6% for particle flux and 5.0% for ion temperature.
- **00046 · 1 MW, δ = −0.15.** Particle flux reaches 111%, but ion temperature falls to 81 vs 167 eV. Radial particle flux error is 13.2%; ion heat flux error is 98.7%.
- **00047 · 5 MW, δ = −0.15.** Flux reaches 113% of Gkeyll at 800–998 µs, then reverses to −7.5% in the final window. The warm forecast gives 132%. Cold density–velocity correlation changes sign relative to Gkeyll (−0.134 vs +0.342). These measurements do not establish the cause.

## Across the validation panel

[![Median radial errors and bounds, warm and cold versus the preceding Gkeyll window](statistics.png)](statistics.png)

Median radial errors compare the sum of absolute differences over 34 cells to the sum of absolute Gkeyll values in each run, then weight the 16 runs equally. The preceding Gkeyll window measures variability, not an error floor. The ion heat error rises from **30.3% warm to 81.5–83.2% cold**. Particle flux error rises from **12.5% to 17.9–19.4%**.

Nonpositive midplane density blocks seven cells in the final cold window of 00047 (1, 10, 11, 28–31). The separatrix sample at cell 12 remains measurable. We bound each incomplete median by placing the missing error below or above all observed errors. We neither interpolate nor report a 15-run median.

[![All 16 final cold forecasts: separatrix flux, radial errors and physical validity](runs.png)](runs.png)

Cold starts use the initial Gkeyll frame, three null history slots, the actual geometry and prescribed controls. All 12,640 subsequent frames are predictions, with no reset. Warm starts instead use the last four observed frames immediately before the final 100 targets. Final ages vary from 1.116 to 2.114 ms. This comparison changes both initialization and rollout length. One checkpoint, one seed, validation only.

## Time histories and radial profiles

| Elongation κ | Triangularity δ | Runs · 0.1, 0.5, 1, 5 MW | From frame zero | Final 200 µs |
|---:|---:|---|---|---|
| 1.2 | −0.15 | 00044–00047 | [Histories](time-k12-neg.png) | [Profiles](profiles-k12-neg.png) |
| 1.2 | +0.15 | 00048–00051 | [Histories](time-k12-pos.png) | [Profiles](profiles-k12-pos.png) |
| 1.8 | −0.60 | 00224–00227 | [Histories](time-k18-neg.png) | [Profiles](profiles-k18-neg.png) |
| 1.8 | +0.60 | 00252–00255 | [Histories](time-k18-pos.png) | [Profiles](profiles-k18-pos.png) |

Time histories use paired, nonoverlapping bins of 20 frames (40 µs), retaining shorter last bins. The x-axis uses the nominal 2 µs cadence. The dotted solver revision marker is not a forecast reset. One nonpositive density sample blocks the entire temperature bin at that site. Density RMS and turbulent flux subtract each snapshot’s binormal means before time averaging. Radial profiles instead center jointly over binormal position and the full window. Do not average the plotted trace to reconstruct an endpoint flux.

## Physical checks

[![Invalid cell fractions relative to calibrated limits, first window, full run and final window](validity.png)](validity.png)

Over the complete trajectory, every cold run exceeds the calibrated fraction of nonpositive parallel **and** perpendicular electron temperatures. Six also exceed the electron density limit. Four final windows pass: 00224–00227. Each heatmap cell divides that field’s invalid cell-time count by the number of grid samples and the corresponding [calibrated limit](../physics/violations.csv). The first 200 µs are diagnostic, not a separate eligibility test. The heatmap compares forecasts to fixed thresholds, not to the contemporaneous Gkeyll violation rate.

## Reproduce

From this directory, `uv run --no-project build.py --dest OUT` renders all 12 PNGs and the PDF. [Plots](build.py) · [Aggregation and checks](tables.py) · [Time bins](traces.csv) · [Radial inputs](../report/profiles.csv) · [Endpoint checks](../physics/README.md) · [Tests](../../../../e1/tests/test_deep_cold.py)

To regenerate the time bins, run `python -m results.E5.deep.cold.extract --source CAMPAIGN --dest OUT` in the E1 environment with the repository root on the Python path. [Extraction](extract.py) verifies the completed Deep XXL ledger, checkpoint, validation identities, clocks and grid counts. It only reads saved diagnostics. No new training, inference, solver run or test access.

Data: A. C. D. Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial discussion material. Publication requires approval and co-authorship with Antoine C. D. Hoffmann.
