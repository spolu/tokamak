# TCV edge transport and shaping with three XXL neural forecasts

[**Read the six-page PDF**](TCV-XXL.pdf) · [Training and forecasts](../README.md) · [Endpoint physics](../physics/README.md)

A single comparison of **XXL MSE**, **XXL relative L2** (both six blocks, batch four, 1.6M targets) and **Deep XXL** (12 blocks, batch eight, relative L2, 3.2M targets) against the archived Gkeyll simulations. All models use their final checkpoint at 400k updates. One seed, 16 validation simulations, no sealed tests. The six-block fits differ in loss and GPU layout. The deep comparison does not isolate depth.

With warm starts, Deep XXL has the lowest median radial errors for turbulent particle flux (12.5%) and electron conductive heat (13.1%). Only six-block relative L2 passes the warm physical screen in all 16 runs. Only MSE keeps outward separatrix flux in every final cold window.

In Gkeyll, positive triangularity gives higher ion temperature in all 24 paired site comparisons and lower particle flux in 18. Deep XXL matches 20 flux contrast signs, including all eight at the separatrix. Its median absolute contrast error still exceeds the zero-change baseline (0.925 vs 0.763 × 10²⁰ m⁻² s⁻¹). Six-block relative L2 scores 0.729.

1. Radial medians and the forecast, compute and stability trade-offs.
2. Mean profiles, per-run correlations and relative errors, ion-temperature dip.
3. Figure 11 analogue at 1 MW: density and potential RMS, density skewness and turbulent particle flux.
4. Transport skewness, density–velocity correlation, electron and ion heat, amplitude and correlation factors.
5. Positive minus negative triangularity at fixed power, elongation and triangularity magnitude. The zero, four-input and preceding Gkeyll window baselines use the same targets.
6. Warm versus cold transport at all powers, pattern memory and physical limits.

## Data

[Radial profiles](profiles.csv) · [Signed contrasts](shaping.csv) · [Heat factors](heat.csv) · [Pattern correlations](memory.csv)

- Rows cover the 34 interior radial cells at the outboard midplane. Figures 2–5 show all four 1 MW cases. In the CSVs, density uses m⁻³, temperatures eV, particle flux m⁻² s⁻¹ and conductive heat W m⁻². RMS ratios are fractions, not percentages. The spatial coordinate is the simulation coordinate relative to the separatrix. Cells 5, 12 and 26 define the edge, separatrix and SOL samples.
- `gkeyll` is the final 100 frames. `earlier` is the preceding 100. `input` uses the last four observations before the target. Model columns without a prefix are warm free runs. `cold_` uses the same final timestamps after uninterrupted feedback from frame zero. No cold density failures are interpolated: blank estimates at cells 1, 10, 11, 28–31 of Deep XXL run `00047`, and 1–3 of relative L2 run `00255`. The three comparison sites remain available.
- In Figures 2–4, bands show ±1 delete-one-block jackknife SE from five 40 µs blocks. `_short` indicates insufficient sampling; its band is omitted. `_drift` does not remove a value. Positive-minus-negative contrasts pair runs at the same settings, not the same absolute ages. A resolved difference has matching signs in both Gkeyll windows, available SEs and magnitude above twice the quadrature SE. The four-frame baseline contains much of the observed shape difference already.
- The [earlier study](../../../E3/report/README.md) supplies the Gkeyll heat factors and kinetic restart control. Only the 0.5 MW low-κ restart matches the new warm origin. No earlier neural prediction enters these scores.

## Rebuild

From this directory, `uv run --no-project build.py` reproduces the PDF and contrast CSV from aggregate tables, including the repository's [radial checks](../physics/radial-summary.csv) and [separatrix checks](../physics/separatrix.csv). Pass `--dest OUT` for a separate output folder. [Figure code](build.py) · [Typesetting](note.typ).

To regenerate the aggregates from previously verified evidence, run `python -m results.E5.deep.report.extract --source MSE RELATIVE DEEP --receipts RECEIPTS --dest OUT` in the E1 environment with the repository root on the Python path. The three arguments identify the completed campaign directories, in that order. [Extraction](extract.py) checks terminal manifests, clocks, Gkeyll targets and saved warm fields. It performs no inference. Large fields and checkpoints remain private.

Data: A. C. D. Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial discussion draft. Publication requires approval and co-authorship with Antoine C. D. Hoffmann.
