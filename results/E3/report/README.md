# A neural forecast captures the radial structure of TCV edge transport

[**Read the eight-page PDF**](FAFT-TCV.pdf) · [Figure 2 follow-up: the ion-temperature hole](../hole/README.md) · Scientific discussion drafts for review, not for publication.

FAFT learned to predict the next 2 µs of Gkeyll fields, without a transport objective. Over 200 µs, median radial profile correlations reached **0.960 for turbulent particle flux** and **0.957 for electron conductive heat flux**. At the separatrix, the corresponding fluxes were 23% and 29% low. Pages 4–5 separate the contributions from fluctuation amplitudes and correlations.

These are warm-start continuations on 16 validation simulations. The profile comparisons are exploratory, not model-selection criteria. For each run, compare the two 34-cell profiles by Pearson correlation and by the sum of absolute differences divided by the sum of absolute target values. Then take the median across runs. Figure 1 instead shows the median and interquartile range across runs at each radius.

## Rebuild

From this directory, `uv run --no-project build.py` renders the vector figures and compiles [note.typ](note.typ). The script uses only the aggregate [radial profiles](../fig11.md), [heat factors](heat.csv), [shape contrasts](../shaping.md) and [restart comparisons](../restart-correlations.md). It checks panel coverage, the two flux factorizations and headline values. No model or simulation data are needed.

To regenerate `heat.csv` from the existing verified trajectories, use the same private input layout as [the radial analysis](../fig11.md#data-and-reproduction). From `e1/`:

```sh
PYTHONPATH=.. uv run --locked python -m results.E3.report.heat RECEIPTS PREDICTIONS EVIDENCE
```

[Hoffmann et al., TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use only. Arrange approval and co-authorship with Antoine C. D. Hoffmann before publication.
