# E5 · Training progress

**23 December 2026 · Full validation at 400k targets (100k AdamW updates).** XXL now leads on all three validation metrics. It beats the matched XL schedule on reset in **all 16 runs**. All three fits remain in progress. No terminal physics results yet.

[Aggregate CSV](progress.csv) · [Plot](progress.png) · [Against XL 400k and 1M](#against-the-original-xl-schedules) · [Launch checks](launch.md) · [Plan](PLAN.md)

**480k fixed monitor:** XXL leads E5 on reset (0.006603) and narrowly on +8 µs (0.043308 vs 0.043866 for XL 1.6M). This samples 256 origins per metric, not the full panel.

## Full validation · 400k targets

| Schedule | Reset +2 µs | Four-step mean | +8 µs | Runs beating XL 1.6M on each measure |
|---|---:|---:|---:|---:|
| XL 1.6M | 0.007104 | 0.027334 | 0.053215 | Reference |
| XL 3.2M | 0.007806 | 0.030267 | 0.057672 | 0 / 3 / 4 of 16 |
| XXL 1.6M | **0.006756** | **0.025917** | **0.050475** | 16 / 12 / 11 of 16 |

At matched exposure, XXL lowers reset error **4.9%**, four-step mean **5.2%** and +8 µs error **5.1%** versus XL 1.6M. Its +8 µs error fell 37.4% since 200k, versus 24.0% for XL 1.6M. XXL used 6.99 training GPU-hours versus 3.59 for XL 1.6M, excluding evaluation and publication.

This is 25% of both short schedules but only 12.5% of the long XL schedule. Their learning rates differ. The next full check is at 600k targets.

## Full validation · 200k targets

| Schedule | Reset +2 µs | Four-step mean | +8 µs | Runs beating XL 1.6M on each measure |
|---|---:|---:|---:|---:|
| XL 1.6M | **0.009832** | **0.036802** | **0.069987** | Reference |
| XL 3.2M | 0.010280 | 0.038635 | 0.072648 | 1 / 5 / 6 of 16 |
| XXL 1.6M | 0.010080 | 0.041558 | 0.080662 | 6 / 1 / 1 of 16 |

All three beat reset persistence (0.160778) in each validation run and on each field averaged over runs. XL 1.6M reduces reset error by **93.9%**. At the same sample count, XXL is 2.5% higher on reset but 15.3% higher at +8 µs.

![Validation errors by training exposure, with full checks marked by dots](progress.png)

Each full score uses 12,144 reset and 12,096 four-step origins. Compute MSE over cells and origins within each simulation, then weight all 16 runs and nine fields equally. The last column counts strictly lower run-level error at matched exposure. The four-step forecast receives no new observations between leads.

Lines use fixed monitors with only 256 origins per metric; dots use full validation. Only full reset scores enter checkpoint selection. These interim comparisons do not yet answer whether longer training or more capacity helps at the endpoint.

## Against the original XL schedules

![E5 compared with the original XL 400k and 1M runs on the same error scale](vs-xl.png)

At **400k sampled targets** (100k optimizer updates), E5 XXL beats the original XL 1M run at the same point by **3.8% on reset, 7.7% on four-step mean and 10.2% at +8 µs**. The original XL 400k endpoint still beats all four longer schedules at that exposure.

| Full validation at 400k targets · train32 scale | Reset | Four-step mean | +8 µs |
|---|---:|---:|---:|
| Original XL 400k · final | **0.005610** | **0.016454** | **0.029816** |
| Original XL 1M · interim | 0.007020 | 0.028075 | 0.056173 |
| E5 XL 1.6M | 0.007103 | 0.027327 | 0.053201 |
| E5 XL 3.2M | 0.007805 | 0.030258 | 0.057653 |
| E5 XXL 1.6M | 0.006755 | 0.025909 | 0.050458 |

The lead is not settled: at the **480k monitor**, original XL 1M has lower reset and +8 µs error than E5 XXL (0.006302 vs 0.006601 and 0.039450 vs 0.043301). Do not compare these monitor values to full scores. The dashed lines use 10k-target intervals; E5 uses 40k. The plot starts at 40k and never extrapolates.

**Common units.** We checked identical validation exports, nine fields, history, target support and run weighting. The [original XL 400k](../E2d/double/README.md) and [XL 1M](../E2d/big/README.md) trained on 32 runs. Their scores stay in their published units. For this plot only, multiply each E5 run’s field MSE by `(σ220 / σ32)²` for that field before averaging. Mean shifts cancel in prediction minus truth. This changes neither the predictions nor official E5 scores above. Data diversity, startup coverage and learning-rate schedules differ; this comparison does not isolate a data-size effect.

[Common-scale CSV](vs-xl.csv) · [Comparison code](versus.py). To redraw from the CSV, substitute `results.E5.versus` in the command below. To regenerate the comparison CSV, pass `--source E5_DIR XL400_DIR XL1M_DIR` with the verified evidence directories.

[Rebuild](progress.py) from `e1/` with `PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E5.progress`. Supply `--source PRIVATE_DIR` to recompute the CSV from verified per-run reports. Step zero is in the CSV, not the plot.
