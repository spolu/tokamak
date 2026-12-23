# E5 · Training progress

**23 December 2026 · 280k targets (70k AdamW updates).** XXL has the lowest monitored reset error. XL 1.6M has the lowest monitored four-step mean and +8 µs error. All three are still training. No endpoint or physical-fidelity results yet.

[Aggregate CSV](progress.csv) · [Plot](progress.png) · [Launch checks](launch.md) · [Plan](PLAN.md)

## Fixed monitor · 280k targets

| Schedule | Reset +2 µs | Four-step mean | +8 µs |
|---|---:|---:|---:|
| XL 1.6M | 0.009369 | **0.031535** | **0.059288** |
| XL 3.2M | 0.009526 | 0.033708 | 0.063963 |
| XXL 1.6M | **0.009180** | 0.035745 | 0.069926 |

XXL beats XL 1.6M on reset in 11/16 runs, but at +8 µs in only 2/16. From 240k to 280k, XXL’s reset error barely changed (−0.1%), while its +8 µs error rose 15.7%. XL 1.6M’s +8 µs error fell 6.4%. These monitors use only 256 origins per metric. The next full check is at 400k.

## Full validation · 200k targets

| Schedule | Reset +2 µs | Four-step mean | +8 µs | Runs beating XL 1.6M on each measure |
|---|---:|---:|---:|---:|
| XL 1.6M | **0.009832** | **0.036802** | **0.069987** | Reference |
| XL 3.2M | 0.010280 | 0.038635 | 0.072648 | 1 / 5 / 6 of 16 |
| XXL 1.6M | 0.010080 | 0.041558 | 0.080662 | 6 / 1 / 1 of 16 |

All three beat reset persistence (0.160778) in each validation run and on each field averaged over runs. XL 1.6M reduces reset error by **93.9%**. At the same sample count, XXL is 2.5% higher on reset but 15.3% higher at +8 µs.

![Validation errors by training exposure, with full checks marked by dots](progress.png)

Each full score uses 12,144 reset and 12,096 four-step origins. Compute MSE over cells and origins within each simulation, then weight all 16 runs and nine fields equally. The last column counts strictly lower run-level error at matched exposure. The four-step forecast receives no new observations between leads.

The checkpoint represents 12.5% of each shorter schedule but only 6.25% of the longer XL schedule. Learning rates differ. These comparisons do not yet answer whether longer training or more capacity helps at the endpoint.

[Rebuild](progress.py) from `e1/` with `PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E5.progress`. Supply `--source PRIVATE_DIR` to recompute the CSV from verified per-run reports. Step zero is in the CSV, not the plot.
