# E5 · Training progress

**23 December 2026 · First full validation at 200k targets (50k AdamW updates).** The shorter XL schedule has the lowest error on all three measures at this checkpoint. The three jobs are still training. No endpoint or physical-fidelity results yet.

[Aggregate CSV](progress.csv) · [Plot](progress.png) · [Launch checks](launch.md) · [Plan](PLAN.md)

| Schedule | Reset +2 µs | Four-step mean | +8 µs | Runs beating XL 1.6M on each measure |
|---|---:|---:|---:|---:|
| XL 1.6M | **0.009832** | **0.036802** | **0.069987** | Reference |
| XL 3.2M | 0.010280 | 0.038635 | 0.072648 | 1 / 5 / 6 of 16 |
| XXL 1.6M | 0.010080 | 0.041558 | 0.080662 | 6 / 1 / 1 of 16 |

All three beat reset persistence (0.160778) in each validation run and on each field averaged over runs. XL 1.6M reduces reset error by **93.9%**. At the same sample count, XXL is 2.5% higher on reset but 15.3% higher at +8 µs. The **240k monitor** reverses the order on all three measures: XXL beats XL 1.6M on reset in 13/16 runs and at +8 µs in 12/16. It samples only 256 origins per metric and cannot replace full validation. Check whether the reversal holds at 400k.

![Validation errors by training exposure, with full checks marked by dots](progress.png)

Each full score uses 12,144 reset and 12,096 four-step origins. Compute MSE over cells and origins within each simulation, then weight all 16 runs and nine fields equally. The last column counts strictly lower run-level error at matched exposure. The four-step forecast receives no new observations between leads.

The checkpoint represents 12.5% of each shorter schedule but only 6.25% of the longer XL schedule. Learning rates differ. These comparisons do not yet answer whether longer training or more capacity helps at the endpoint.

[Rebuild](progress.py) from `e1/` with `PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E5.progress`. Supply `--source PRIVATE_DIR` to recompute the CSV from verified per-run reports. Step zero is in the CSV, not the plot.
