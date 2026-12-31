# E5 · Overlap and moment realizability

[Plan](PLAN.md) · [M patch controls](../m-patch/README.md) · [Training and validation](train-valid.png) · [Validation by exposure and compute](progress.png) · [Scores](progress.csv) · [Paired changes](matched.csv)

## 31 December · Fixed monitor at 20,000 updates

**C and E are training.** At 160,000 targets, C lowered reset MSE by 9.9% vs A, but its fourth-step error was 6.0% higher. At 10,000 updates C had beaten A on both metrics. Adding the realizability penalty (E vs C) raised reset MSE by 0.8% and lowered fourth-step MSE by 4.0% at 20,000 updates. These are small fixed monitors, not full scans or tests of physical admissibility. No result for D or FCN3-style: the second host could not start.

| Fit | Training reset | Validation reset | Four-step mean | +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| A · 222 | .017360 | .016964 | .047495 | .080915 | 1.226 |
| B · 122 | .015809 | .015420 | .045027 | .077755 | 1.449 |
| C · O222 | .015678 | .015280 | .047878 | .085745 | 1.448 |
| E · O222 + realizability | .015828 | .015400 | .046972 | .082320 | 1.459 |

All columns compare the same 20,000 updates. C beat A on reset in 16/16 simulations and on the fourth step in 9/16. E beat C in 6/16 and 8/16 respectively. All reported errors are standardized MSE without the training penalty. Monitors use 16 fixed origins per simulation: 3,520 training and 256 validation. Full validation starts at 50,000 updates. Historical A and B curves extend to 400,000. One seed per fit.

**Preflight.** Concurrent four-rank probes passed numerical checks and exact restart. C/E measured 125.4/122.3 training targets/s and 620.0/616.9 evaluation predictions/s. Peak allocated memory: 2.80 GiB per GPU. Relative loss differences vs FP32 were 0.0204%/0.0222%, gradient cosines both above .99998. These rates are probes, not end-to-end throughput.

## Terminal site errors

[Site report](site-errors.md) · [Means and counts](site-errors.csv) · [Per-run scores and gaps](site-errors-by-run.csv) · [Reducer](sites.py)

**Controls A and B only so far.** Report all three diagnostics for each verified terminal replay. Edge Error (`edge_site_error`, x5), Separatrix Error (`separatrix_site_error`, x12) and SOL Error (`sol_site_error`, x26) use the same definition at three outboard midplane cells. For each run, take the absolute model minus Gkeyll difference in each of nₑ, Tₑ, Tᵢ, turbulent Γ, conductive Qₑ and Qᵢ. Divide each difference by the mean absolute Gkeyll value for that quantity, site and window across **all 16** validation runs. Average the six terms, then average the resulting errors equally across usable runs. Dimensionless, not a percentage. A genuine zero or reversed flux is a measurement.

Report separately for cold frames 400–499, cold final 100 and warm final 100. A stopped window or any nonpositive species density among its 100 × 24 samples at the site means missing, never zero. Keep the reason, the usable count and a second mean restricted to the same runs across the reported models at each site and window. The validation MSE column always covers all 16 runs at the replayed checkpoint. These are descriptive statistics, not changes to training, selection or the whole-grid screen.

Run `compare.py CONTROLS CE DF OUT --physics m222 m122 mo-c mo-e` with the verified evidence directories and adjacent per-fit ledgers once both new replays finish. Name only completed fits, always including both controls. No extra inference.

[Forecast reducer](compare.py) · [Training source](https://github.com/spolu/tokamak/commit/9dbfc75dbf7cc9697e34e4eef817cf92fc4a90f5)
