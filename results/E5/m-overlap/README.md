# E5 · Overlap and moment realizability

[Plan](PLAN.md) · [M patch controls](../m-patch/README.md) · [Training and validation](train-valid.png) · [Validation by exposure and compute](progress.png) · [Scores](progress.csv) · [Paired changes](matched.csv)

## 31 December · First full validation at 50,000 updates

**E has the lowest MSE at all three horizons so far.** At 400,000 targets, overlap alone (C vs A) cut reset MSE 10.1% and fourth-step MSE 4.3%. Adding the realizability penalty (E vs C) cut those errors another 0.6% and 5.3%. E beat A at +8 µs in 12/16 simulations, with 9.3% lower mean error and 18% more optimizer GPU-hours. Neither fit has reached terminal physics. No result for D or FCN3-style: the second host could not start.

| Fit | Train monitor | Full validation reset | Full four-step mean | Full +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| A · 222 | .010661 | .010486 | .035801 | .066506 | 3.100 |
| B · 122 | .010169 | .009891 | .036002 | .066718 | 3.641 |
| C · O222 | .009561 | .009425 | .033576 | .063666 | 3.637 |
| E · O222 + realizability | .009578 | .009369 | .032306 | .060317 | 3.659 |

Full validation uses 12,144 reset and 12,096 four-step origins. C beat A on reset in 16/16 simulations and on the fourth step in 11/16. E beat C in 10/16 on both. All errors are standardized MSE without the training penalty. Fixed monitors use 3,520 training or 256 validation origins. Historical A and B curves extend to 400,000 updates. One seed per fit.

**Preflight.** Concurrent four-rank probes passed numerical checks and exact restart. C/E measured 125.4/122.3 training targets/s and 620.0/616.9 evaluation predictions/s. Peak allocated memory: 2.80 GiB per GPU. Relative loss differences vs FP32 were 0.0204%/0.0222%, gradient cosines both above .99998. These rates are probes, not end-to-end throughput.

## Terminal site errors

[Six terminal scores](site-errors.md) · [One row per fit](site-summary.csv) · [Means and counts](site-errors.csv) · [Per-run scores and gaps](site-errors-by-run.csv) · [Reducer](../site_errors.py)

**Controls A and B only so far.** Report all three diagnostics for each verified terminal replay. Edge Error (`edge_site_error`, x5), Separatrix Error (`separatrix_site_error`, x12) and SOL Error (`sol_site_error`, x26) use the same definition at three outboard midplane cells. For each run, take the absolute model minus Gkeyll difference in each of nₑ, Tₑ, Tᵢ, turbulent Γ, conductive Qₑ and Qᵢ. Divide each difference by the mean absolute Gkeyll value for that quantity, site and window across **all 16** validation runs. Average the six terms, then average the resulting errors equally across usable runs. Dimensionless, not a percentage. A genuine zero or reversed flux is a measurement.

Report separately for cold frames 400–499, cold final 100 and warm final 100. A stopped window or any nonpositive species density among its 100 × 24 samples at the site means missing, never zero. Keep the reason, the usable count and a second mean restricted to the same runs across the reported models at each site and window. The validation MSE column always covers all 16 runs at the replayed checkpoint. These are descriptive statistics, not changes to training, selection or the whole-grid screen.

Run `compare.py CONTROLS CE DF OUT --physics m222 m122 mo-c mo-e` with the verified evidence directories and adjacent per-fit ledgers once both new replays finish. Name only completed fits, always including both controls. No extra inference.

[Forecast reducer](compare.py) · [Training source](https://github.com/spolu/tokamak/commit/9dbfc75dbf7cc9697e34e4eef817cf92fc4a90f5)
