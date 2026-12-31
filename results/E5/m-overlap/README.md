# E5 · Overlap and moment realizability

[Plan](PLAN.md) · [M patch controls](../m-patch/README.md) · [Training and validation](train-valid.png) · [Validation by exposure and compute](progress.png) · [Scores](progress.csv) · [Paired changes](matched.csv)

## 31 December · Full validation at 100,000 updates

**C leads on reset; B leads on four-step and +8 µs MSE.** C used virtually the same optimizer time as B. It lowered reset MSE 1.1% versus B but raised +8 µs MSE 7.1%. Against A, C lowered reset and +8 µs MSE 11.9% and 8.9%. Adding the realizability penalty to C raised +8 µs MSE 7.4% at this checkpoint, reversing its advantage at 50k. Physical validity is still unmeasured for C and E. No scores yet for D or FCN3-style.

| Fit | Train monitor | Full validation reset | Full four-step mean | Full +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| A · 222 | .008171 | .008101 | .032358 | .065790 | 6.265 |
| B · 122 | .007371 | .007213 | .028251 | .055973 | 7.308 |
| C · O222 | .007244 | .007134 | .029129 | .059943 | 7.309 |
| E · O222 + realizability | .007337 | .007233 | .031016 | .064353 | 7.339 |

At 800,000 targets C beat A on reset in 16/16 simulations and on the fourth step in 12/16. C beat B in 12/16 and 4/16 respectively. These are matched comparisons at equal exposure, not at equal wall time.

## Fixed monitor at 90,000 updates

**C leads this monitor.** At 720,000 targets, C beat both controls on all three forecast metrics in all 16 simulations. Against B, at the same optimizer cost, C reduced reset MSE 6.1% and fourth-step MSE 26.0%. E's fourth-step MSE was 11.8% higher than C's, but 14.4% below A's. The ranking has changed since the first full scan. Fourth-step error fluctuates: C went from .0811 at 80k to .0471 at 90k on the same 256 validation origins. Neither fit has terminal physics yet.

| Fit | Train reset | Validation reset | Four-step mean | +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| A · 222 | .009059 | .009187 | .032439 | .061511 | 5.632 |
| B · 122 | .008348 | .008434 | .032592 | .063672 | 6.575 |
| C · O222 | .007778 | .007919 | .025565 | .047135 | 6.574 |
| E · O222 + realizability | .007931 | .008058 | .027734 | .052683 | 6.604 |

## First full validation at 50,000 updates

**E had the lowest MSE at all three horizons in this scan.** At 400,000 targets, overlap alone (C vs A) cut reset MSE 10.1% and fourth-step MSE 4.3%. Adding the realizability penalty (E vs C) cut those errors another 0.6% and 5.3%. E beat A at +8 µs in 12/16 simulations, with 9.3% lower mean error and 18% more optimizer GPU-hours. Neither fit had reached terminal physics.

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
