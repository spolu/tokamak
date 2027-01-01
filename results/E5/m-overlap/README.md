# E5 · Overlap and moment realizability

**[A, C, D and E (PDF)](TCV-ACDE.pdf)** · [A–E with 122 control (PDF)](TCV-ABCDE.pdf) · [Plan](PLAN.md) · [M patch controls](../m-patch/README.md) · [Training and validation](train-valid.png) · [Validation by exposure and compute](progress.png) · [Scores](progress.csv) · [Paired changes](matched.csv) · [Loss × overlap](interaction.csv)

## 31 December · All four experiments complete

**The penalty improved warm physical validity on both architectures but increased cold Separatrix Error on both.** On 222, D raised warm grid passes from 0 to 5/16 and warm particle flux matches from 8 to 13/16. On overlap, E raised warm grid passes from 0 to 10/16 but overpredicted cold electron temperature in all 15 measurable separatrix windows. No fit passed the cold grid limits. FCN3-style produced no complete radial profiles.

[Physics report](physics/README.md) · [Six site errors](site-errors.md) · [Matched pairs and contributions](physics/site-pairs.csv) · [All 24 completed fits](../scorecard/README.md)

[![Warm feedback, radial coverage and signed particle flux](physics/physics.png)](physics/README.md)

## Forecasts

**B (122) narrowly beats C (overlap) on all three final forecast means.** C beat B at +8 µs at 250k, 300k and 350k, but not at 400k. C still beats A (222) by 9.4% at +8 µs. The realizability penalty lowered that error by 1.9% on 222 but raised it by 4.1% on overlap. The absolute difference of those effects, (E−C)−(D−A), was +.001616 MSE. One seed per fit.

### Full validation at 400,000 updates · 3.2M targets

| Fit | Train monitor | Full validation reset | Full four-step mean | Full +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| A · 222 | .004747 | .004926 | .015373 | .028712 | 25.091 |
| B · 122 | .004149 | .004306 | .013618 | .025647 | 29.487 |
| C · O222 | .004167 | .004336 | .013746 | .026016 | 29.221 |
| D · 222 + realizability | .004743 | .004931 | .015204 | .028172 | 25.631 |
| E · O222 + realizability | .004178 | .004353 | .014138 | .027092 | 29.457 |
| FCN3-style | .011300 | .011266 | .030216 | .053755 | 25.882 |

A–E had their lowest full reset MSE at 400k. FCN3-style peaked in accuracy at 300k (.007578 reset); its terminal reset MSE was 48.7% higher. All physics uses the actual 400k checkpoint. Full training reset MSE over 173,963 origins: A .004749, B .004151, C .004175, D .004752, E .004186, FCN3-style .011313. The table uses the smaller training monitor for comparison with earlier checkpoints.

The four new fits used 110.19 optimizer H100-hours for 1.6M updates and 12.8M sampled targets. They produced 56,960 autonomous predictions in 128 uninterrupted trajectories. All artifacts verified; both workers and their watchdogs retired.

- **C vs A:** 12.0% lower reset MSE (16/16 wins), 10.6% lower four-step mean (15/16), 9.4% lower fourth-step MSE (15/16). C used 16.5% more optimizer time. At +8 µs all nine fields improved on average.
- **C vs B:** C used 0.9% less optimizer time but had 0.7% higher reset MSE (2/16 wins), 0.9% higher four-step mean (6/16) and 1.4% higher +8 µs MSE (8/16). One seed; no clear fourth-step advantage for either model across runs.
- **D vs A:** reset MSE rose 0.11% (6/16 wins), while the four-step mean fell 1.1% and +8 µs MSE fell 1.9% (11/16 each).
- **E vs C:** E had 0.4% higher reset MSE (0/16 wins) and 4.1% higher +8 µs MSE (4/16). With the penalty held fixed, E beat D by 11.7% on reset (16/16) and 3.8% at +8 µs (13/16).
- **FCN3-style vs A:** 129% higher reset MSE and 87% higher +8 µs MSE. It lost to A and C in all 16 runs on all three metrics. The pre-spike 300k checkpoint did not receive a physics replay.

### FCN3-style training instability after 300k

FCN3-style's mean training loss rose from .00926 in updates 326,001–326,500 to .08264 in the next 500. The reduced gradient norm reached 77.63 at update 326,544 and 296.35 at 326,567. The other five fits stayed below .066 throughout those 500 updates on the same ordered draws. The learning rate followed the planned cosine schedule. These observations locate the change, not its cause.

The fixed validation monitor confirms broad degradation, not just one hard batch: from 320k to 330k, reset MSE rose from .00952 to .05878 and fourth-step MSE from .04134 to .09171. All nine fields worsened in all 16 validation simulations. The electron parallel first moment accounted for 86% of the reset increase and 65% of the fourth-step increase. Training monitor reset MSE rose on all 220 runs. At 340k the validation reset was still .05811 and fourth-step MSE reached .10213. These are fixed monitors, not full scans. No restart or change to the stopping rule.

**Partial recovery at 370k.** On the same fixed origins, FCN3-style reset MSE fell to .01077 and fourth-step MSE to .04844. Both improved in all 16 simulations since 340k but remained worse in all 16 than at 300k, by 39% and 38% on average. D's fourth-step monitor fell to .02799, 18.0% below A (16/16 wins). That margin narrowed to 1.9% in the final full scan.

### Full validation at 350,000 updates · 2.8M targets

At 350k, overlap without the penalty gave the lowest +8 µs MSE, beating both controls on that metric for the third consecutive full scan. B still had the lowest one-step error.

| Fit | Train monitor | Full validation reset | Full four-step mean | Full +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| A · 222 | .004922 | .005105 | .018105 | .035750 | 21.942 |
| B · 122 | .004287 | .004461 | .015687 | .030778 | 25.789 |
| C · O222 | .004338 | .004506 | .014784 | .028125 | 25.570 |
| D · 222 + realizability | .004922 | .005107 | .018310 | .036299 | 22.427 |
| E · O222 + realizability | .004338 | .004516 | .015127 | .029007 | 25.764 |
| FCN3-style | .012015 | .011959 | .035649 | .067138 | 22.614 |

- **D vs A:** nearly identical reset MSE (+0.03%). D had 1.5% higher +8 µs MSE (5/16 wins). From 300k to 350k, D improved reset MSE in all 16 simulations but worsened +8 µs MSE in all 16. With the penalty held fixed, E beat D by 20.1% at +8 µs (16/16).
- **FCN3-style vs A:** after the loss spike, FCN3-style trailed A by 134% on reset and 88% at +8 µs, losing on all three metrics in all 16 simulations.

- **C vs A:** C cut +8 µs MSE 21.3% (16/16 wins). All nine fields improved on average. The electron parallel first moment accounted for 85.6% of the net reduction.
- **C vs B:** at nearly equal optimizer cost, C cut four-step mean MSE 5.8% and +8 µs MSE 8.6% (14/16 wins each), but raised reset MSE 1.0% (2/16 wins).
- **E vs C:** E had 3.1% higher +8 µs MSE (3/16 wins). The penalty has not consistently improved forecasts. It targets moment validity, which requires the terminal replay.
- **Since 300k:** reset MSE fell for both C and E in all 16 simulations, but +8 µs MSE rose 2.9% and 6.8%, respectively. The wider margin over A partly reflects A's own increase in fourth-step error.

### Full validation at 300,000 updates · 2.4M targets

| Fit | Train monitor | Full validation reset | Full four-step mean | Full +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| A · 222 | .005149 | .005283 | .016472 | .030711 | 18.821 |
| B · 122 | .004532 | .004661 | .015095 | .028593 | 22.056 |
| C · O222 | .004543 | .004686 | .014609 | .027322 | 21.915 |
| D · 222 + realizability | .005162 | .005305 | .016321 | .030211 | 19.216 |
| E · O222 + realizability | .004549 | .004689 | .014607 | .027167 | 22.072 |
| FCN3-style | .007477 | .007578 | .019887 | .035119 | 19.373 |

E beat A and D in all 16 runs on all three metrics. At +8 µs E beat B by 5.0% (14/16) and C by 0.6% (11/16). D beat A by 1.6% (9/16). FCN3-style trailed A by 43.5% on reset and 14.4% at +8 µs, before the later loss spike.

### Full validation at 250,000 updates · 2M targets

| Fit | Train monitor | Full validation reset | Full four-step mean | Full +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| A · 222 | .005611 | .005735 | .020253 | .040043 | 15.689 |
| B · 122 | .004973 | .005070 | .019894 | .040506 | 18.333 |
| C · O222 | .004997 | .005113 | .017512 | .033945 | 18.265 |
| D · 222 + realizability | .005645 | .005767 | .020254 | .039869 | 16.017 |
| E · O222 + realizability | .004947 | .005058 | .017370 | .033746 | 18.388 |
| FCN3-style | .007800 | .007899 | .022221 | .040565 | 16.157 |

E had the lowest mean error on all three metrics. C beat A on all three in all 16 simulations.

- **D vs A:** the penalty changed mean +8 µs MSE by −0.4% (10/16 wins). Holding that penalty fixed, E beat D by 15.4% (15/16).
- **FCN3-style vs A:** 37.7% higher reset MSE (0/16 wins), 9.7% higher four-step mean (1/16) and 1.3% higher +8 µs MSE (7/16). The gap at +8 µs narrowed from 30.1% at 200k.

- **C vs A:** C cut reset MSE 10.8% and fourth-step MSE 15.2%, using 16.4% more optimizer GPU-hours. All nine fields had lower mean fourth-step error. The electron parallel first moment accounted for 92.8% of the net reduction. On the difficult 5 MW case `00255`, C now beat A (.04208 vs .05026), reversing the 200k result.
- **C vs B:** within 0.4% of the same optimizer time, C had 0.9% higher reset MSE but 16.2% lower fourth-step error (12/16 wins).
- **E vs C:** adding the penalty lowered reset MSE by 1.1% (15/16 wins) and fourth-step MSE by 0.6% (9/16). This does not establish that the predictions satisfy the moment constraints.

### Full validation at 200,000 updates · 1.6M targets

| Fit | Train monitor | Full validation reset | Full four-step mean | Full +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| A · 222 | .006219 | .006288 | .020567 | .038948 | 12.549 |
| B · 122 | .005563 | .005583 | .021071 | .041924 | 14.660 |
| C · O222 | .005512 | .005583 | .020048 | .039274 | 14.615 |
| D · 222 + realizability | .006211 | .006285 | .020367 | .038253 | 12.813 |
| E · O222 + realizability | .005513 | .005576 | .019778 | .038927 | 14.698 |
| FCN3-style | .008543 | .008565 | .026437 | .050662 | 12.919 |

- **D vs A:** D had the lowest mean +8 µs error, 1.8% below A (9/16 wins). Their reset means differed by less than 0.1%.
- **FCN3-style vs A:** 36.2% higher reset MSE and 30.1% higher +8 µs MSE. The electron parallel first moment accounted for 93.7% of the fourth-step deficit. Its [100k advantage](#full-validation-at-100000-updates) did not persist.

- **C vs B:** nearly identical reset error and optimizer cost. C cut +8 µs MSE by 6.3% (14/16 wins).
- **C vs A:** C cut reset MSE 11.2% (16/16), but its mean +8 µs MSE rose 0.8%. Both fourth-step losses came at κ = 1.8, δ = +0.60: `00254` (1 MW) and `00255` (5 MW). On `00255`, C scored .09877 vs A's .05677. That single gap exceeded C's summed gains on 14 runs. The electron parallel first moment accounted for 92% of the gap on `00255`.
- **E vs C:** E reduced mean +8 µs MSE 0.9% but won only 5/16. On `00255`, E lowered the error to .07981. E and A were within 0.1% on the overall mean.

### Fixed monitors · 256 validation origins, not full scans

- **290k:** C and E were nearly tied on reset (.004948 and .004949). At +8 µs E scored .029337, C .030235, A .032863 and B .037535. E beat B in all 16 simulations but C in only 6/16.
- **230k:** C scored .037690 at +8 µs, 15.2% below A and 29.9% below B. E scored .039934. The margin over B is larger than in the last full scan.
- **180k:** C and E nearly tied on reset (.005966 and .005965). At +8 µs, C scored .037789 vs E .038618, A .039317 and B .044551. C beat B by 15.2% (12/16 simulations), reversing the 170k monitor ranking.
- **130k:** D scored .042590 at +8 µs, 2.6% above A. FCN3-style scored .045418, 9.4% above A. Its 100k fourth-step lead did not hold on this monitor.
- **70k:** D scored .063753 at +8 µs, 2.1% below A. FCN3-style scored .076595, 17.7% above A. Its reset error fell from .013503 at 50k to .012233 at 70k while fourth-step error rose from .064445. At 70k it trailed A on all three metrics in all 16 simulations.

### Full validation at 150,000 updates · 1.2M targets

**B (122) narrowly leads the two overlapping models.** For nearly identical optimizer time, C has 0.8% higher reset MSE and 1.5% higher +8 µs MSE than B. C and E differ by just 0.1% at +8 µs, splitting the 16 simulation wins evenly. Both improve on A at that horizon by about 3%. The 90k monitor advantage for C did not persist. At +8 µs D and FCN3-style trailed A by 8.7% and 14.2%, respectively.

| Fit | Train monitor | Full validation reset | Full four-step mean | Full +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| A · 222 | .006944 | .006939 | .022296 | .041485 | 9.412 |
| B · 122 | .006182 | .006133 | .020872 | .039548 | 10.986 |
| C · O222 | .006196 | .006180 | .021018 | .040142 | 10.966 |
| D · 222 + realizability | .007003 | .007005 | .023753 | .045096 | 9.605 |
| E · O222 + realizability | .006219 | .006190 | .021150 | .040183 | 11.021 |
| FCN3-style | .009267 | .009235 | .025901 | .047372 | 9.691 |

## Full validation at 100,000 updates

**C leads on reset, B on the four-step mean, FCN3-style at +8 µs.** Compared with A, FCN3-style raised reset MSE 27.7% (0/16 wins) but reduced +8 µs MSE 20.5% (14/16 wins). Its fourth-step mean also beat B by 6.5%, despite winning only 6/16 simulations against B.

On the same 12,096 rollout origins, FCN3-style vs A went from **+27.7% at +2 µs** to **+7.4%, −9.1%, −20.5%** at +4, +6 and +8 µs. The electron parallel first moment accounted for 90% of the fourth-step improvement. All nine fields had lower mean fourth-step MSE. This is a short forecast, not an autonomous stability result.

**Realizability:** at +8 µs the penalty helped 222 (D vs A −7.2%, 11/16 wins) but hurt overlap (E vs C +7.4%, 4/16 wins). The absolute difference of those effects was +.009139 MSE. This reverses E's advantage over C at 50k.

| Fit | Train monitor | Full validation reset | Full four-step mean | Full +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| A · 222 | .008171 | .008101 | .032358 | .065790 | 6.265 |
| B · 122 | .007371 | .007213 | .028251 | .055973 | 7.308 |
| C · O222 | .007244 | .007134 | .029129 | .059943 | 7.309 |
| D · 222 + realizability | .008100 | .008025 | .030497 | .061061 | 6.391 |
| E · O222 + realizability | .007337 | .007233 | .031016 | .064353 | 7.339 |
| FCN3-style | .010502 | .010343 | .029044 | .052326 | 6.438 |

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

**E had the lowest MSE at all three horizons in this scan.** At 400,000 targets, overlap alone (C vs A) cut reset MSE 10.1% and fourth-step MSE 4.3%. Adding the realizability penalty (E vs C) cut those errors another 0.6% and 5.3%. E beat A at +8 µs in 12/16 simulations, with 9.3% lower mean error and 18% more optimizer GPU-hours.

- **D vs A:** the same 222 initialization with the penalty cut +8 µs MSE 8.2% (14/16 wins) but reset MSE only 1.0% (8/16). At +8 µs the penalty reduced MSE more on 222 than on O222: `(E−C)−(D−A) = +0.002132` in absolute MSE. One checkpoint, one seed; not evidence of physical admissibility.
- **FCN3-style vs A:** 25.0% higher reset MSE (0/16 wins), 0.6% higher four-step mean, yet 4.7% lower fourth-step MSE (13/16 wins). The electron parallel first moment accounted for 81% of both the reset deficit and fourth-step improvement. This comparison changes the encoder and decoder together.

| Fit | Train monitor | Full validation reset | Full four-step mean | Full +8 µs | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| A · 222 | .010661 | .010486 | .035801 | .066506 | 3.100 |
| B · 122 | .010169 | .009891 | .036002 | .066718 | 3.641 |
| C · O222 | .009561 | .009425 | .033576 | .063666 | 3.637 |
| D · 222 + realizability | .010585 | .010382 | .033628 | .061025 | 3.169 |
| E · O222 + realizability | .009578 | .009369 | .032306 | .060317 | 3.659 |
| FCN3-style | .013268 | .013107 | .036011 | .063363 | 3.195 |

Full validation uses 12,144 reset and 12,096 four-step origins. C beat A on reset in 16/16 simulations and on the fourth step in 11/16. E beat C in 10/16 on both. All errors are standardized MSE without the training penalty. Fixed monitors use 3,520 training or 256 validation origins. Historical A and B curves extend to 400,000 updates. One seed per fit.

**Preflight.** Concurrent four-rank probes passed numerical checks and exact restart. C/E measured 125.4/122.3 training targets/s and 620.0/616.9 evaluation predictions/s. Peak allocated memory: 2.80 GiB per GPU. Relative loss differences vs FP32 were 0.0204%/0.0222%, gradient cosines both above .99998. D/FCN3-style passed the same checks at 141.0/139.5 training targets/s and 1,108/1,060 evaluation predictions/s. Peak allocations 1.60/1.60 GiB, loss differences 0.0276%/0.0422%, gradient cosines both above .99998. These rates are probes, not end-to-end throughput.

**Measured optimizer speed through 50k.** FCN3-style processed 139.1 targets/s vs A's 143.4 (3.0% slower), D's 140.2 and C's 122.2. Despite similar nominal FLOPs to A, the FCN3-style model did not run faster. Four H100s per fit; neighboring workloads differ. Excludes validation and staging.

## Terminal site errors

[Six terminal scores](site-errors.md) · [One row per fit](site-summary.csv) · [Means and counts](site-errors.csv) · [Per-run scores and gaps](site-errors-by-run.csv) · [Reducer](../site_errors.py)

**All six fits at 400k.** The [physics report](physics/README.md) compares their six site errors and the coverage behind each mean. Edge Error (`edge_site_error`, x5), Separatrix Error (`separatrix_site_error`, x12) and SOL Error (`sol_site_error`, x26) use the same definition at three outboard midplane cells. For each run, take the absolute model minus Gkeyll difference in each of nₑ, Tₑ, Tᵢ, turbulent Γ, conductive Qₑ and Qᵢ. Divide each difference by the mean absolute Gkeyll value for that quantity, site and window across **all 16** validation runs. Average the six terms, then average the resulting errors equally across usable runs. Dimensionless, not a percentage. A genuine zero or reversed flux is a measurement.

Report separately for cold frames 400–499, cold final 100 and warm final 100. A stopped window or any nonpositive species density among its 100 × 24 samples at the site means missing, never zero. Keep the reason, the usable count and a second mean restricted to the same runs across the reported models at each site and window. The validation MSE column always covers all 16 runs at the replayed checkpoint. These are descriptive statistics, not changes to training, selection or the whole-grid screen.

The [A/C/D/E scorecard](TCV-ACDE.pdf) isolates the 2×2 comparison. A vs C and D vs E vary radial overlap. A vs D and C vs E vary the realizability penalty. The four fits share 16, 15 and 14 cold measurements at edge, separatrix and SOL, respectively, and 16, 16 and 15 warm measurements. The [five-fit comparison](TCV-ABCDE.pdf) adds B, reducing shared SOL coverage to 7 cold and 14 warm. Each PDF recomputes shared support and model ranks for its own fits.

From E1 with the repository on the Python path and Matplotlib 3.11.2, rebuild from the published CSVs:

```sh
python ../results/E5/m-overlap/abcde.py --acde TCV-ACDE.pdf
python ../results/E5/m-overlap/abcde.py TCV-ABCDE.pdf
```

Run `compare.py CONTROLS CE DF OUT --physics m222 m122 mo-c mo-e mo-d mo-fcn3` with the verified evidence directories and adjacent per-fit ledgers. Name only completed fits, always including both controls. No extra inference.

[A–E scorecard source](abcde.py) · [Forecast reducer](compare.py) · [Training source](https://github.com/spolu/tokamak/commit/9dbfc75dbf7cc9697e34e4eef817cf92fc4a90f5)
