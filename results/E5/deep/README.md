# E5 · Double the depth of XXL

**[Does Deep XXL use heating power?](power/README.md)** [Fixed-history sweep](power/response.png) · [Startup sampling dry run](power/remix.csv). The first step underreacts from 0.1 to 1 MW and overreacts from 1 to 5 MW.

**[Why does the temperature drift?](drift/README.md)** [Heating response](drift/power.png) · [Radial shape](drift/shape.png) · [Heat covariance](drift/heat.png) · [Three-page PDF](drift/thermal-drift.pdf).

**[Deep XXL from frame zero · cold-start graphs](cold/README.md)** — [three examples](cold/examples.png) · [radial statistics](cold/statistics.png) · [all 16 runs](cold/runs.png) · [complete PDF](cold/cold-start.pdf).

**[Six-page report · TCV edge transport and shaping with three XXL neural forecasts](report/TCV-XXL.pdf)** — Gkeyll, XXL MSE, XXL relative L2 and Deep XXL. Figure 11 analogue on page 3; positive versus negative triangularity on page 5. [Tables and reproduction](report/README.md).

**26 December 2026 · Complete.** Deep XXL cut +8 µs MSE by **33.2% versus XL B8** and **20.9% versus six-block XXL B4**. It beat both controls in all 16 validation simulations at that lead. The reset advantage was smaller: 9.0% and 3.6%, with 9 and 8 paired wins.

**[Autonomous physics](physics/README.md) · [Flux by run](physics/flux.png).** Starting from frame zero, deep XXL sustained at least half the archived separatrix flux in 15/16 final windows, versus 8/16 for XL B8, 9/16 for six-block relative L2 and 16/16 for the original XXL MSE reference. One deep trajectory reversed. Warm power passed 21/21 checks, but only 3/16 runs passed the whole-grid limits. **Deep XXL fails the physical screen.**

| Relative L2 model | Targets | GPU-hours¹ | Train reset | Validation reset | Valid / train | Four-step | +8 µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Deep XXL B8 | 3.2M | 140.26 | 0.000844 | **0.002373** | 2.81× | **0.005022** | **0.008766** |
| XL B8 | 3.2M | 29.05 | 0.002339 | 0.002609 | 1.12× | 0.006977 | 0.013114 |
| XXL C B4 | 1.6M | 24.09 | 0.002128 | 0.002461 | 1.16× | 0.006132 | 0.011088 |

¹ Optimizer work only. All three reached 400k AdamW updates. XL B8 matches the target sequence and schedule; C matches width but sees half the targets. Depth, width, batch, LR, topology and numerical policy are not independently controlled. Deep XXL used 4.83× the optimizer GPU-hours of XL B8. Its final checkpoint also had the lowest full reset MSE of its eight evaluations. No early stop or checkpoint substitution.

[![Validation by updates and targets, plus training versus validation reset MSE for each model](progress.png)](progress.png)

[Scores](progress.csv) · [Paired differences](pairs.csv) · [Reset components](reset-components.csv) · [Reducer](compare.py). The top two rows show validation by updates and targets. Lines show fixed monitors; dots show full validation. The bottom row compares reset MSE on 3,520 fixed training origins (dashed) and 256 fixed validation origins (solid). Its **2.90×** deep ratio uses those monitors. The table’s **2.81×** uses all 173,963 training and 12,144 validation reset origins. Four-step scores cover 12,096 validation origins. Scores weight simulations equally.

## Where the reset gap comes from

**Electron M1 and potential account for 53.0% and 46.0% of the difference between deep XXL’s validation and training reset MSE.** Splitting each field’s error into its mean over the binormal direction and the remaining fluctuations attributes 84.7% of the gap to the mean. This mean varies with radius, parallel position and time; it is not a single constant offset.

| Full reset MSE · all nine fields | Train mean | Train fluctuations | Validation mean | Validation fluctuations |
|---|---:|---:|---:|---:|
| Deep XXL B8 | 0.000187 | 0.000657 | 0.001482 | **0.000891** |
| XL B8 | 0.001106 | 0.001233 | 0.001185 | 0.001424 |
| XXL C B4 | 0.001095 | 0.001033 | 0.001176 | 0.001285 |

Against XL B8, deep XXL lowers validation fluctuation MSE by 37.4% but raises mean MSE by 25.0%. The wider training gap does not by itself establish overfitting. From 2.8M to 3.2M targets, full validation reset, four-step and +8 µs MSE fell 5.0%, 10.7% and 12.7%.

Deep XXL beats XL B8 in 127 of 128 moment field–run reset comparisons. In the κ = 1.8, δ = ±0.60 group, potential reset MSE is 28.7% higher in aggregate and worse in all eight runs. Its mean component rises 30.3% while its fluctuation component falls 39.4%. This leaves all-field reset MSE 5.4% higher in that group, versus 29.5% lower at κ = 1.2, δ = ±0.15. Both groups improve at +8 µs, by 26.9% and 37.4% respectively. The groups differ in elongation and triangularity magnitude, so the comparison cannot identify a cause.

## Verification and retirement

The production fit completed 400,000 updates with 40 recovery checkpoints and eight full validations. All 180,783 eligible training targets appeared, including all 660 padded targets. The terminal checkpoint also minimized full reset error. All 32 autonomous trajectories completed. We verified the publication ledger, all checkpoint links, 891 smaller evidence files and all 16 warm trajectory bodies. The private production archive `e5/deep-03/` retains 967 objects (101,458,335,049 bytes), including the preflight checkpoint. No preflight payloads were discarded.

Both dedicated hosts, volumes, temporary addresses, security groups and watchdog credentials were independently verified absent. The production worker lease lasted 19.34 h (€494.16 estimated), plus €1.05 for the guardian and €15.68 for the two earlier attempts: **€510.89 estimated across all attempts**, excluding persistent storage and tax. Combined guardian time through cleanup was 20.04 h. These are lease estimates, not a billing receipt.

<details>
<summary>Training log · earlier checkpoints and monitor comparisons</summary>

**26 December 2026, 10:36 CET · 3.04M-target monitor.** Since 2.8M, deep XXL’s training reset MSE fell 19.6% but validation reset MSE fell only 1.4%. The validation/training ratio rose from 2.21 to **2.71**. Over the same interval, +8 µs MSE fell **13.1%**, improving in all 16 runs. These are fixed monitors, not the final full evaluation.

| Relative L2 model | Updates | Targets | Train reset | Validation reset | Valid / train | Four-step | +8 µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Deep XXL B8 | 380k | 3.04M | 0.000910 | 0.002464 | 2.71× | 0.005025 | 0.008720 |
| XL B8 | 380k | 3.04M | 0.002329 | 0.002749 | 1.18× | 0.006672 | 0.012164 |
| XXL C B4 | 380k | 1.52M | 0.002120 | 0.002638 | 1.24× | 0.006081 | 0.011037 |

Against XL B8 at the same exposure, deep XXL lowers validation reset, four-step and +8 µs MSE by 10.4%, 24.7% and 28.3%. It wins both rollout metrics in all 16 runs. In the κ = 1.8, δ = ±0.60 group, potential reset MSE remains 21.5% higher and overall reset MSE 2.2% higher, while +8 µs MSE is 23.2% lower.

**26 December 2026, 09:14 CET · Full validation at 2.8M targets.** Deep XXL beats XL B8 in **all 16 runs** on both the four-step mean and +8 µs MSE, reducing them by 20.2% and 22.3%. Reset MSE falls 7.5% overall but improves in only 9/16 runs. Both fits saw the same targets in the same order. Six-block XXL C matches updates only.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 350k | 2.8M | **0.002497** | **0.005626** | **0.010045** |
| XL B8 | 350k | 2.8M | 0.002700 | 0.007051 | 0.012933 |
| XXL C B4 | 350k | 1.4M | 0.002565 | 0.006708 | 0.012430 |

**The reset result still depends on geometry.** Against XL B8, deep XXL lowers reset MSE 28.2% at κ = 1.2, δ = ±0.15. At κ = 1.8, δ = ±0.60, its eight moment fields average 6.3% lower error but potential error is 32.8% higher. Together this raises reset MSE 7.5% in that group. At +8 µs both groups improve, by 25.3% and 18.3% respectively.

Since 2.4M, deep XXL’s own full reset error fell 2.1%, versus 12.9% and 16.4% for the two rollout metrics. On the separate fixed monitors, the ratio of validation to training reset MSE rose from 1.57 to 2.21. The next full evaluation is the 3.2M endpoint. Autonomous transport remains untested.

**26 December 2026, 08:15 CET · 2.64M-target monitor.** Deep XXL’s +8 µs MSE fell below 0.01 for the first time on the 256 fixed validation origins. It beats XL B8 by **31.9% at +8 µs**, winning all 16 runs and all 128 moment field–run comparisons. Potential remains the exception: its +8 µs MSE is 7.6% higher on average. These are monitor scores, not full validation or autonomous transport results.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 330k | 2.64M | **0.002614** | **0.005596** | **0.009965** |
| XL B8 | 330k | 2.64M | 0.002886 | 0.007649 | 0.014643 |
| XXL C B4 · same updates only | 330k | 1.32M | 0.002793 | 0.006789 | 0.012649 |

**The reset gap widened.** From 2.4M to 2.64M, deep XXL’s reset MSE fell 21.6% on the 3,520 fixed training origins but only 2.5% on the validation monitor. The validation/training ratio rose from 1.57 to 1.96. Over the same interval, validation +8 µs error fell 14.0%, improving in every run. The wider gap alone does not establish overfitting.

**26 December 2026, 06:54 CET · Full validation at 2.4M targets.** Deep XXL’s +8 µs MSE fell **23.1%** since 2M, improving in 15/16 runs. Reset and four-step MSE fell 12.0% and 20.5%, respectively, both improving in all 16 runs. All nine field averages improved on all three metrics.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 300k | 2.4M | **0.002550** | **0.006459** | **0.012021** |
| XL B8 | 300k | 2.4M | 0.002881 | 0.008587 | 0.016838 |
| XXL C B4 · same updates only | 300k | 1.2M | 0.002784 | 0.007933 | 0.015178 |

**Against XL B8**, deep XXL lowers reset, four-step and +8 µs MSE by 11.5%, 24.8% and 28.6%, winning 10, 14 and 14 of 16 runs. The two fits used 105.25 and 21.80 optimizer GPU-hours respectively. Deep XXL beats XL B8 on **all 128 moment field–run pairs** at reset. Potential still offsets the moment gains in the κ = 1.8 group: potential MSE is 32.7% higher, leaving overall reset MSE 0.7% higher. The +8 µs improvement holds in both groups.

| Geometry · change vs XL B8 | Reset · eight moments | Reset · potential | Reset · all nine fields | +8 µs · all nine fields |
|---|---:|---:|---:|---:|
| κ = 1.2, δ = ±0.15 | −28.2% | −9.6% | −27.5% | −38.5% |
| κ = 1.8, δ = ±0.60 | −15.7% | +32.7% | +0.7% | −12.2% |

**07:21 CET · 2.48M-target monitor.** On the same 256 fixed origins, +8 µs MSE fell from 0.015615 at 2.32M to 0.011256 at 2.48M, improving in all 16 runs. Run `00255` returned from 0.035052 to 0.013990. This monitor does not measure autonomous transport.

**26 December 2026, 06:30 CET · 2.32M-target monitor.** Since 2.24M, deep XXL’s reset MSE fell 3.9%, but its +8 µs MSE rose **13.3%**. The increase was uneven: +8 µs error fell 10.0% for κ = 1.2, δ = ±0.15 (7/8 runs improved) and rose 48.0% for κ = 1.8, δ = ±0.60 (2/8 improved). Run `00255` alone rose from 0.014041 to 0.035052, accounting for 71.7% of the net increase across all runs. These are 256 fixed validation origins, not a new full evaluation.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 290k | 2.32M | **0.002625** | **0.007560** | 0.015615 |
| XL B8 | 290k | 2.32M | 0.003077 | 0.008456 | 0.016229 |
| XXL C B4 · same updates only | 290k | 1.16M | 0.002983 | 0.007874 | **0.014916** |

Against XL B8 at the same exposure, deep XXL still lowers reset, four-step and +8 µs MSE by 14.7%, 10.6% and 3.8%. At +8 µs, it beats XL in all eight κ = 1.2 runs but only three of eight κ = 1.8 runs. The two groups also differ in triangularity magnitude, so the split cannot identify a cause.

**26 December 2026, 04:33 CET · Full validation at 2M targets.** Deep XXL beats XL B8 by **9.3% on reset, 13.2% on the four-step mean and 11.8% at +8 µs**. It wins 10, 14 and 14 of the 16 paired runs. Both models saw the same targets in the same order. Six-block XXL C matches updates only.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 250k | 2M | **0.002899** | **0.008121** | **0.015634** |
| XL B8 | 250k | 2M | 0.003196 | 0.009357 | 0.017719 |
| XXL C B4 | 250k | 1M | 0.003125 | 0.010312 | 0.020864 |

**Potential reverses the reset ranking in one geometry group.** Deep XXL beats XL B8 on 127 of 128 moment field–run pairs at reset. But its potential error is higher in all eight runs with κ = 1.8 and |δ| = 0.60, enough to outweigh those gains in six runs. In the other group, potential improves in all eight. The table shows percentage changes in group mean MSE versus XL B8; negative favors deep XXL. Each group covers both triangularity signs and four powers.

| Validation geometry | Reset · eight moments | Reset · potential | Reset · all nine fields | +8 µs · all nine fields |
|---|---:|---:|---:|---:|
| κ = 1.2, δ = ±0.15 | −24.5% | −12.8% | −24.1% | −16.5% |
| κ = 1.8, δ = ±0.60 | −14.5% | +39.5% | +2.7% | −5.0% |

The second group’s potential gap grew from +0.1% at 1.2M to +19.8% at 1.6M and +39.5% at 2M. This comparison cannot separate elongation from triangularity magnitude. Across all 16 runs, deep XXL’s own full reset and +8 µs errors fell 4.2% and 2.4% since 1.6M. Autonomous transport remains untested.

**05:27 CET · 2.16M-target monitor.** On the 256 fixed origins, deep XXL scores 0.002843 / 0.007247 / 0.013886. Its +8 µs error fell 13.6% since the 2M monitor and is 38.9% below XL B8’s. This is not a full validation.

**26 December 2026, 04:22 CET · 1.92M-target monitor.** Since 1.6M targets, deep XXL’s reset MSE fell for **all eight moment fields in all 16 runs**. Potential MSE improved in 11 runs but rose 3.2% on average. Across all nine fields, reset, four-step and +8 µs MSE fell 6.6%, 10.2% and 11.3%. These comparisons use the same 256 fixed validation origins, not full validation.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 240k | 1.92M | **0.002961** | **0.007645** | **0.014486** |
| XL B8 | 240k | 1.92M | 0.003375 | 0.009419 | 0.017618 |
| XXL C B4 · same updates only | 240k | 960k | 0.003402 | 0.009242 | 0.017448 |

Deep XXL’s +8 µs advantage over XL B8 narrowed from 40.3% to **17.8%**. From 1.76M to 1.92M targets, XL B8’s error fell 32.3%, compared with 6.7% for deep XXL. Deep XXL still wins 15/16 runs at +8 µs. Only XL B8 matches the number of training targets.

**26 December 2026, 03:20 CET · 1.76M-target monitor.** Deep XXL’s +8 µs MSE is **40.3% lower than XL B8’s** across the 256 fixed validation origins. Deep XXL wins all 16 runs at +8 µs. The gap widened for two reasons: from 1.68M to 1.76M, deep XXL’s error fell 14.0% while XL B8’s rose 26.7%. The next full validation is at 2M targets.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 220k | 1.76M | **0.003229** | **0.008308** | **0.015519** |
| XL B8 | 220k | 1.76M | 0.003566 | 0.012420 | 0.026010 |
| XXL C B4 · same updates only | 220k | 880k | 0.003672 | 0.011080 | 0.022331 |

**Potential accounts for the reset regression.** From the 1.6M to 1.76M monitors, reset MSE rose 1.9% even though all eight moment fields improved on average. Potential MSE rose 11.9%, worsening in 8/16 runs. Over the same interval, +8 µs MSE fell 5.0%. Six-block XXL C completed its schedule at 1.6M targets, so only XL B8 still matches exposure.

**26 December 2026, 02:13 CET · Full validation at 1.6M targets.** Halfway through training, deep XXL beats XL B8 by **24.6% at +8 µs**. Six-block XXL C has finished its schedule at this exposure. Deep XXL’s +8 µs error is **44.4% higher** than C’s, and C wins all three metrics in every validation run.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 200k | 1.6M | 0.003028 | 0.008473 | 0.016015 |
| XL B8 | 200k | 1.6M | 0.003516 | 0.010973 | 0.021253 |
| XXL C B4 · same updates | 200k | 800k | 0.003609 | 0.011961 | 0.023931 |
| XXL C B4 · same exposure | 400k | 1.6M | **0.002461** | **0.006132** | **0.011088** |

**Rollouts improved more than reset.** From 1.2M to 1.6M, deep XXL’s four-step and +8 µs errors fell 13.5% and 15.7%, improving in all 16 runs. Reset MSE fell only 2.5% and improved in 9/16. Electron M1 reset error fell 8.5% and improved in every run, but potential error rose 17.3% and worsened in 14/16. The potential increase offset 58% of the electron M1 gain.

**This is the last equal-exposure comparison with C.** Deep XXL needed 70.17 optimizer GPU-hours to reach 1.6M targets, versus 24.09 for C and 14.52 for XL B8. At equal updates, deep XXL has seen twice as many targets as C and beats it by 33.1% at +8 µs. Neither comparison isolates depth. The next four scheduled full evaluations can still match both controls by update count, but only XL B8 by exposure. Autonomous physics remains untested for deep XXL.

**26 December 2026, 01:15 CET · 1.44M-target monitor.** Deep XXL’s +8 µs MSE rose 14.4% from 1.2M to 1.36M targets, then fell **20.5%** at 1.44M (0.018697 → 0.021393 → 0.017007). The latest drop spans 15/16 runs and all nine field averages. Electron M1 accounts for 87.7% of the net drop. These are the same 256 fixed validation origins throughout, not a new full evaluation.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 180k | 1.44M | 0.003189 | 0.008888 | 0.017007 |
| XL B8 | 180k | 1.44M | 0.003805 | 0.012204 | 0.024186 |
| XXL C B4 · same updates | 180k | 720k | 0.004030 | 0.013169 | 0.026068 |
| XXL C B4 · same exposure | 360k | 1.44M | **0.002666** | **0.006349** | **0.011731** |

At 1.44M targets, deep XXL beats XL B8 by 16.2%, 27.2% and 29.7%, but trails six-block XXL C by 19.6%, 40.0% and 45.0%. All 16 runs agree on both rankings for every metric. C has finished 90% of its schedule, deep XXL 45%. At equal updates, deep XXL beats C on every metric in every run.

**25 December 2026, 23:53 CET · Full validation at 1.2M targets.** Deep XXL cut its +8 µs error by **30.0%** since 800k. At 1.2M targets it beats XL B8 by 21.7% at +8 µs, but trails six-block XXL C by 25.1%. C wins all three metrics in all 16 runs at equal exposure.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 150k | 1.2M | 0.003105 | 0.009792 | 0.018992 |
| XL B8 | 150k | 1.2M | 0.004032 | 0.012759 | 0.024265 |
| XXL C B4 · same updates | 150k | 600k | 0.004261 | 0.015554 | 0.031593 |
| XXL C B4 · same exposure | 300k | 1.2M | **0.002784** | **0.007933** | **0.015178** |

**Matching updates changes the answer.** At 150k updates, deep XXL beats C by 27.1%, 37.0% and 39.9% in reset, four-step and +8 µs MSE, winning all 16 runs on each metric. But it has seen twice as many targets. At 1.2M targets, C is 75% through its schedule and deep XXL 37.5%. Optimizer work to reach that exposure took 18.07 GPU-hours for C, 52.59 for deep XXL and 10.89 for XL B8. Neither comparison isolates depth.

From 800k to 1.2M, deep XXL reduced reset and four-step MSE by 17.5% and 27.8%. All nine field averages improved on all three metrics. Electron M1 accounted for 62.0% of the net +8 µs gain. The full evaluation covers 12,144 reset and 12,096 four-step origins. Autonomous transport and physical validity remain untested for deep XXL.

**25 December 2026, 22:54 CET · 1.04M-target monitor.** At the same 1.04M targets, deep XXL beats XL B8 in **16/16 runs on all three metrics**, but loses to six-block XXL C in **16/16 on all three**. These measurements use 256 fixed validation origins per metric.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 130k | 1.04M | 0.003537 | 0.011569 | 0.022830 |
| XL B8 | 130k | 1.04M | 0.004409 | 0.015185 | 0.030382 |
| XXL C B4 · same updates | 130k | 520k | 0.005051 | 0.019391 | 0.040593 |
| XXL C B4 · same exposure | 260k | 1.04M | **0.003255** | **0.009287** | **0.017776** |

Deep XXL lowers reset, four-step and +8 µs MSE by 19.8%, 23.8% and 24.9% versus XL B8. Against C, deep XXL’s +8 µs error is 43.8% lower at equal updates but 28.4% higher at equal exposure. At 1.04M targets, C is 65% through its schedule versus 32.5% for deep XXL. The comparison does not isolate depth.

**25 December 2026, 21:31 CET · Full validation at 800k targets.** Deep XXL beats XL B8 by **22.0% on reset, 22.3% on the four-step mean and 21.1% at +8 µs**. It wins 16, 16 and 15 of the 16 paired cases. At the same exposure, however, six-block XXL C beats deep XXL on every metric and all nine field averages.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 100k | 800k | 0.003762 | 0.013554 | 0.027149 |
| XL B8 | 100k | 800k | 0.004826 | 0.017434 | 0.034430 |
| XXL C B4 · same updates | 100k | 400k | 0.005161 | 0.019014 | 0.037828 |
| XXL C B4 · same exposure | 200k | 800k | **0.003609** | **0.011961** | **0.023931** |

**Matching updates reverses the ranking.** At 100k updates, deep XXL beats C by 27.1%, 28.7% and 28.2%, with all 16 cases improving on each metric. At 800k targets, deep XXL trails C by 4.3%, 13.3% and 13.4%, with only 0, 1 and 3 wins. C has completed half of its schedule and deep XXL one quarter. At that exposure, optimizer work took 34.93 GPU-hours for deep XXL, 12.05 for C and 7.26 for XL B8. Neither comparison isolates depth.

From 400k to 800k targets, deep XXL’s own full validation errors fell 24.7%, 30.5% and 30.9%, improving in every case. Electron M1 accounts for 93.9% of the net +8 µs improvement. These are short forecasts on 12,144 reset and 12,096 four-step origins. Autonomous transport and physical validity remain unmeasured for deep XXL.

**25 December 2026, 20:29 CET · 640k-target monitor.** At equal exposure, deep XXL has 21.4% lower reset MSE than XL B8 but nearly the same +8 µs error (0.36% lower, 9/16 paired wins). Against six-block XXL C it lowers reset, four-step and +8 µs errors by 8.9%, 8.2% and 5.7%, winning 16, 15 and 13 cases. These are **fixed-window monitors**, not another full validation.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 80k | 640k | 0.004326 | 0.016884 | 0.036344 |
| XL B8 | 80k | 640k | 0.005503 | 0.018436 | 0.036476 |
| XXL C B4 · same updates | 80k | 320k | 0.006057 | 0.021556 | 0.042767 |
| XXL C B4 · same exposure | 160k | 640k | 0.004748 | 0.018386 | 0.038546 |

**Shorter forecasts improved while the fourth step regressed.** From 480k to 560k targets, deep XXL’s reset error fell 5.7% in aggregate and improved in every run. Fourth-step error rose 34.5%, worsening in 15/16 runs and all nine field averages. Electron M1 accounted for 82.2% of the net rise. At 640k the fourth step recovered only part of that loss: 0.031818 → 0.042791 → 0.036344. These intermediate points use the same 256 validation origins.

**25 December 2026, 19:23 CET · First full validation at 400k targets.** Deep XXL beats XL B8 on reset, four-step mean and +8 µs MSE by **20.0%, 13.1% and 9.2%**. The two fits saw the same examples in the same order and took the same number of updates. Deep XXL won 16, 15 and 13 of the 16 paired cases. Electron M1 accounts for 86.3% of the net +8 µs improvement.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 50k | 400k | **0.004994** | 0.019514 | 0.039263 |
| XL B8 | 50k | 400k | 0.006239 | 0.022465 | 0.043228 |
| XXL C B4 · same updates | 50k | 200k | 0.007159 | 0.028413 | 0.057633 |
| XXL C B4 · same exposure | 100k | 400k | 0.005161 | **0.019014** | **0.037828** |

**Against six-block XXL C, the comparison depends on what we hold fixed.** At 50k updates, deep XXL lowers all three errors by 30–32%, but has seen twice as many targets. At 400k targets, deep XXL lowers reset error by 3.2% and wins 13/16 runs. Its four-step and +8 µs errors are 2.6% and 3.8% higher, with only 3/16 and 2/16 wins. All nine field averages favor C at +8 µs.

At 400k targets, optimizer work took 17.34 GPU-hours for deep XXL, 3.62 for XL B8 and 6.02 for C. These figures multiply recorded training time by the participating ranks; they exclude evaluation, storage and setup. The comparison does not isolate depth. This is the first of eight scheduled full evaluations (12,144 reset and 12,096 four-step origins across 16 runs), not an autonomous physics result.

**25 December 2026, 18:20 CET · 240k-target monitor.** Deep XXL improved reset MSE over XL B8 in all 16 cases (12.7% lower on average), but its +8 µs MSE was 8.6% higher. The +8 µs ranking reversed twice: deep XXL trailed at 80k, led at 160k and trailed at 240k. Its own +8 µs MSE barely changed between the last two monitors (0.059805 → 0.060157).

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 30k | 240k | 0.007141 | 0.030129 | 0.060157 |
| XL B8 | 30k | 240k | 0.008178 | 0.029058 | 0.055408 |
| XXL C B4 · same updates | 30k | 120k | 0.010524 | 0.038347 | 0.072834 |
| XXL C B4 · same exposure | 60k | 240k | 0.006860 | 0.023713 | 0.046481 |

At the same update count, deep XXL beats six-block XXL C by 32.1% on reset and 17.4% at +8 µs. At the same number of targets it trails by 4.1% and 29.4%, respectively. These are fixed-window scores, not full validation or autonomous physics.

**25 December 2026, 17:18 CET · First trained monitor.** At 10k updates, deep XXL has 11.0% lower reset MSE than XL B8 in aggregate, but 9.8% higher +8 µs MSE. Both saw the same 80k targets. Deep XXL wins 15/16 reset comparisons and only 4/16 at +8 µs. This is a fixed 256-origin monitor, not full validation or autonomous physics.

| Relative L2 model | Updates | Targets | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| Deep XXL B8 | 10k | 80k | 0.015391 | 0.053122 | 0.097292 |
| XL B8 | 10k | 80k | 0.017297 | 0.050670 | 0.088573 |
| XXL C B4 · same updates | 10k | 40k | 0.020926 | 0.054952 | 0.090798 |
| XXL C B4 · same exposure | 20k | 80k | 0.012585 | 0.040471 | 0.072866 |

Against six-block XXL C, deep XXL improves reset MSE by 26.5% at equal updates, but at equal exposure C has taken twice as many updates and wins all three metrics in every case. The first 10k recovery boundary passed the global draw and RNG checks.

</details>

## Deployment and design

**25 December 2026, 16:48 CET · [Production started](launch.md).** The third preflight passed numerical, recovery, storage and timing checks. This is the first production fit. It uses the same strict replay requirements, permits cuDNN attention under deterministic PyTorch, skips prefilling allocations that are fully overwritten and verifies immutable checkpoint ranges concurrently. The gradient and weight checks matched exactly after restore. Private logical root: `e5/deep-03/`.

**[Second attempt](preflight.md#second-attempt) · exact replay passed, insufficient time.** This isolated attempt used the same model, initialization, ordered draws, optimizer schedule and exact-restart gate. The [restart checks at that revision](https://github.com/spolu/tokamak/blob/29ffece8845ea4c66edb0ee8107dace4fcbd92df/e1/forecast/e5_repeat.py) required deterministic PyTorch operations, the cuBLAS workspace setting `:4096:8`, ring collectives with the Simple protocol, and no NVLS, CollNet or cuDNN attention. Probe and fit use the same numerical policy. During the two untimed replay steps only, compare each rank's prediction, local and reduced gradients, optimizer and model states before and after the step. No production gradient hooks. The production interval check now requires an explicit physical batch size; otherwise it would have incorrectly checked B8 as B4. This is separate from the first preflight failure. The [regression test](../../../e1/tests/test_e5_repeat.py) covers B4 and both B8 layouts. Private logical root: `e5/deep-02/`.

**First attempt · [Preflight stopped](preflight.md). No production updates.** The next optimizer step after checkpoint restore differed by up to 1.49 × 10⁻⁸ in the weights. This fails the exact restart gate. Both hosts were released. That attempt produced no forecast or physics results.

**Planned comparison.** One new scratch fit: 12 blocks at width 1,024, compared with six in the [original XXL](../PLAN.md). Same nine-field FAFT zero-shift architecture within each block, 32 temporal heads and 512 spatial channels. **191,632,456 parameters** vs 95,958,088. No change to native grid, history or prediction horizon.

| Relative L2 fit | Blocks | Width | Global batch | Targets | Steps | Peak LR |
|---|---:|---:|---:|---:|---:|---:|
| [XXL C](../norms/README.md) | 6 | 1,024 | 4 | 1.6M | 400k | 3.00 × 10⁻⁴ |
| [XL B8](../batch/README.md) | 6 | 544 | 8 | 3.2M | 400k | 4.24 × 10⁻⁴ |
| Deep XXL | 12 | 1,024 | 8 | 3.2M | 400k | 4.24 × 10⁻⁴ |

Compare with C at matched optimizer updates and separately at matched exposure. C holds width fixed but changes batch, LR and training budget. XL B8 matches the optimization schedule but changes both width and depth. Neither comparison isolates depth. Keep the [original XXL MSE endpoint](../endpoints/README.md) as the cold-start transport reference.

## Training contract

Use E5 train220 and validation16. Training-only normalization, seed 17, four inputs, real frame zero and literal standardized null prehistory. Predict the next frame directly. Compute a spatial L2 norm of the standardized residual for each field of each example, divide by the corresponding target L2 norm plus 10⁻⁶ and average the 72 ratios equally. No masking, clipping, additional labels, gradient accumulation or activation recomputation. No sealed tests.

- One ordered stream; combine two consecutive four-target draws before each optimizer step. Split across one independent eight-H100 SXM host, one target per rank. DDP averages gradients once. Compare every 10k-update interval with an independent serial replay and the XL B8 stream.
- BF16 autocast, FP32 parameters and objective. AdamW decay 0.01; 8,000 linear warmup updates to 0.0003 × √2, cosine to 10% of peak. Budget 3.2M targets, 17.70 nominal passes. Log all updates. Save recovery plus fixed monitors every 10k updates, full validation every 50k.
- Verify the original six-block CPU initialization in the locked worker environment before pinning the new 12-block CPU digest. Check all three null histories, loss and gradient parity, memory, timing, checkpoint readback and exact next-update recovery before production. For the FP32 check only, split eight examples into four disjoint pairs, compute their independent gradients without DDP and average explicitly. Compare against BF16 DDP over the same examples. Discard all probe updates.
- One guarded attempt. No production if the measured preflight fails the timing or numerical gates. The first attempt's private checkpoint remains under `e5/deep-01/`; never overwrite it. Verify off-host results before deleting dedicated resources. No shared GPU, controller or scratch disk.

## Evaluation

Use standardized MSE, not the optimizer objective. Report full validation reset at +2 µs, four-step mean and fourth step at +8 µs; full training reset once at termination. Preserve the three-score stopping rule and minimum full reset checkpoint separately from the actual terminal checkpoint. Replay the latter only: 16 warm windows and 16 cold trajectories with common-age and final-window analysis. Measure strict grid and midplane rates, correction MSE, 21 power checks, signed transport, radial support, shaping contrasts and the ion-temperature hole. Keep failures and unavailable metrics explicit. No physical selection or intermediate grid.

[Configuration](../../../e1/xxl_deep.py) · [Objective](../../../e1/xxl_norms.py) · [Probe](../../../e1/forecast/e5_probe.py) · [Tests](../../../e1/tests/test_xxl_deep.py)
