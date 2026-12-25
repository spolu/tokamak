# XXL 1.6M loss sweep · matched forecasts

**24 December 2026.** [Training revision](https://github.com/spolu/tokamak/commit/4dd5822b899f95e6276e3657d4d28d2b3a2de154). The [revised plan](README.md) keeps the 40k-target monitor, 200k-target full validation and terminal rollouts. No separate live physics grid.

## All three · full validation at 1,600,000 targets

**25 December 2026.** All three fits finished 400,000 updates. Every alternative improves all nine field averages on all three metrics versus MSE. B and C win every case on every metric. A wins 16/16 on reset and four-step mean, 15/16 at +8 µs. C beats A by only 0.062% on reset but wins 11/16 cases. B has the lowest +8 µs MSE in 13/16 comparisons with A and 11/16 with C. See [autonomous results](physics/README.md) before choosing a loss.

| Full validation MSE ↓ | Reset | Four-step mean | +8 µs |
|---|---:|---:|---:|
| MSE control | 0.00288652 | 0.00802845 | 0.01485146 |
| A · RMSE | 0.00246244 | 0.00622768 | 0.01140902 |
| B · MAE | 0.00247579 | **0.00607907** | **0.01090378** |
| C · Relative L2 | **0.00246092** | 0.00613191 | 0.01108833 |
| A vs control | −14.69% | −22.43% | −23.18% |
| B vs control | −14.23% | −24.28% | −26.58% |
| C vs control | −14.74% | −23.62% | −25.34% |
| C vs B | −0.60% | +0.87% | +1.69% |

**Fixed monitor only.** The smaller 256-origin sample reverses A and C on reset. RMSE has 0.99% lower reset MSE than relative L2 here, but 5.09% higher +8 µs error. Do not compare the rows below to the full scores above.

| Monitor MSE ↓ | Reset | Four-step mean | +8 µs |
|---|---:|---:|---:|
| MSE control | 0.00299487 | 0.00784684 | 0.01448657 |
| A · RMSE | **0.00257568** | 0.00624325 | 0.01167160 |
| B · MAE | 0.00261207 | **0.00599112** | **0.01079180** |
| C · Relative L2 | 0.00260134 | 0.00608271 | 0.01110647 |
| A vs control | −14.00% | −20.44% | −19.43% |
| C vs control | −13.14% | −22.48% | −23.33% |

## Terminal training and validation gap

All three terminal checkpoints minimized their own full reset validation MSE. Training covers 173,963 origins and validation covers 12,144. The ratio is validation divided by training MSE. GPU-hours count optimizer time only.

| Fit | Training reset | Validation reset | Ratio | GPU-hours |
|---|---:|---:|---:|---:|
| MSE control | 0.00249136 | 0.00288652 | 1.159 | 28.06 |
| A · RMSE | 0.00212253 | 0.00246244 | 1.160 | 24.16 |
| B · MAE | 0.00214993 | 0.00247579 | 1.152 | 24.17 |
| C · Relative L2 | 0.00212755 | 0.00246092 | 1.157 | 24.09 |

All three alternatives reduce both errors. The small differences in these ratios do not predict the large differences in warm physical stability or cold transport. The alternatives used two GPUs each, the control four; wall time and reduction order differ.

## B · terminal validation at 1,600,000 targets

**25 December 2026.** MAE completed all 400,000 updates. Its actual terminal checkpoint also minimized full reset validation MSE. It beats the archived MSE endpoint on every forecast metric in all 16 simulations and on all nine field averages. This did **not** translate to [cold-start transport](physics/README.md).

| Full standardized MSE ↓ | MSE training | MAE training | Change |
|---|---:|---:|---:|
| Training reset · 173,963 origins | 0.00249136 | 0.00214993 | −13.70% |
| Validation reset · 12,144 origins | 0.00288652 | 0.00247579 | −14.23% |
| Four-step mean · 12,096 origins | 0.00802845 | 0.00607907 | −24.28% |
| +8 µs · 12,096 origins | 0.01485146 | 0.01090378 | −26.58% |

Validation/training reset ratios: 1.159 (MSE), 1.152 (MAE). Electron M1 accounts for 53.7%, 69.4% and 72.6% of the three validation improvements. MAE used 24.17 optimizer GPU-hours (12.08 h × two H100s), versus 28.06 (7.02 h × four) for MSE. The layouts differ, so neither compute cost nor floating-point reduction order isolates the choice of loss. These times exclude evaluation, I/O and provisioning.

## All three · full validation at 1,400,000 targets

**25 December, 06:45 CET.** All three alternatives beat the final MSE model on each score with 12.5% fewer training targets. RMSE and relative L2 do so in all 16 cases. The three reset means span just 0.36%, yet RMSE has 10.35% lower +8 µs error than MAE. MAE led this metric at 1.2M.

| Full validation MSE ↓ | Reset | Four-step mean | +8 µs | +8 µs vs matched MSE | +8 µs vs final MSE |
|---|---:|---:|---:|---:|---:|
| MSE control · 1.4M | 0.00303233 | 0.00873109 | 0.01633938 | — | — |
| A · RMSE | 0.00256766 | **0.00648606** | **0.01178290** | −27.89% | −20.66% |
| B · MAE | 0.00257410 | 0.00693064 | 0.01314312 | −19.56% | −11.50% |
| C · Relative L2 | **0.00256486** | 0.00670813 | 0.01243001 | −23.93% | −16.30% |
| MSE endpoint · 1.6M | 0.00288652 | 0.00802845 | 0.01485146 | — | — |

At +8 µs, A beat B in 11/16 simulations and C in 11/16. Electron M1 accounts for 96.4% of A’s net gain over B and 91.7% of its gain over C. Case `00255` alone accounts for 40.0% of the gain over B. The table keeps every case. These short forecasts do not establish which model sustains turbulence.

### B · first fit to reach 1.4M

**25 December, 05:37 CET.** MAE beats the original MSE endpoint on all three scores with 12.5% fewer sampled examples. It improves all nine field averages on each metric against both MSE checkpoints. The first comparison matches the point on the schedule. The second asks whether the alternative already beats the final reference. Neither measures training time or autonomous physical fidelity.

| Full validation MSE ↓ | Reset | Four-step mean | +8 µs |
|---|---:|---:|---:|
| B · MAE · 1.4M | **0.00257410** | **0.00693064** | **0.01314312** |
| MSE control · 1.4M | 0.00303233 | 0.00873109 | 0.01633938 |
| B vs matched control | −15.11% | −20.62% | −19.56% |
| B wins vs matched control | 16/16 | 15/16 | 15/16 |
| MSE endpoint · 1.6M | 0.00288652 | 0.00802845 | 0.01485146 |
| B vs endpoint | −10.82% | −13.67% | −11.50% |
| B wins vs endpoint | 16/16 | 15/16 | 14/16 |

## All three · full validation at 1,200,000 targets

A (RMSE) reduced mean reset, four-step and +8 µs MSE by 16.47%, 23.22% and 24.10% versus the matched control. It won all 16 cases on each metric. A and C were within 0.2% on every score. B beat A on four-step mean in 11/16 simulations and at +8 µs in 9/16. The largest gap between any two alternative means was 2.21%, versus at least 15.66% improvement over the control. No single objective won across horizons.

C (relative L2) beat B (MAE) on reset in 11/16 simulations. B beat C on four-step mean in 12/16 and on the fourth lead in 11/16. All three alternatives improved all nine field averages on each metric against the matched MSE checkpoint.

| Full validation MSE ↓ | Reset | Four-step mean | +8 µs |
|---|---:|---:|---:|
| MSE control · 1.2M | 0.00333498 | 0.01033228 | 0.01996057 |
| A · RMSE | 0.00278565 | 0.00793326 | 0.01514938 |
| B · MAE | 0.00281279 | **0.00785719** | **0.01485061** |
| C · Relative L2 | **0.00278380** | 0.00793264 | 0.01517820 |
| A vs control at 1.2M | −16.47% | −23.22% | −24.10% |
| B vs control at 1.2M | −15.66% | −23.95% | −25.60% |
| C vs control at 1.2M | −16.53% | −23.22% | −23.96% |
| C vs B at 1.2M | −1.03% | +0.96% | +2.21% |

Against the **final 1.6M MSE model**, C has 3.56% lower reset and 1.19% lower four-step MSE. Its fourth-lead error is 2.20% higher despite winning 11/16 paired comparisons. The aggregate and case wins answer different questions.

### B · first fit to reach 1.2M

**25 December, 03:28 CET.** MAE training reached the original MSE endpoint’s short-forecast quality with **25% fewer targets** (300,000 vs 400,000 updates). Reset and four-step means were slightly lower; +8 µs differed by just 0.006%. This is a comparison of sampled targets, not elapsed time. The fits used different GPU layouts. The MAE run continues on the full schedule.

| Full validation MSE ↓ | Reset | Four-step mean | +8 µs |
|---|---:|---:|---:|
| MSE control · 1.2M | 0.00333498 | 0.01033228 | 0.01996057 |
| MSE control · 1.6M endpoint | 0.00288652 | 0.00802845 | 0.01485146 |
| B · MAE at 1.2M | 0.00281279 | 0.00785719 | 0.01485061 |
| B vs control at 1.2M | −15.66% | −23.95% | −25.60% |
| B vs control at 1.6M | −2.55% | −2.13% | −0.006% |

Against the equal-exposure checkpoint, B won 16/16 cases and all nine field averages on every metric. Against the 1.6M endpoint it won 13/16, 10/16 and 10/16 respectively. All comparisons use the same 12,144 reset and 12,096 four-step origins.

## All three fits · full validation at 1,000,000 targets

| Training loss | Reset MSE ↓ | Four-step MSE ↓ | +8 µs MSE ↓ | Change vs control · reset / mean / +8 |
|---|---:|---:|---:|---:|
| MSE control | 0.00419341 | 0.01760950 | 0.03668774 | — |
| A · RMSE | 0.00316710 | **0.01024214** | 0.02025535 | −24.47 / −41.84 / −44.79% |
| B · MAE | 0.00318658 | 0.01024308 | **0.01999554** | −24.01 / −41.83 / −45.50% |
| C · Relative L2 | **0.00312455** | 0.01031225 | 0.02086414 | −25.49 / −41.44 / −43.13% |

All three alternatives beat the matched control on each metric in all 16 cases. C cut reset MSE by 1.95% versus B, winning 13/16 cases. A and B were effectively tied on four-step mean (0.009% apart); B had 1.28% lower +8 µs error than A, winning 11/16 cases. The leading objective varies by checkpoint and horizon.

### B · first fit to reach 1M

**25 December, 02:26 CET.** At 250,000 updates of the 400,000-update schedule, B improved all nine field averages on each metric. Electron M1 accounted for 80.2% of the +8 µs improvement.

| Full validation MSE ↓ | MSE training | MAE training | Change | MAE wins |
|---|---:|---:|---:|---:|
| Reset · +2 µs | 0.00419341 | 0.00318658 | −24.01% | 16/16 |
| Four-step mean | 0.01760950 | 0.01024308 | −41.83% | 16/16 |
| Fourth lead · +8 µs | 0.03668774 | 0.01999554 | −45.50% | 16/16 |

The large +8 µs margin partly reflects a weaker control checkpoint. Between 800k and 1M, B’s fourth-lead error fell 13.6% while the control’s rose 24.9%. At the next two fixed monitors the margin narrowed again. These comparisons concern short forecasts, not autonomous transport.

The [separate 1M MSE fit](../short/README.md) had finished its shorter cosine schedule. B had 3.65% lower reset error but 6.83% higher four-step mean and 12.38% higher fourth-lead error than that endpoint. That comparison changes both training norm and schedule; the table above holds schedule fixed.

## All three fits · full validation at 800,000 targets

**25 December, 01:24 CET.** Halfway through training, all three alternatives reduced reset MSE in all 16 simulations. Each improved all nine field averages on all three metrics. The relative spread between the lowest and highest reset scores is only 0.23%. The comparison uses the same 12,144 reset and 12,096 four-step origins across all four fits.

| Training loss | Reset MSE ↓ | Four-step MSE ↓ | +8 µs MSE ↓ | Wins vs control · reset / mean / +8 |
|---|---:|---:|---:|---:|
| MSE control | 0.00453639 | 0.01520675 | 0.02937131 | — |
| A · RMSE | 0.00361689 | **0.01159441** | **0.02273586** | 16 / 16 / 16 |
| B · MAE | 0.00361417 | 0.01173702 | 0.02313308 | 16 / 15 / 15 |
| C · Relative L2 | **0.00360863** | 0.01196120 | 0.02393104 | 16 / 16 / 14 |

| Change vs MSE training | Reset | Four-step mean | +8 µs |
|---|---:|---:|---:|
| A · RMSE | −20.27% | −23.75% | −22.59% |
| B · MAE | −20.33% | −22.82% | −21.24% |
| C · Relative L2 | −20.45% | −21.34% | −18.52% |

**The mean and case wins tell different stories.** At +8 µs, A averaged 1.72% less error than B, yet B won 11 of their 16 paired comparisons. On `00255`, A scored 0.02651 and B scored 0.04779. That single difference exceeds A’s net advantage summed across all 16 cases. The four-step mean has the same reversal. We retain all cases; the small differences do not establish a winner.

## Fixed monitors · 00:22 CET, 25 December

At this update, all three fits shared the **680k-target** checkpoint. C had the lowest reset MSE, while B led on both longer horizons. The ordering changed again by 720k: C’s fourth-lead error was 0.02607 versus B’s 0.03315. A had not reached that checkpoint. These are fixed monitors, not full validation or autonomous rollouts.

| Training loss at 680k | Reset MSE ↓ | Four-step MSE ↓ | +8 µs MSE ↓ |
|---|---:|---:|---:|
| MSE control | 0.005066 | 0.016656 | 0.032422 |
| A · RMSE | 0.004214 | 0.014049 | 0.028348 |
| B · MAE | 0.004204 | **0.012443** | **0.024019** |
| C · Relative L2 | **0.004119** | 0.012989 | 0.025314 |

## B · full validation at 800,000 targets

**25 December, 00:02 CET.** B was the first fit to reach halfway. It beat the original MSE fit on all three aggregate scores.

| Full validation MSE ↓ | MSE training | MAE training | Change | MAE wins |
|---|---:|---:|---:|---:|
| Reset · +2 µs | 0.00453639 | 0.00361417 | −20.33% | 16/16 |
| Four-step mean | 0.01520675 | 0.01173702 | −22.82% | 15/16 |
| Fourth lead · +8 µs | 0.02937131 | 0.02313308 | −21.24% | 15/16 |

B’s +8 µs MSE **fell 27.0%** from 600k to 800k. Its advantage narrowed because the control improved even faster (47.6%). All nine field averages improved against the control on all three metrics at 800k. Case `00255` was the only exception at the run level: four-step mean rose 25.6% and +8 µs MSE rose 46.4% versus the control.

## All three fits · full validation through 600,000 targets

**B and C are nearly tied at 600k.** Both improved all three scores in every validation simulation versus the MSE control. C beat B by 0.93% on reset and 0.34% at +8 µs. B led by 0.01% on the four-step mean. Across the 16 paired cases C beat B in 12, 6 and 7 respectively. The small differences do not support picking a winner. These are single-seed comparisons.

| Training loss | Reset MSE ↓ | Four-step MSE ↓ | +8 µs MSE ↓ | Wins vs control · reset / mean / +8 |
|---|---:|---:|---:|---:|
| MSE control | 0.00587934 | 0.02688977 | 0.05606346 | — |
| A · RMSE | 0.00430263 | 0.01719145 | 0.03583646 | 16 / 16 / 15 |
| B · MAE | 0.00430099 | **0.01555231** | 0.03170128 | 16 / 16 / 16 |
| C · Relative L2 | **0.00426101** | 0.01555380 | **0.03159273** | 16 / 16 / 16 |

All nine field averages improved for every alternative on all three metrics at each of the first three full validations. Electron M1 accounted for 80% of B’s and 82% of C’s fourth-lead improvement at 600k.

| Change vs MSE training · reset / mean / +8 | 200k | 400k | 600k |
|---|---:|---:|---:|
| A · RMSE | −30.0 / −39.2 / −38.3% | −22.1 / −27.1 / −26.2% | −26.8 / −36.1 / −36.1% |
| B · MAE | −28.9 / −34.3 / −32.8% | −23.5 / −32.2 / −32.1% | −26.8 / −42.2 / −43.5% |
| C · Relative L2 | −29.0 / −31.6 / −28.6% | −23.6 / −26.6 / −25.1% | −27.5 / −42.2 / −43.6% |

**The margin depends on the checkpoint.** From 400k to 600k, the control’s +8 µs MSE rose from 0.05048 to 0.05606 while B’s fell from 0.03429 to 0.03170 and C’s from 0.03783 to 0.03159. At 800k the +8 µs advantage narrowed to 19.2% on the fixed monitor and 21.2% on full validation.

[Matched curves](forecasts.png) · [All scores, scopes and wins](forecasts.csv). Percentages compare equal-run standardized MSE at the same target count and scope. Full validation uses 12,144 reset and 12,096 four-step origins. The monitor samples 16 origins per simulation. The two sets overlap and are reported separately.

## B · first full validation at 200,000 targets

**MAE training beat MSE training on every metric in every validation simulation.** At 50,000 updates (12.5% of the schedule), both fits used the same 12,144 reset and 12,096 four-step origins across the same 16 simulations. Each simulation contributes equally. The full scores below use the full support rather than the smaller fixed monitors. The comparison uses the [original XXL 1.6M schedule](../progress.csv), not the shorter follow-up.

| Full validation MSE ↓ | MSE training | MAE training | Change | MAE wins |
|---|---:|---:|---:|---:|
| Reset · +2 µs | 0.01008041 | 0.00716847 | −28.89% | 16/16 |
| Four-step mean | 0.04155792 | 0.02732225 | −34.26% | 16/16 |
| Fourth lead · +8 µs | 0.08066180 | 0.05421103 | −32.79% | 16/16 |

The reset improvement ranged from 21.0% to 39.6% across runs. All nine field averages improved on all three metrics. Electron M1 accounts for 64.8% of the reset gain, 68.6% of the four-step gain and 67.9% of the fourth-lead gain. The gains do not yet establish sustained turbulence or realistic transport.

| Field | Reset change | Four-step change | +8 µs change |
|---|---:|---:|---:|
| Electron M0 | −57.22% | −55.14% | −53.95% |
| Ion M0 | −54.77% | −52.00% | −50.72% |
| Electron M1 | −25.42% | −30.92% | −29.07% |
| Ion M1 | −48.41% | −48.61% | −47.55% |
| Electron M2 parallel | −46.56% | −47.90% | −47.59% |
| Ion M2 parallel | −41.33% | −33.56% | −31.65% |
| Electron M2 perpendicular | −46.00% | −49.73% | −49.72% |
| Ion M2 perpendicular | −51.23% | −47.97% | −46.38% |
| Potential | −14.33% | −31.69% | −36.55% |

[Matched curves](forecasts.png) · [MSEs and paired wins](forecasts.csv). The CSV includes all archived MSE checkpoints; the plot shows only comparisons with a new score at the same target count and scope. Replot from the repository root with `python -m results.E5.norms.curves` in the E1 plotting environment.

## All three objectives · first matched monitor at 40,000 targets

At the first common checkpoint, **RMSE led at reset; relative L2 led on the four-step mean and fourth lead**. All three alternatives reduced the nine field averages on all three metrics versus the MSE control. This is a fixed monitor at 2.5% of the budget, not a final ranking.

| Training loss | Reset MSE ↓ | Four-step MSE ↓ | +8 µs MSE ↓ | Wins vs control · reset / mean / +8 |
|---|---:|---:|---:|---:|
| MSE control | 0.02672092 | 0.07626941 | 0.12797115 | — |
| A · RMSE | **0.02011970** | 0.05795949 | 0.09871963 | 16 / 15 / 14 |
| B · MAE | 0.02186943 | 0.05763791 | 0.09707550 | 16 / 16 / 15 |
| C · Relative L2 | 0.02092593 | **0.05495206** | **0.09079816** | 16 / 15 / 15 |

Relative L2 cut fourth-lead error by 8.02% versus RMSE and 6.47% versus MAE, winning 13/16 and 12/16 paired comparisons respectively. RMSE cut reset error by 8.00% versus MAE in the aggregate and won all 16 cases. The new fits used the same two-rank layout; the archived MSE model used four ranks.

## B and C · 80,000 targets

**Same metric, different training objectives.** Both models predict the same nine standardized fields. The [validation code](../../../e1/forecast/e5_run.py#L100-L141) squares both models' errors and weights each simulation equally. The percentage is the change in that common MSE, not a comparison of MAE with MSE. The fixed monitor uses 16 origins in each of 16 validation simulations. Full validation begins at 200k targets.

| Validation MSE ↓ | MSE training | MAE training | Change | MAE wins |
|---|---:|---:|---:|---:|
| Reset · +2 µs | 0.01605160 | 0.01287811 | −19.77% | 16/16 |
| Four-step mean | 0.05303771 | 0.04018694 | −24.23% | 15/16 |
| Fourth lead · +8 µs | 0.09656752 | 0.07388291 | −23.49% | 15/16 |

For B, all nine field averages improved again on each metric. Electron M1 reset MSE fell 13.99%, accounting for 52.9% of the total reset improvement.

C scored **0.01258531 / 0.04047105 / 0.07286619** on the same monitor. That is 21.59%, 23.69% and 24.54% below the MSE control, respectively, with 16/16 wins on each metric. C and B were much closer: C had 2.27% lower reset, 0.71% higher four-step mean and 1.38% lower fourth-lead error, with 8, 4 and 9 paired wins against B. Neither dominates at this checkpoint.

## B · 40,000-target reset by field

The first electron parallel velocity moment (M1) still dominated reset error. Its MSE fell only 6.3%, accounting for 23.5% of the aggregate reset improvement. The other eight fields improved by 29–56%.

| Field | Reset · MSE training | Reset · MAE training | Change |
|---|---:|---:|---:|
| Electron M0 | 0.00355356 | 0.00230810 | −35.05% |
| Ion M0 | 0.00532163 | 0.00376092 | −29.33% |
| Electron M1 | 0.16296437 | 0.15269334 | −6.30% |
| Ion M1 | 0.02577736 | 0.01316671 | −48.92% |
| Electron M2 parallel | 0.00498413 | 0.00238894 | −52.07% |
| Ion M2 parallel | 0.00831932 | 0.00574091 | −30.99% |
| Electron M2 perpendicular | 0.00596388 | 0.00259859 | −56.43% |
| Ion M2 perpendicular | 0.00868254 | 0.00444858 | −48.76% |
| Potential | 0.01492148 | 0.00971882 | −34.87% |

## First A attempt · stopped before training

Both ranks reported `ValueError: Nonfinite parity check`. This happened **before the first optimizer update**. It is not evidence that training diverged. The [probe](../../../e1/forecast/e5_probe.py) compares an FP32 reference on four examples with BF16 distributed gradients on two ranks. Rank zero broadcasts four numbers: the two losses, relative loss difference and gradient cosine. Both ranks check the same numbers. The failed run did not record which number was nonfinite.

- Verified the seven off-node objects and their digests. The four input records (scales, persistence, calibration and draw manifest) match B byte for byte. The worker and guard, both disks, both temporary IPs and both security groups were independently verified absent. Watchdog credentials revoked. Estimated lease cost €1.58 before tax and persistent storage.
- The [earlier eight-GPU preflight](preflight.md) used the same two-rank RMSE layout. FP32 loss **1.05813658**, BF16 loss **1.05809748**, gradient cosine **0.999989**. The first 100 timed updates and exact restart passed there.
- Reconstructed the fixed four **training** examples from version-checked field ranges and verified geometry and indices. The targets were frames 1, 2, 3 and 92 at train220 roster offsets 0, 7, 17 and 31. The 14 real snapshots include all three padded contexts. All standardized inputs and targets were finite.
- CPU FP32 diagnostic, one example at a time, no optimizer: mean RMSE **1.05813670**. All four forward outputs and parameter gradients were finite. The lowest individual field RMSE was **0.4783**, far from the smoothing scale of 10⁻⁶. The ARM CPU used seed 17 but did **not** reproduce the GPU host's initialization byte for byte. This check is not a GPU parity result.

The failure remains unexplained. Neither a hardware fault nor an unstable loss follows from the trace. A [failure-only diagnostic](../../../e1/xxl_parity.py) can report the original four values, nonfinite gradient counts, first affected parameter and FP64 norms if a future probe fails. It never repeats a forward pass, changes the thresholds or suppresses the failure. It is not installed on B or C. [Tests](../../../e1/tests/test_xxl_parity.py).

### RMSE replacement

The [replacement](https://github.com/spolu/tokamak/commit/3b3937bc055e62e7030af96ef50e9d0c6d12e9c0) started production at 18:20 CET after passing the **unchanged** parity test. Its only source change was failure reporting. All four parity statistics matched the successful eight-GPU probe exactly, including gradient cosine **0.999989**. The next update matched exactly after restore. The replacement measured 36.77 targets/s and 78.02 BF16 predictions/s in preflight. The two RMSE attempts share the original time and cost limits.

## B · MAE passed admission

The two-H100 pair trained at **36.80 targets/s** over 100 timed probe steps and scored at **77.91 BF16 predictions/s**. Checkpoint save and readback took 14.13 s. Loss difference vs FP32: **0.00719%**; gradient cosine **0.999979**. The next update matched exactly after restore. A fresh process started production at 16:53 CET. All run-level step-zero validation errors matched the archived XXL 1.6M MSE model. Compare only like-for-like validation MSE, never raw optimizer losses.

## C · Relative L2 passed admission

The original dispatcher halted after the first A attempt failed. The new watcher acquired a pair and production started at 18:03 CET. Preflight measured 36.76 targets/s and 78.16 BF16 predictions/s, with gradient cosine **0.999983** and an exact next update after restore. All three active fits matched the original seed-17 initialization, global draws and step-zero monitor. Their scales, calibration, persistence and draw manifests were byte-identical.
