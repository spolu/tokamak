# XL batch comparison · interim observations

Historical notes from 25 December, newest first. Each entry describes only the checkpoints available at the time. The [final comparison](README.md) supersedes these updates; the linked curves and tables now include both endpoints.

**B8 at 2.8M · 25 December, 23:35 CET.** This is the first full B8 validation that beats the B4 endpoint on all three forecast measures. B8 used 29.5% more optimizer time on the same number of GPUs. It reduced reset MSE by 9.1%, four-step MSE by 16.2% and +8 µs MSE by 19.6%, winning 16, 16 and 15 of the 16 paired comparisons. All nine field averages improved on each measure. Electron M1 accounted for 85.2% of the net +8 µs improvement. This is not a terminal score or evidence of better autonomous transport.

**B4 complete · 25 December, 22:30 CET.** The 400k-update checkpoint minimized full reset validation MSE and supplied all 32 terminal trajectories. We checked all 958 B4 object versions and sizes against the worker ledger, verified every score, all 40 checkpoint links and the per-run physics reports, and reproduced the warm screen. B8 is still training. No B8 terminal physics yet.

### B4 improves warm forecasts but loses cold transport

Against the original [XL 1.6M MSE fit](../endpoints/README.md), relative L2 reduced full reset, four-step and +8 µs MSE by 12.3%, 14.2% and 11.8%. Warm radial flux error fell from 21.4% to 14.6%, and whole-grid passes rose from 0 to 7. Both use batch four and seed 17; the original had two ranks rather than four. The new fit still fails the warm eligibility screen.

| B4 relative L2 | Grid passes | ≥ half flux | Inward | Median flux ratio | Complete profiles | Radial flux error |
|---|---:|---:|---:|---:|---:|---:|
| Cold · 800–998 µs | 8/16 | 15/16 | 1/16 | 1.125 | 15/16 | 32.3–36.1% bounds |
| Cold · final | 7/16 | 9/16 | 7/16 | 0.864 | 15/16 | 38.2–49.5% bounds |
| Warm · final | 7/16 | 16/16 | 0/16 | 0.925 | 16/16 | 14.6% |

All 16 separatrix turbulent particle fluxes were measurable in every window. The cold final median hides seven nearly extinguished, slightly inward forecasts: six between −0.68% and −0.16% of the positive reference, plus `00255` at −4.65%. The original MSE fit had zero reversals and reached half flux in 15/16. No B4 relative L2 run passed the grid limits over its entire cold trajectory. All 21 warm power checks passed.

For `00255`, nonpositive ion density blocks the ion-temperature hole statistic in both cold windows. Its radial flux profile also lacks cells 1–10 and 34. The bounds above cover all nonnegative completions of the missing profile error; no 15-run median was substituted. All 12,640 cold and 1,600 warm predictions completed without a numerical stop.

### Full validation

| Fit | Updates | Targets | Optimizer min | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|---:|
| B4 · terminal | 400k | 1.6M | 294.37 | 0.002970 | 0.008413 | 0.016090 |
| B8 · matched exposure | 200k | 1.6M | 217.84 | 0.003516 | 0.010973 | 0.021253 |
| B8 | 300k | 2.4M | 326.97 | 0.002881 | 0.008587 | 0.016838 |
| B8 · latest full | 350k | 2.8M | 381.37 | 0.002700 | 0.007051 | 0.012933 |

At equal **350k updates**, B8 beat B4 by 12.21%, 12.12% and 10.73% on reset, four-step mean and fourth lead respectively, with 16, 15 and 14 wins. B8 had twice the training examples and 48.3% more optimizer time.

At 1.6M targets, B4 won all three metrics in all 16 cases. B8 had half as many updates and was midway through cosine decay. At 2.4M, B8 beat terminal B4 on reset by 3.0% (15/16 wins) but trailed by 2.1% on the four-step mean and 4.7% at +8 µs (8/16 and 6/16 wins). At equal 300k updates, B8 won all three in all 16 cases.

B4 full training reset MSE was 0.002746 (validation/train 1.081×). In its last 50k updates, reset improved 3.4% while +8 µs error rose 11.1%. Electron M1 accounted for 98.6% of that net increase. We did not replace the endpoint with a better rollout checkpoint.

[![Matched updates and exposure](progress.png)](progress.png)

[Measurements](progress.csv) · [Paired comparisons](matched.csv)

## Earlier checkpoints

**Full validation · 25 December, 21:27 CET.** At 250k updates, B8 beat B4 on all three metrics in all 16 cases. But B8 took 49% more optimizer time. In the latest available full scores, B4 at 350k updates beat B8 at 250k on every metric in every case, despite taking 15 fewer optimizer minutes. B4 is also further through its learning-rate decay. Neither fit has reached its terminal checkpoint.

| Full validation | Updates | Targets | Optimizer min | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|---:|
| B4 | 250k | 1M | 183.18 | 0.003659 | 0.011111 | 0.021259 |
| B8 | 250k | 2M | 272.34 | 0.003196 | 0.009357 | 0.017719 |
| B4 | 350k | 1.4M | 257.22 | 0.003075 | 0.008024 | 0.014487 |

| B8 change vs B4 | Reset | Four-step | +8 µs | B8 wins, out of 16 |
|---|---:|---:|---:|---:|
| Full · 250k updates each | −12.67% | −15.79% | −16.65% | 16 / 16 / 16 |
| Full · 250k B8 vs 350k B4 | +3.91% | +16.62% | +22.31% | 0 / 0 / 0 |
| Monitor · about 272 optimizer minutes each | +6.06% | +19.87% | +25.71% | 0 / 0 / 1 |

The last row uses the same fixed windows, not full validation. B4 at 370k updates took 272.10 minutes vs 272.34 minutes for B8 at 250k. At equal updates, electron M1 accounts for 82.1% of B8’s net +8 µs gain. Against B4 at 350k it accounts for 77.1% of the net +8 µs penalty. The latest shared full exposure is still 1.2M targets.

**Full validation · 25 December, 20:25 CET.** At nearly the same optimizer time on four H100s each, B4 now has lower reset MSE in all 16 cases. B8 has a slightly lower four-step mean and 4.47% lower +8 µs MSE, but wins only 8/16 cases at that lead. No clear winner at similar compute. Neither endpoint has been evaluated yet.

| Full validation | Updates | Targets | Optimizer min | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|---:|
| B4 | 300k | 1.2M | 220.18 | 0.003323 | 0.011001 | 0.022249 |
| B8 | 200k | 1.6M | 217.84 | 0.003516 | 0.010973 | 0.021253 |

| B8 change vs B4 | Reset | Four-step | +8 µs | B8 wins, out of 16 |
|---|---:|---:|---:|---:|
| About 219 optimizer minutes | +5.81% | −0.26% | −4.47% | 0 / 6 / 8 |
| Same 1.2M targets | +21.33% | +15.98% | +9.06% | 0 / 2 / 4 |
| Same 200k updates | −16.59% | −17.67% | −17.01% | 16 / 15 / 14 |

The near-time pair differs by 1.06% in optimizer time. At +8 µs, case `00253` alone accounts for 81.6% of the net B8 gain (0.023128 → 0.010134). B4’s +8 µs error rose 4.66% from 1M to 1.2M targets even as its reset error fell. These are individual checkpoints, not a trend estimate.

At the same 1.2M examples B4 wins every field average on each metric. B8 uses 25.8% less optimizer time, but has taken half as many updates. At the same 200k updates, B8 uses 49.0% more optimizer time and twice the samples. B4 has won reset in every simulation at every shared full exposure so far (400k, 800k, 1.2M); B8 has done the same at every shared full update count (50k, 100k, 150k, 200k).

**Full validation · 25 December, 19:23 CET.** At 150k updates, B8 beat B4 on all three metrics in all 16 simulations. At 800k examples the comparison reversed: B4 won reset in 16/16 and both rollout measures in 15/16. Neither comparison holds training time constant. B8 used 49.5% more optimizer time for the same updates but 25.5% less for the same number of examples.

| Full validation | Updates | Targets | Optimizer min | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|---:|
| B4 | 150k | 600k | 109.27 | 0.004908 | 0.017827 | 0.035734 |
| B8 | 150k | 1.2M | 163.39 | 0.004032 | 0.012759 | 0.024265 |
| B4 | 200k | 800k | 146.21 | 0.004216 | 0.013329 | 0.025610 |
| B8 | 100k | 800k | 108.87 | 0.004826 | 0.017434 | 0.034430 |

| B8 change vs B4 | Reset | Four-step | +8 µs | B8 wins, out of 16 |
|---|---:|---:|---:|---:|
| Same 150k updates | −17.86% | −28.43% | −32.10% | 16 / 16 / 16 |
| Same 800k targets | +14.47% | +30.80% | +34.44% | 0 / 1 / 1 |

Electron M1 accounts for 87.1% of the net +8 µs gain at equal updates and 85.9% of the net penalty at equal exposure. The larger batch and √2 learning-rate increase did not recover B4’s sample efficiency at either shared full evaluation. Both fits are still training. No autonomous rollouts yet.

**Full validation · 25 December, 18:20 CET.** At equal exposure B4 leads. At equal optimizer updates B8 leads. The closest pair in optimizer time differs by only 24 seconds on four GPUs per fit: B8 has 1.7% lower reset MSE and 3.7% lower fourth-step MSE. That time comparison is descriptive, not a selection rule.

| Full validation | Updates | Targets | Optimizer min | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|---:|
| B4 | 100k | 400k | 72.39 | 0.005868 | 0.019606 | 0.037313 |
| B8 | 50k | 400k | 54.30 | 0.006239 | 0.022465 | 0.043228 |
| B4 | 150k | 600k | 109.27 | 0.004908 | 0.017827 | 0.035734 |
| B8 | 100k | 800k | 108.87 | 0.004826 | 0.017434 | 0.034430 |

| B8 change vs B4 | Reset | Four-step | +8 µs | B8 wins, out of 16 |
|---|---:|---:|---:|---:|
| Same 400k targets | +6.32% | +14.59% | +15.85% | 0 / 4 / 5 |
| Same 100k updates | −17.76% | −11.08% | −7.73% | 16 / 14 / 14 |
| About 109 optimizer minutes | −1.69% | −2.20% | −3.65% | 13 / 11 / 10 |

At 400k examples, B8 used 25% less optimizer time. B4 had lower reset MSE in all 16 simulations and on all nine field averages. Electron M1 accounts for 90.5% of B8’s net +8 µs error increase. At 100k updates, B8 used twice the examples and 50% more optimizer time. Its +8 µs advantage narrowed from 35.4% at 50k updates to 7.7%. The near-time comparison excludes scoring and storage; elapsed times through those scores were 122.36 min for B4 and 117.69 min for B8. Both fits are still training. No autonomous physics yet.

**First full validation · 25 December, 17:18 CET.** After 50,000 updates (12.5% of the planned budget), B8 has lower error on all three measures. It processed twice as many examples and used 51% more optimizer time. These scores do not compare equal exposure or establish sustained transport.

| At 50k updates | Targets | Training min | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| B4 | 200k | 35.9 | 0.008090 | 0.033047 | 0.066948 |
| B8 | 400k | 54.3 | 0.006239 | 0.022465 | 0.043228 |
| B8 change | | | −22.88% | −32.02% | −35.43% |
| B8 wins | | | 16/16 | 15/16 | 14/16 |

**Equal exposure:** at 320k targets the fixed-window monitor shows B8 reset MSE 6.51% higher, but +8 µs MSE 9.44% lower. B8 wins only 6/16 cases at that lead. The full 400k comparison above uses all eligible windows.

**First comparison · 25 December, 16:26 CET.** At 10k updates B8 has lower error on all three metrics. At 80k examples B4 has lower error on all three. B8 took 648 seconds of optimizer time to process 80k examples, versus 861 seconds for B4. This is the first **fixed-window monitor** comparison: 16 windows in each of 16 validation simulations. Neither full validation nor autonomous physics was available at that point.

| Schedule | Updates | Examples | Reset MSE | Four-step MSE | +8 µs MSE |
|---|---:|---:|---:|---:|---:|
| B4 | 10k | 40k | 0.022315 | 0.057768 | 0.096409 |
| B8 | 10k | 80k | 0.017297 | 0.050670 | 0.088573 |
| B4 | 20k | 80k | 0.013669 | 0.041811 | 0.074304 |

At equal updates, B8 reduced reset MSE by 22.5% and +8 µs MSE by 8.1% (16/16 and 12/16 wins). At equal exposure, B8 increased reset MSE by 26.5% and +8 µs MSE by 19.2% (0/16 and 1/16 wins). The exposure comparison uses the same training prefix but different positions on the schedule.
