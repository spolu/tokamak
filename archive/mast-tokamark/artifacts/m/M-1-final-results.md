# M-1 · GRU + Fourier had the lowest profile error; the spatial comparison stayed unresolved

13 December 2026 · All 20 fits verified · Four H100s released

**GRU + Fourier (B) scored 0.41176, 7.16% below the archived past-only Wide24 score of 0.44352.** It beat stacked history on all five seeds and temporal attention with the same Fourier mixer on four. This was a secondary comparison. Compared with Wide24, all four new models also received more history and magnetic data, used two auxiliary losses and forecast all leads directly.

**The primary comparison has no winner.** With temporal attention fixed, Fourier (C) had lower mean profile error, but spatial attention (D) won three of five seeds. The paired interval favored C; the prespecified rule also required four seed wins. Neither model qualified. That does not establish equivalence.

## Forecasts with past-only actuators

All models used 5,641 training shots, 100 selection shots and 1,257 separate validation shots for reporting, with ten windows per shot. Scores are mean normalized root mean square error (NRMSE) ± sample SD across matched seeds 17–21. Lower is better. The 2,004 official temporal test shots remain sealed.

| Model | All windows | Observed origin | Ten observed frames | Change vs Wide24 |
|---|---:|---:|---:|---:|
| Archived Wide24 | 0.44352 ± 0.00126 | 0.30699 | — | — |
| A · Stacked history + Fourier | 0.41472 ± 0.00096 | 0.28269 | 0.27538 | −6.49% |
| B · GRU + Fourier | 0.41176 ± 0.00208 | 0.28010 | 0.27289 | −7.16% |
| C · Temporal attention + Fourier | 0.41518 ± 0.00492 | 0.28246 | 0.27520 | −6.39% |
| D · Temporal + spatial attention | 0.41620 ± 0.00227 | 0.28289 | 0.27579 | −6.16% |

All four beat Wide24 on all five seeds. B minus Wide24 was −0.03176 [−0.03443, −0.02898]; B still lost on 192/1,257 individual shots. On the 10,177 windows with an observed origin, B reduced NRMSE by 8.76%. The ten-frame subset keeps 8,646 windows from 1,244 shots with each signal observed somewhere at every historical frame, not necessarily at every channel.

| Candidate − reference | Δ NRMSE [95% interval] | Candidate seed wins | Shots worse |
|---|---:|---:|---:|
| D − C · primary | +0.00102 [+0.00028, +0.00178] | 3/5 | 662 |
| C − A | +0.00046 [−0.00014, +0.00108] | 3/5 | 667 |
| C − B | +0.00342 [+0.00261, +0.00424] | 1/5 | 797 |
| B − A | −0.00296 [−0.00378, −0.00216] | 5/5 | 477 |

The D − C differences were +0.00526, +0.00758, −0.00186, −0.00550 and −0.00037. The first two losses for D outweighed its three smaller wins. We averaged errors across seeds within discharges, then resampled paired discharges 10,000 times. Intervals describe shot variation conditional on these fits, not the uncertainty of retraining. The observed-origin and full-history intervals both included zero: +0.00043 [−0.00021, +0.00112] and +0.00059 [−0.00004, +0.00120].

**Timing of the first target matters.** We excluded actuator values and availability at and after the archived cut. The first profile target nevertheless precedes that cut in 3,897 windows from 1,093 shots. D − C was −0.00012 [−0.00079, +0.00055] there and +0.00123 [+0.00029, +0.00220] on the other 8,673 windows. B scored 0.28021 and 0.44467, respectively. These cohorts differ in support; this is not a controlled latency experiment or a live forecast guarantee.

### Native errors

Each entry is temperature RMSE in eV / density RMSE in units of 10¹⁸ on the release scale. We pooled valid measurements per seed, then averaged RMSEs. Change errors pool all leads but require an observation at each endpoint (8,976,186 pairs per signal). The changing measurement support means the columns need not increase monotonically.

| Model | 5 ms | 25 ms | 50 ms | Change |
|---|---:|---:|---:|---:|
| A | 117.5 / 2.29 | 105.8 / 3.49 | 150.6 / 4.75 | 90.0 / 3.79 |
| B | 117.0 / 2.29 | 104.9 / 3.46 | 149.1 / 4.73 | 89.6 / 3.78 |
| C | 117.2 / 2.28 | 105.3 / 3.49 | 150.6 / 4.79 | 90.5 / 3.81 |
| D | 117.7 / 2.27 | 105.8 / 3.51 | 150.6 / 4.79 | 90.8 / 3.82 |

## Heating: the best profile model still missed starts

At 1.15 ± 0.02 m, 67 of 72 sustained starts crossed three baseline SDs for two successive frames. Misses and false alarms are mean counts per seed among 67 arrivals and five nonarrivals. Peak error uses all 72 shots. The two isolated pulses remain separate; no timing estimate.

| Model | Peak MAE ± seed SD (eV) | Peak bias (eV) | Misses | False alarms |
|---|---:|---:|---:|---:|
| Archived Wide24 | 150.8 ± 15.4 | −145.0 | 14.2 | 1.0 |
| A | 145.9 ± 14.0 | −141.6 | 14.8 | 1.0 |
| B | 149.6 ± 12.0 | −147.0 | 17.0 | 0.8 |
| C | 142.9 ± 13.8 | −140.1 | 15.0 | 1.0 |
| D | 139.6 ± 12.6 | −137.3 | 12.8 | 1.0 |

B's peak MAE difference versus Wide24 was −1.2 [−9.9, +7.1] eV. D reduced peak MAE versus C by 3.3 [0.5, 6.1] eV. On the 45 arrivals detected by both models on every seed, timing MAE was 6.71 ms for D versus 7.69 ms for C: D − C = −0.98 [−1.69, −0.29] ms. At two and four SDs the differences were −0.89 [−1.75, −0.16] ms (57 shots) and −1.06 [−1.55, −0.65] ms (31). Misses never count as zero error.

These exploratory averages do not establish sub-frame timing resolution at 5 ms cadence. The cohort selects realized onsets retrospectively. All models strongly underestimated peak heating. A lower forecast error does not identify a transport law.

## What the models reconstructed

**Evicted measurements.** We scored only deliberately hidden, previously finite readings at all ten historical prefixes: 2.07–2.13 million values per seed across ten families. Within each family, compute training-standardized RMSE per shot, then average across shots and seeds. Masks matched across models within seed. Last-retained uses earlier readings or the training mean. Spatial interpolation uses retained radii in that frame, with last-retained fallback for an empty frame.

| Signal | Last retained | Spatial interpolation | A | B | C | D |
|---|---:|---:|---:|---:|---:|---:|
| Temperature | 0.5620 | 0.2430 | 0.2410 | 0.2415 | 0.2401 | 0.2232 |
| Density | 0.5006 | 0.1806 | 0.1842 | 0.1801 | 0.1832 | 0.1712 |
| Flux loops | 0.3640 | — | 0.1434 | 0.1390 | 0.1358 | 0.1368 |
| Measured plasma current | 0.3105 | — | 0.1223 | 0.1092 | 0.1073 | 0.1107 |

D lowered temperature and density error by 8.2% and 5.2% versus interpolation, winning five and four panels respectively. This advantage in filling gaps did not translate into the lowest clean forecast error. All four beat last-retained on average for each of the eight magnetic sensor families. Sensor index is not a spatial coordinate.

**Magnetic equilibrium.** Clean inputs, 9,438 labeled origins in 1,248 shots. EFIT supplied labels only. The mean and ridge references use 42,002 labeled training origins; ridge uses only the current sensor bin and availability. Relative L2 errors use the full 65 × 65 flux map and its physical-spacing gradient. We took medians within each discharge, averaged those across seeds and took the median over discharges.

| Method | Field | Gradient | Axis error (cm) | Closed contour | Boundary error (cm) |
|---|---:|---:|---:|---:|---:|
| Training mean | 24.10% | 43.76% | 6.43 | 100.0% | 8.45 |
| Sensor ridge | 3.36% | 3.09% | 1.51 | 74.0% | 1.57 |
| A | 3.50% | 5.68% | 1.08 | 76.7% | 2.07 |
| B | 3.27% | 5.56% | 1.04 | 80.3% | 1.66 |
| C | 3.10% | 4.90% | 1.01 | 73.1% | 1.96 |
| D | 3.26% | 4.94% | 1.07 | 68.1% | 2.00 |

We extracted the outermost closed contour at predicted signed flux span enclosing the predicted axis. Boundary errors use symmetric nearest-segment distances on just **3,569 origins from 1,200 shots** where every method and seed succeeded. Failures for A–D totaled 10,989, 9,294, 12,703 and 15,058 out of 47,190 origin–seed predictions per model. Ridge failed on 2,452 of 9,438 origins. The constant mean always closed but had poor geometry.

C had the smallest field and axis errors. Ridge had the smallest gradient error and the smallest boundary error on common successes. Even B lacked a usable closed contour about one time in five. The results do not support unconditional use of predicted surfaces in a conservation calculation. Agreement with archived EFIT is not independent physical validation.

## Training and verification

All models used ten 5 ms Thomson frames, trailing magnetic sensor summaries and past-only actuators. Each predicted ten leads directly. Only B used recurrence, while reading the history. All shared forecast, evicted-measurement and equilibrium losses with weights 1, 0.25 and 0.25. We selected checkpoints on clean profile NRMSE. The measured budget admitted 30 epochs with patience eight, not the proposed 50 epochs or the future-record comparison.

| Model | Parameters | H100 ms/update | Peak GB | Epochs | Training h |
|---|---:|---:|---:|---:|---:|
| A | 844,848 | 107.9 | 20.56 | 150 | 1.00 |
| B | 842,928 | 194.3 | 23.30 | 148 | 1.75 |
| C | 843,120 | 220.7 | 24.05 | 139 | 1.88 |
| D | 843,312 | 290.2 | 26.54 | 140 | 2.45 |

Median of 100 synchronized updates, batch 256. The 1,000-window validation pass took 0.20, 0.27, 0.39 and 0.50 s respectively, including scoring; these are not single-window latency measurements. Seven fits stopped early. Across 577 epochs and 127,517 updates, training took 7.079 H100-hours. **Total allocation: 8.446 of 12 hours** including acquisition, setup, profiling, transfers and teardown. No extra fits. The longest fit used 32 minutes.

We verified all five files per fit, selected epochs, stopping and matching eviction masks. Independent forecast rescores reproduced stored metrics. CPU checkpoint replay matched event arrival errors. A separate calculation reproduced all 64 published paired estimates and intervals from private per-shot scores. All four hosts stopped with protection restored, temporary IPs released and persistent disks retained by 20:07 CET. Scoring finished at 20:10.

[Plan](https://github.com/spolu/tokamak/blob/main/M_EXPERIMENTS.md) · [Forecasts and intervals](https://github.com/spolu/tokamak/blob/main/artifacts/m/M-1-scores.json) · [Reconstruction metrics](https://github.com/spolu/tokamak/blob/main/artifacts/m/M-1-reconstruction.json) · [Research paper](https://github.com/spolu/tokamak/blob/main/report/mast-forecasting.pdf)
