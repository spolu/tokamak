# D2.2 had the lowest mean forecast error

**D2.2 beat M-1D by 1.72% on average and won all three seeds.** It predicts magnetic geometry early but still forecasts temperature and density directly.

| Profile error ↓ | C · Fourier | D · Attention |
|---|---:|---:|
| M-1 baseline | 0.41355 | 0.41721 |
| .0 Scale | 0.41125 | 0.41284 |
| .2 Early magnetic prediction | 0.41155 | **0.41003** |
| .3 Flux surfaces | **0.41061** | 0.41166 |
| .1 Thermodynamics | 0.44625 | 0.44167 |
| .4 Shell balance | 0.44776 | 0.45004 |
| .5 Conduction | 0.44896 | 0.45238 |

Against D2.0, early magnetic prediction cut error **0.68%**, winning 2/3 seeds. The 95% interval for the reduction was 0.00164–0.00392 NRMSE across 1,257 shots. It does not measure retraining uncertainty.

**Keep the direct forecast.** The thermodynamic decoder hurt both models on every seed. Shell balance did not recover the loss. Adding conduction raised mean error by 0.27% for C and 0.52% for D vs .4. Both intervals include zero.

36/36 fits verified. All four H100s released. **34.68 GPU-hours, about €99 compute.** The 2,004 test shots remain sealed.

## Verification and secondary results

[Paper, page 4](../../report/mast-forecasting.pdf#page=4) · [Forecast scores](CD2-scores.json) · [Reconstruction](CD2-reconstruction.json) · [Design](../../M_EXPERIMENTS.md) · [Protocol](CD2-protocol.md) · [Three-seed amendment](CD2-resume-timing.md) · [Reproduction](README.md)

### What the ranking means

- **Best mean, not a decisive architecture win.** D2.2 beat the matched C2.2 control by 0.37% (2/3 seeds). The best Fourier variant, C2.3, beat M-1C by 0.71% (2/3 seeds). It finished only 0.00058 behind D2.2 and used 19% less training time. That comparison selects the best stage in each family after seeing validation results. It does not isolate the mixer.
- **The best model changes with input quality.** C2.0 had the lowest error with an observed starting profile or a complete history. D2.2 had the lowest mean over all windows and the lowest heating peak MAE, but still missed 14.7 of 67 observed arrivals per seed.
- **Geometry helps some tasks, not all.** Moving D’s magnetic prediction to block 2 and penalizing axis errors improved the forecast but reduced the share of closed contours from 77.8% to 63.4%. Sharing features along predicted surfaces improved closure for both families, yet reduced forecast error on only one seed each.
- **The main loss came before conservation.** Relative to .3, the .1 decoder increased C and D errors by 8.68% and 7.29%. The penalty was largest on shots with verified SI density units (+12.08% and +9.80%), but also affected direct fallback (+4.11% and +3.91%). The model jointly changes the latent variables, output mapping and measurement residual. This does not isolate positivity.
- **Numerical balance is not evidence of physical heat flow.** Shell updates covered 32–35% of windows. The maximum relative balance error was below 1.2 × 10⁻⁶, but the learned transfers, residuals and sources are not uniquely determined. No result here establishes nonlocal heat transport.

### Matched comparisons

We trained on 5,641 shots, selected checkpoints on 100 validation shots and scored all 12,570 windows from the other 1,257. We averaged seed-specific errors within each discharge before 10,000 paired whole-shot resamples. Intervals describe shot variation conditional on the trained fits. This exploratory screen has no multiplicity correction or five-seed decision rule.

Every row uses seeds 17–19, including the archived M-1C/D references. M-1 used up to 30 epochs versus 26 here, so the scale comparison does not isolate model size. Later comparisons keep the ceiling fixed. Each stage adds to the design, not to the previous fit’s weights.

Negative D − C favors D. The last column subtracts the preceding D − C gap from the current one. At .0 the predecessor is M-1. Each stage link gives changes within both families, seed spread, sample counts and failures.

| Stage | D − C [95% interval] | D wins | Change in D − C [95% interval] |
|---|---:|---:|---:|
| [.0 Scale](CD2-scale-results.md) | +0.00159 [+0.00068, +0.00248] | 1/3 | −0.00207 [−0.00360, −0.00058] |
| [.2 Early magnetic prediction](CD2-geometry-results.md) | −0.00152 [−0.00262, −0.00046] | 2/3 | −0.00311 [−0.00430, −0.00193] |
| [.3 Flux surfaces](CD2-flux-results.md) | +0.00104 [+0.00020, +0.00188] | 0/3 | +0.00256 [+0.00136, +0.00375] |
| [.1 Thermodynamics](CD2-thermo-results.md) | −0.00459 [−0.00931, −0.00166] | 3/3 | −0.00563 [−0.01048, −0.00244] |
| [.4 Shell balance](CD2-shells-results.md) | +0.00228 [−0.00048, +0.00537] | 1/3 | +0.00687 [+0.00213, +0.01431] |
| [.5 Conduction](CD2-conduction-results.md) | +0.00342 [+0.00090, +0.00570] | 0/3 | +0.00114 [−0.00390, +0.00482] |

### Forecasts and reconstruction

Observed origin: 10,177 windows on 1,257 shots. Complete history: 8,646 windows on 1,244 shots. Peak MAE, misses and false alarms use 72 sustained starts (67 arrivals, five nonarrivals) and the original three-SD threshold. Counts are seed means. Closure counts how often a predicted boundary closed at 9,438 labeled origins in 1,248 shots. It does not measure boundary accuracy. We compare boundary positions with archived equilibrium reconstructions only when both models close contours across all matched seeds.

| Model | NRMSE ± seed SD | Observed | Complete | Peak MAE (eV) | Misses | False alarms | Closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| M-1C | 0.41355 ± 0.00467 | 0.28171 | 0.27470 | 139.8 | 14.7 | 1.0 | 74.1% |
| M-1D | 0.41721 ± 0.00206 | 0.28257 | 0.27566 | 145.2 | 14.3 | 1.0 | 68.0% |
| C2.0 | 0.41125 ± 0.00151 | 0.27657 | 0.26966 | 146.2 | 13.7 | 1.0 | 73.1% |
| D2.0 | 0.41284 ± 0.00402 | 0.27863 | 0.27192 | 140.0 | 14.7 | 1.3 | 77.8% |
| C2.2 | 0.41155 ± 0.00038 | 0.27844 | 0.27151 | 146.3 | 18.0 | 1.0 | 63.4% |
| D2.2 | 0.41003 ± 0.00193 | 0.27816 | 0.27106 | 134.4 | 14.7 | 0.7 | 63.4% |
| C2.3 | 0.41061 ± 0.00242 | 0.27786 | 0.27090 | 142.6 | 15.0 | 0.7 | 68.6% |
| D2.3 | 0.41166 ± 0.00351 | 0.27980 | 0.27276 | 149.0 | 16.3 | 1.0 | 67.4% |
| C2.1 | 0.44625 ± 0.00392 | 0.30545 | 0.29247 | 166.0 | 14.3 | 0.3 | 69.0% |
| D2.1 | 0.44167 ± 0.00262 | 0.29944 | 0.28604 | 172.3 | 20.7 | 1.0 | 84.8% |
| C2.4 | 0.44776 ± 0.00046 | 0.30660 | 0.29512 | 174.7 | 16.0 | 1.0 | 74.6% |
| D2.4 | 0.45004 ± 0.00564 | 0.31148 | 0.30130 | 165.4 | 12.7 | 0.7 | 73.9% |
| C2.5 | 0.44896 ± 0.00056 | 0.30605 | 0.29472 | 184.0 | 20.0 | 1.0 | 71.7% |
| D2.5 | 0.45238 ± 0.00141 | 0.31072 | 0.29898 | 180.8 | 17.7 | 1.0 | 71.4% |

D2.2 at 50 ms: temperature RMSE 149.4 eV, density RMSE 4.74 × 10¹⁸ in archived units. The first target precedes the actuator cutoff in 3,897 windows. D2.2 scored 0.27793 there and 0.44293 on the remaining 8,673. Past-only actuator access does not establish real-time performance. [Scores](CD2-scores.json) include all ten leads, changes, seed-level errors, timing on common detections, separate isolated events and route-specific errors. [Reconstruction](CD2-reconstruction.json) includes evicted readings, field and gradient errors, axis location, failed contours and boundary distances on common successes.

### Compute and integrity

Training hours and the fit ledger sum three seeds per variant. Throughput uses actual training time. Peak allocated GB comes from the full-batch H100 probes. The ledger includes selection, checkpointing and reporting; it is part of the allocation, not an additional charge.

| Model | Parameters | Epochs | Training h | Windows/s | Peak GB | Fit ledger h |
|---|---:|---:|---:|---:|---:|---:|
| C2.0 | 3,030,480 | 78 | 2.38 | 512.7 | 42.28 | 2.432 |
| D2.0 | 3,030,864 | 78 | 3.08 | 396.7 | 48.88 | 3.132 |
| C2.2 | 3,030,480 | 77 | 2.38 | 506.6 | 42.29 | 2.419 |
| D2.2 | 3,030,864 | 78 | 3.07 | 398.3 | 48.89 | 3.116 |
| C2.3 | 3,040,848 | 77 | 2.49 | 485.3 | 43.18 | 2.527 |
| D2.3 | 3,041,232 | 78 | 3.21 | 380.8 | 49.78 | 3.261 |
| C2.1 | 3,041,312 | 70 | 2.28 | 481.6 | 43.23 | 2.317 |
| D2.1 | 3,041,696 | 78 | 3.20 | 382.3 | 49.83 | 3.248 |
| C2.4 | 3,056,866 | 78 | 2.54 | 480.8 | 43.55 | 2.584 |
| D2.4 | 3,057,250 | 75 | 3.11 | 377.8 | 50.14 | 3.161 |
| C2.5 | 3,056,930 | 78 | 2.56 | 477.3 | 43.59 | 2.603 |
| D2.5 | 3,057,314 | 78 | 3.21 | 380.3 | 50.19 | 3.265 |

- 923 epochs, 203,983 AdamW updates, four early stops, no failed fits. The switch from five to three seeds preserved 18 complete epochs and 3,978 updates. Seeds 20 and 21 never started.
- Training 33.511 h; fit ledger 34.064 h; total allocation 34.680 h including initial startup, profiling, interruption, retrieval and release. Reservation 42.699 h. Longest fit 66.6 minutes. At €2.8665/H100-hour, estimated compute €99.41 excluding storage and network.
- All four workers exited successfully. Last release: 14 December 2026 at 06:41:47 CET. All four hosts stopped and protected without public IPs. Persistent disks retained. No queued expansion.
- Verified all checkpoints, optimizer steps, selection curves, prediction and reconstruction hashes, matching corruption panels, route masks and allocation records. Recomputed all 240 paired intervals from private per-shot errors. Six archived M-1 reference fits reverified separately. No raw arrays, per-shot predictions or checkpoints published.
- Sealed amendment SHA-256: `3317beb54f023061c91d22936f944ca3b0649ac550f2857736912403beb031ec`.
