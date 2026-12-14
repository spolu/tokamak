# Sharing information along magnetic surfaces gave no consistent gain

**D2.2 still has the lowest mean error in this screen: 0.41003.** Adding surface connections raised D’s forecast error by 0.40%. C’s mean error fell 0.23%, but only seed 19 improved.

| Profile error ↓ | M-1 | Geometry (.2) | Surfaces (.3) | Change vs .2 | Wins vs .2 |
|---|---:|---:|---:|---:|---:|
| C · Fourier | 0.41355 | 0.41155 | **0.41061** | −0.23% | 1/3 |
| D · Attention | 0.41721 | **0.41003** | 0.41166 | +0.40% | 1/3 |

C2.3 beat D2.3 on all three seeds by **0.25% on average**. Two wins were tiny. The mean gap was 0.00104 NRMSE (95% interval: 0.00020–0.00188 across 1,257 validation shots, not across retraining runs).

D’s heating peak error rose from 134.4 to 149.0 eV, worse on all three seeds.

**Next:** does enforcing positive density and thermal energy help? Results expected around 04:00 CET.

## Verification and secondary results

Both models add the same [predicted flux-surface context](CD2-protocol.md) to blocks 3–6. Compare against [early magnetic prediction alone](CD2-geometry-results.md). Each fit starts from scratch. No archived equilibrium enters the forecast. All 12,570 windows count.

| NRMSE difference | Mean | 95% paired shot interval | SD across seeds | Negative seeds |
|---|---:|---:|---:|---:|
| C2.3 − C2.2 | −0.00094 | [−0.00165, −0.00022] | 0.00247 | 1/3 |
| D2.3 − D2.2 | +0.00162 | [+0.00083, +0.00241] | 0.00451 | 1/3 |
| D2.3 − C2.3 | +0.00104 | [+0.00020, +0.00188] | 0.00169 | 0/3 |
| Change in D − C | +0.00256 | [+0.00136, +0.00375] | 0.00308 | 0/3 |

D2.3 − C2.3 by seed: +0.000113, +0.002992, +0.000027. Seeds 17–19 averaged within shot before 10,000 paired whole-shot resamples. Against the smaller M-1 models, C2.3 and D2.3 reduced mean error by 0.71% and 1.33%, respectively. The 26 vs 30 epoch caps differ. Independently reproduced all 120 intervals through this stage. Descriptive validation, not an official test result.

| Model | NRMSE seed SD | Observed origin | Heating peak MAE (eV) | Flux error | Gradient error | Axis error (cm) | Failed contours |
|---|---:|---:|---:|---:|---:|---:|---:|
| C2.2 | 0.00038 | 0.27844 | 146.3 | 3.20% | 4.61% | 1.03 | 10,355 |
| C2.3 | 0.00242 | 0.27786 | 142.6 | 3.04% | 4.59% | 0.95 | 8,893 |
| D2.2 | 0.00193 | 0.27816 | 134.4 | 3.29% | 4.68% | 0.94 | 10,371 |
| D2.3 | 0.00351 | 0.27980 | 149.0 | 3.00% | 4.72% | 0.93 | 9,219 |

- At the forecast origin, at least one native position passed the predicted surface check in 20,986/37,710 windows for C (55.7%) and 22,023/37,710 for D (58.4%), counting each seed separately. Across 4,525,200 native positions per model, 45.5% and 46.8% passed. These [support counts](../../scripts/cd_coverage.py) do not measure context strength or use on earlier frames.
- On 9,438 labeled origins in 1,248 shots, closed contour rates rose from 63.4% for both to 68.6% for C and 67.4% for D. Where both models closed across all seeds (3,972 origins), median boundary error was 1.69 cm for C and 1.57 cm for D. Better reconstruction did not translate into consistent forecast gains.
- Across 72 sustained starts, D2.3 − D2.2 peak MAE was +14.6 eV [+9.4, +20.0]. D2.3 − C2.3 arrival MAE was +1.03 ms [−0.16, +2.10] on 42 common detections. This does not resolve a timing difference or identify heat flow.
- All six fits verified. C2.3 stopped at epoch 25 for seed 18; the other five reached 26. Training alone took 2.49 H100-hours for C2.3 and 3.21 for D2.3.
