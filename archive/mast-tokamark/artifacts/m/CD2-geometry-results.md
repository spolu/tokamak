# Earlier magnetic prediction helped attention, not Fourier

**D2.2 cut forecast error by 0.68% vs D2.0 and 1.72% vs M-1D.** It beat M-1D on all three seeds. C showed no clear gain over C2.0.

| Profile error ↓ | M-1 | Scale (.0) | Geometry (.2) | Change vs .0 | Wins vs .0 |
|---|---:|---:|---:|---:|---:|
| C · Fourier | 0.41355 | 0.41125 | 0.41155 | +0.07% | 1/3 |
| D · Attention | 0.41721 | 0.41284 | **0.41003** | −0.68% | 2/3 |

D now leads C by **0.37%**, winning 2/3 seeds. The gap was 0.00152 NRMSE (95% interval: 0.00046–0.00262 across 1,257 validation shots, not across retraining runs).

**Trade-off:** both models predicted magnetic gradients more accurately but reconstructed fewer closed plasma boundaries. D fell from 77.8% to 63.4%; C from 73.1% to 63.4%.

**Next:** does sharing information along predicted magnetic surfaces help? Results expected around 02:45 CET.

## Verification and secondary results

The [geometry stage](CD2-protocol.md) moved magnetic prediction to block 2 and added a magnetic-axis consistency penalty. This comparison tests both changes together. No forecast uses reconstructed labels or their availability. All 12,570 windows count. M-1 had a 30-epoch cap; [scale](CD2-scale-results.md) and geometry both had 26.

| NRMSE difference | Mean | 95% paired shot interval | SD across seeds | Negative seeds |
|---|---:|---:|---:|---:|
| C2.2 − C2.0 | +0.00030 | [−0.00062, +0.00121] | 0.00141 | 1/3 |
| D2.2 − D2.0 | −0.00281 | [−0.00392, −0.00164] | 0.00403 | 2/3 |
| D2.2 − C2.2 | −0.00152 | [−0.00262, −0.00046] | 0.00155 | 2/3 |
| Change in D − C | −0.00311 | [−0.00430, −0.00193] | 0.00540 | 2/3 |

Seeds 17–19, averaged within shots before 10,000 paired whole-shot resamples. Independently reproduced all 80 intervals through this stage. Descriptive validation, not a five-seed decision or official test result.

| Model | NRMSE seed SD | Observed origin | Heating peak MAE (eV) | Flux error | Gradient error | Axis error (cm) | Failed contours |
|---|---:|---:|---:|---:|---:|---:|---:|
| C2.0 | 0.00151 | 0.27657 | 146.2 | 3.27% | 5.04% | 0.98 | 7,613 |
| C2.2 | 0.00038 | 0.27844 | 146.3 | 3.20% | 4.61% | 1.03 | 10,355 |
| D2.0 | 0.00402 | 0.27863 | 140.0 | 3.00% | 4.85% | 1.08 | 6,297 |
| D2.2 | 0.00193 | 0.27816 | 134.4 | 3.29% | 4.68% | 0.94 | 10,371 |

- On 10,177 windows with an observed initial profile, D’s advantage over C was unclear: D2.2 − C2.2 was −0.00028 [−0.00128, +0.00069].
- On 72 sustained heating starts, D2.2 beat C2.2 on peak error on all three seeds: −11.9 eV [−15.3, −8.5]. No clear arrival improvement: −0.54 ms [−1.51, +0.39] on 43 common detections.
- Magnetic reconstruction: 9,438 labeled origins in 1,248 shots, 28,314 contour attempts per model. On 3,554 origins with closed contours for both .2 models across all seeds, median boundary error was 2.15 cm for D and 1.97 cm for C. This offline check is distinct from the next model’s connectivity rule.
- All six fits verified. C2.2 stopped at epoch 25 for seed 18; the other five reached 26. Training alone took 2.38 H100-hours for C2.2 and 3.07 for D2.2.
