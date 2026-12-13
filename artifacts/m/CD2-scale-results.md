# Scaling improved both models. Fourier still leads.

**D gained more from scaling. C had 0.39% lower forecast error than D and won 2 of 3 seeds.**

| Profile error ↓ | M-1 baseline | Scaled | Error reduction | Wins vs baseline |
|---|---:|---:|---:|---:|
| C · Fourier | 0.41355 | **0.41125** | 0.56% | 2/3 |
| D · Attention | 0.41721 | **0.41284** | 1.05% | 2/3 |

D won the third seed, narrowing C’s lead from 1.13% in the preview to 0.39%. The lead was 0.00159 NRMSE (95% interval: 0.00068–0.00248 across 1,257 validation shots). The interval does not capture retraining variability.

**Where D improved most:** it reconstructed a closed plasma boundary 77.8% of the time, up from 68.0%. C went from 74.1% to 73.1%.

**Next:** does predicting magnetic geometry earlier improve forecasts? Results expected around 00:50 CET.

## Verification and secondary results

The [three-seed screen](CD2-resume-timing.md) supersedes the [preview](CD2-preview-scale.md). Same seeds 17–19, past actuators and 12,570 windows for all four models. The scaled models used 3.03M weights vs 0.84M and a 26-epoch cap vs 30, so these changes do not isolate capacity. No new physics yet.

| NRMSE difference | Mean | 95% paired shot interval | SD across seeds | Negative seeds |
|---|---:|---:|---:|---:|
| C2.0 − M-1C | −0.00230 | [−0.00324, −0.00134] | 0.00337 | 2/3 |
| D2.0 − M-1D | −0.00437 | [−0.00544, −0.00332] | 0.00471 | 2/3 |
| D2.0 − C2.0 | +0.00159 | [+0.00068, +0.00248] | 0.00542 | 1/3 |
| Change in D − C | −0.00207 | [−0.00360, −0.00058] | 0.00170 | 3/3 |

Averaged seeds within each shot before 10,000 paired whole-shot resamples. All 40 paired intervals independently reproduced. Descriptive validation only, not a five-seed decision or an official test result.

| Model | NRMSE seed SD | Observed origin | Heating peak MAE (eV) | Flux error | Gradient error | Failed contours |
|---|---:|---:|---:|---:|---:|---:|
| M-1C | 0.00467 | 0.28171 | 139.8 | 3.06% | 4.95% | 7,320 |
| C2.0 | 0.00151 | 0.27657 | 146.2 | 3.27% | 5.04% | 7,613 |
| M-1D | 0.00206 | 0.28257 | 145.2 | 3.35% | 5.04% | 9,062 |
| D2.0 | 0.00402 | 0.27863 | 140.0 | 3.00% | 4.85% | 6,297 |

- Both scaled models improved on all three seeds when the initial profile was observed (10,177 windows). On 72 sustained starts, D2.0’s lower mean peak error than C2.0 came from seed 19 alone. Arrival error differed by −0.52 ms [−1.67, +0.70] on 45 common detections.
- Magnetic reconstruction: 9,438 labeled origins in 1,248 shots, 28,314 contour attempts per model. On 4,434 origins with successful contours for both scaled models across all seeds, median boundary error was 1.79 cm for D2.0 and 1.93 cm for C2.0. Agreement with archived EFIT does not establish a transport law.
- All six new fits finished 26 epochs. Training alone took 2.38 H100-hours for C2.0 and 3.08 for D2.0, roughly twice their matched baselines (1.17 and 1.50). No failed fits.
