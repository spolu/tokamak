# Adding conduction did not improve mean forecast error

**The final stage raised mean error by 0.27% for C and 0.52% for D.** Both shot intervals include zero. Neither model recovered the earlier loss from the thermodynamic decoder.

| Profile error ↓ | M-1 | Shells (.4) | Conduction (.5) | Change vs .4 | Wins vs .4 |
|---|---:|---:|---:|---:|---:|
| C · Fourier | 0.41355 | 0.44776 | 0.44896 | +0.27% | 0/3 |
| D · Attention | 0.41721 | 0.45004 | 0.45238 | +0.52% | 1/3 |

C2.5 had 0.76% less error than D2.5 and won all three seeds. Against matched M-1 baselines, C2.5 and D2.5 were worse by 8.56% and 8.43%. [D2.2 had the lowest mean error in the screen](CD2-final-results.md).

## Verification and secondary results

The [previous stage](CD2-shells-results.md) learned unrestricted signed flows. This stage added positive diffusivity acting on the estimated initial temperature gradient, kept an unrestricted residual and weakly penalized variation in diffusivity. These components cannot be identified separately from profile error. This is a forecast comparison, not a test of whether plasmas conduct heat.

| NRMSE difference | Mean | 95% paired shot interval | SD across seeds | Negative seeds |
|---|---:|---:|---:|---:|
| C2.5 − C2.4 | +0.00120 | [−0.00047, +0.00353] | 0.00096 | 0/3 |
| D2.5 − D2.4 | +0.00234 | [−0.00066, +0.00491] | 0.00556 | 1/3 |
| D2.5 − C2.5 | +0.00342 | [+0.00090, +0.00570] | 0.00092 | 0/3 |
| Change in D − C | +0.00114 | [−0.00390, +0.00482] | 0.00548 | 2/3 |

Seeds 17–19, averaged within each of 1,257 validation shots before 10,000 paired whole-shot resamples. Intervals describe shot variation, not retraining. All 12,570 windows count regardless of route.

### Shell coverage and balance

| Model | Windows with shells | Native sites using shells | Limited donors | Max relative drift | NRMSE with shells | NRMSE fallback only |
|---|---:|---:|---:|---:|---:|---:|
| C2.5 | 12,069 (32.00%) | 1,176,862 (26.01%) | 24.45% | 9.23e-07 | 0.29391 | 0.50862 |
| D2.5 | 12,081 (32.04%) | 1,194,162 (26.39%) | 19.67% | 9.03e-07 | 0.30261 | 0.50977 |

[Coverage](../../scripts/cd_coverage.py) counts each seed separately: 37,710 windows and 4,525,200 positions per model. The limiter caps outgoing transfers and sinks at 80% of initial stock. Its rate averages over inventories of both quantities on windows using shells. All fits passed the 1e-4 drift threshold.

The last columns average seed scores for whole windows with at least one shell site or none. The former covered 765 shots for C and 764–765 for D per seed; fallback covered 1,256–1,257 for C and 1,257 for D. Different shots and windows qualify, so the gap between columns is not a benefit from using shells.

| Model | NRMSE seed SD | Observed origin | Heating peak MAE (eV) | Flux error | Gradient error | Axis error (cm) | Failed contours |
|---|---:|---:|---:|---:|---:|---:|---:|
| C2.4 | 0.00046 | 0.30660 | 174.7 | 2.93% | 4.75% | 1.01 | 7,193 |
| C2.5 | 0.00056 | 0.30605 | 184.0 | 3.17% | 4.56% | 0.94 | 8,013 |
| D2.4 | 0.00564 | 0.31148 | 165.4 | 3.26% | 5.03% | 1.01 | 7,394 |
| D2.5 | 0.00141 | 0.31072 | 180.8 | 3.15% | 5.22% | 1.19 | 8,087 |

- On 72 sustained heating starts, peak MAE rose 9.2 eV for C and 15.4 eV for D. D2.5 − C2.5 arrival MAE was +0.57 ms [−0.52, +1.71] on 35 common detections. Misses averaged 20.0 for C and 17.7 for D out of 67 observed arrivals. This does not measure transport speed.
- On 9,438 labeled origins in 1,248 shots, closure fell from 74.6% to 71.7% for C and 73.9% to 71.4% for D. On 4,197 origins with closed contours across both .5 models and all seeds, median boundary error was 1.63 cm for C and 1.61 cm for D.
- All six fits reached 26 epochs. Training alone took 2.56 H100-hours for C2.5 and 3.21 for D2.5. No failed fits.
