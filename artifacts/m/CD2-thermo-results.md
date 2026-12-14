# The thermodynamic decoder hurt both models on every seed

**Forecast error rose 8.68% for C and 7.29% for D** versus the previous models. Both also lost to their smaller M-1 baselines. D2.2 remains best at 0.41003.

| Profile error ↓ | M-1 | Surfaces (.3) | Thermodynamics (.1) | Change vs .3 | Wins vs .3 |
|---|---:|---:|---:|---:|---:|
| C · Fourier | 0.41355 | 0.41061 | 0.44625 | +8.68% | 0/3 |
| D · Attention | 0.41721 | 0.41166 | 0.44167 | +7.29% | 0/3 |

The loss was largest where the new decoder ran: **+12.08% for C, +9.80% for D**. Even the direct fallback worsened by about 4%. This tests the whole decoder, not positivity alone.

Across 1,257 validation shots, the 95% intervals for the error increase were +0.03100 to +0.04149 NRMSE for C and +0.02678 to +0.03366 for D. These intervals exclude retraining uncertainty.

**Next:** can balancing particles and energy across magnetic shells recover the loss? Results expected around 05:45 CET.

## Verification and secondary results

The decoder predicts positive latent density and thermal energy, derives temperature and adds a bounded measurement residual. The [previous stage](CD2-flux-results.md) predicts the observed profiles directly. Noisy labels remain unchanged. Both paths share learned features in .1, so training with the new decoder can affect direct predictions too. These results do not isolate the cause of the loss.

| Matched density-unit cohort | Shots | C2.3 → C2.1 | C change | D2.3 → D2.1 | D change |
|---|---:|---:|---:|---:|---:|
| Explicit SI units, new decoder | 765 | 0.38683 → 0.43356 | +12.08% | 0.38826 → 0.42629 | +9.80% |
| Unspecified units, direct fallback | 492 | 0.44759 → 0.46599 | +4.11% | 0.44804 → 0.46558 | +3.91% |

Both cohorts worsened on all three seeds in both families. The [unit check](../../scripts/cd_coverage.py) matched each shot across stages. Each .1 fit used the new decoder on 7,650/12,570 windows and 918,000/1,508,400 native positions (60.9%). The other 4,920 windows used the direct forecast. The two cohorts differ even at baseline; their relative losses are descriptive.

| NRMSE difference | Mean | 95% paired shot interval | SD across seeds | Negative seeds |
|---|---:|---:|---:|---:|
| C2.1 − C2.3 | +0.03564 | [+0.03100, +0.04149] | 0.00422 | 0/3 |
| D2.1 − D2.3 | +0.03001 | [+0.02678, +0.03366] | 0.00588 | 0/3 |
| D2.1 − C2.1 | −0.00459 | [−0.00931, −0.00166] | 0.00263 | 3/3 |
| Change in D − C | −0.00563 | [−0.01048, −0.00244] | 0.00282 | 3/3 |

D2.1 beat C2.1 by 1.03% on average. Relative to matched M-1 seeds, C2.1 worsened by 7.91% and D2.1 by 5.86%. M-1 had a 30-epoch cap versus 26 here. Seeds 17–19 averaged within shot before 10,000 paired whole-shot resamples. Independently reproduced all 160 intervals through this stage. No official test evaluation.

| Model | NRMSE seed SD | Observed origin | Heating peak MAE (eV) | Flux error | Gradient error | Axis error (cm) | Failed contours |
|---|---:|---:|---:|---:|---:|---:|---:|
| C2.3 | 0.00242 | 0.27786 | 142.6 | 3.04% | 4.59% | 0.95 | 8,893 |
| C2.1 | 0.00392 | 0.30545 | 166.0 | 3.04% | 4.87% | 0.98 | 8,788 |
| D2.3 | 0.00351 | 0.27980 | 149.0 | 3.00% | 4.72% | 0.93 | 9,219 |
| D2.1 | 0.00262 | 0.29944 | 172.3 | 3.14% | 4.93% | 1.00 | 4,294 |

- Temperature RMSE at 50 ms rose from 149.4 to 176.4 eV for C and 150.0 to 160.6 eV for D. On 72 sustained starts, heating peak MAE rose by 23.3 eV for each family. D2.1 − C2.1 arrival MAE was −0.43 ms [−1.28, +0.43] on 39 common detections.
- Across 9,438 labeled origins in 1,248 shots, D’s closed contour rate rose from 67.4% to 84.8%, despite worse forecasts. On 4,334 origins with successful contours for both .1 models across all seeds, median boundary error was 1.69 cm for D and 1.74 cm for C.
- All six fits verified. C2.1 stopped at epoch 18 for seed 17; the other five reached 26. Training alone took 2.28 H100-hours for C2.1 and 3.20 for D2.1.
