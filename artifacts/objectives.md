# Research scorecard

| Objective | Comparator | Cohort | Metric and uncertainty | Evidence | Status |
| --- | --- | --- | --- | --- | --- |
| Replay forecast | Frozen Fourier vs local / direct CNN+LSTM | 84 additional validation shots, 840 windows | Δ NRMSE −0.02026 [−0.02725, −0.01321] / −0.04051 [−0.05300, −0.02878]; paired 95% shot bootstrap | [Validation](validation100/summary.json), seed 17 only; no test claim | supported |
| Dynamics beyond averages | Fourier vs local | Same shots; 581,928 valid changes per signal | Mean shot temperature change RMSE difference −9.59 eV [−12.16, −6.97]; no pulse timing | [Diagnostic slices](validation100/slices.json) | inconclusive |
| Predict-first | Equal-energy schedule contrasts | No eligible cohort established | Arrival contrast and uncertainty unavailable | No registered predictions or outcomes | not run |

No claim about turbulence, nonlocal transport or deployment. Synthetic conservation tests are not experimental evidence.
