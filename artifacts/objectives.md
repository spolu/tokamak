# Research scorecard

| Objective | Comparator | Cohort | Metric and uncertainty | Evidence | Status |
| --- | --- | --- | --- | --- | --- |
| Real-shot forecast | Attention vs local / pilot direct CNN+LSTM | 16 validation shots, 160 windows | Δ NRMSE −0.01187 [−0.02253, +0.00194] / −0.02943 [−0.05395, −0.00331]; paired 95% shot bootstrap | [Replay validation](pilot/summary.md); no frozen test | inconclusive |
| Dynamics beyond averages | Attention vs persistence | Same shots; 110,824 valid changes per signal | Temperature change RMSE 110.67 vs 146.31 eV; no pulse timing or timing interval | [Profile diagnostics](pilot/diagnostics.png), [failure cases](pilot/sensitivity.json), [metrics](pilot/metrics.json) | inconclusive |
| Predict-first | Equal-energy schedule contrasts | No eligible cohort established | Arrival contrast and uncertainty unavailable | No registered predictions or outcomes | not run |

No claim about turbulence, nonlocal transport or deployment. Synthetic conservation tests are not experimental evidence.
