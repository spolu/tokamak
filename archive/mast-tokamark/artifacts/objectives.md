# Research scorecard

| Objective | Comparator | Cohort | Metric and uncertainty | Evidence | Status |
| --- | --- | --- | --- | --- | --- |
| Replay forecast | Fourier vs local / direct CNN+LSTM | 1,000 train shots, 84 additional validation shots, 840 windows, three seeds | Δ NRMSE −0.01872 [−0.02273, −0.01460] / −0.00922 [−0.01344, −0.00500]; paired 95% shot bootstrap after seed averaging | [Validation](scale1000/summary.json); no test claim | supported |
| Spatial controls | Fourier 12 vs dilated / smoothed local | Same three seeds and 84 shots | Δ NRMSE −0.01198 [−0.01555, −0.00832] / −0.02371 [−0.02729, −0.02005]; Fourier 24 lowest mean at 0.45200, higher capacity | [Ablations](scale1000/ablations/summary.json) | supported for these controls |
| Profile changes | Fourier vs local | Same shots; 581,928 valid changes per signal | Mean shot temperature change RMSE difference −6.12 eV [−8.03, −4.13] | [Diagnostic slices](scale1000/errors.json) | supported for replay |
| Distant input dependence | Fourier vs attention | 84 origins, 12 probes, >40 channels at 50 ms | Mean absolute derivative difference +0.00266 [0.00245, 0.00289] eV/eV | [Jacobian and finite differences](scale1000/sensitivity.json) | model behavior only |
| Full training sweep | Six models up to 25.44M parameters, eight or more matched seeds | 5,641 train / 100 selection / 1,257 report shots | Report persistence 0.790042, upstream difference 0 | [H100 campaign](../H100.md), [audit](full/audit.json) | CPU preflight and H100 width probe passed; target ≥6 h training |
| Heat propagation | Real NBI, isolated vs sustained screened separately | Full report split: 2 isolated and 72 sustained starts scorable at R = 1.15 ± 0.02 m | Isolated timing below ten-shot gate; sustained timing requires joint arrivals | [Full audit](full/audit.json), [earlier pilot](scale1000/pulses.json) | isolated timing unavailable |
| Predict-first | Equal-energy schedule contrasts | No eligible cohort established | Arrival contrast and uncertainty unavailable | No registered predictions or outcomes | not run |

No claim about turbulence, nonlocal transport or deployment. Synthetic conservation tests are not experimental evidence.
