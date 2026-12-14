# MAST 02 · Better heating amplitude does not establish better timing

**XL48 lowered peak temperature-rise error relative to Local in all 22 supported radial bands.** At the reference radius it reduced peak error by 32.8 eV, but its estimated arrival-time gain was only 0.12 ms and the interval included zero. All six models put the maximum at the final frame far more often than the measurements did.

## Reference band: major radius 1.15 ± 0.02 m

We replayed the recorded actuator trajectories for 72 sustained neutral beam starts in 72 validation discharges. Each model used ten matched checkpoints (seeds 17–26). The observed temperature crossed the three-SD threshold in 67 events. Misses and false alarms below are mean counts per seed among 67 arrivals and five nonarrivals. The measured maximum fell on frame ten in **37 of 72** events.

| Model | Peak MAE ± seed SD (eV) | Misses | False alarms | Final-frame maxima |
|---|---:|---:|---:|---:|
| Local | 91.6 ± 6.0 | 0.6 | 3.0 | 67.3 |
| FNO12 | 74.3 ± 8.9 | 0.5 | 2.6 | 69.2 |
| Stencil91 | 77.0 ± 7.2 | 0.5 | 3.1 | 70.0 |
| Dilated91 | 71.4 ± 13.5 | 0.4 | 2.9 | 69.6 |
| Wide24 | 64.5 ± 6.4 | 1.3 | 2.6 | 69.7 |
| XL48 | 58.7 ± 5.8 | 0.8 | 2.8 | 69.3 |

| Candidate − reference | Peak MAE difference (eV) | Arrival MAE difference (ms) | Joint arrivals |
|---|---:|---:|---:|
| FNO12 − Local | −17.2 [−25.6, −9.1] | +0.16 [−0.68, +1.09] | 64 |
| Wide24 − Local | −27.1 [−38.0, −16.5] | −0.06 [−0.96, +0.82] | 62 |
| XL48 − Local | −32.8 [−45.8, −20.1] | −0.12 [−1.02, +0.76] | 63 |
| Wide24 − Stencil91 | −12.5 [−19.9, −5.3] | +0.11 [−0.71, +0.94] | 62 |
| Wide24 − Dilated91 | −6.9 [−14.5, +0.5] | +0.49 [−0.19, +1.19] | 62 |

Peak comparisons use all 72 shots. Arrival is the first of two consecutive frames above the six-frame baseline mean plus three sample SDs. Timing requires a detection by truth and both models at every seed. Misses never count as zero error. We averaged errors across seeds within discharges, then bootstrapped paired discharges 10,000 times. Intervals cover shot variation, not retraining uncertainty.

For XL48 versus Local, arrival MAE was 5.07 versus 5.19 ms on the same 63 detections. Changing the threshold to two or four SDs gave differences of −0.45 [−1.29, +0.41] ms on 66 shots and +0.32 [−0.59, +1.25] ms on 53. The first outcome frame falls 0–2 ms after beam onset; later frames are 5 ms apart. A fractional mean difference does not imply sub-frame timing resolution.

## Across the diagnostic

- We fixed 23 bands at 5 cm intervals from 0.35 to 1.45 m, each ±2 cm. Each required at least three measured channels per frame, six baseline frames with nonzero variation, ten complete outcomes and at least ten eligible shots. Only six qualified at 1.45 m. The native maps retain 1,156 of 1,200 radius–time cells with at least ten shots.
- XL48 versus Local: 22/22 peak estimates favored XL48, with 18 pointwise 95% intervals below zero. At three SDs, 16 bands supported timing. Five intervals favored XL48, at 0.60, 0.85, 0.95, 1.00 and 1.20 m. The set changed with threshold.
- At matched capacity, Wide24 beat Dilated91 on peak point estimates in 16/22 bands. Eight intervals favored Wide24 and three favored Dilated91. Only two of 16 timing intervals favored Wide24 at three SDs; none did at two or four.

These are exploratory, correlated scans without multiplicity correction. Neither the timing pattern nor the end-of-window maxima establish a propagating heat front. The channels measure major radius, not flux surfaces. The two isolated pulses remain separate and cannot support an arrival analysis. No official test data or new training.

The reconstructed reference band matched earlier timing contrasts and reproduced peak errors to within 0.001 eV. The maps use the same observed support for both models, never future masks as inputs. Blue on the right indicates lower absolute error than Local.

![Native temperature change, bias, error differences and support](02-response.png)

![Peak error, arrival error and joint sample counts by radius](02-bands.png)

[Band counts, errors and intervals](https://github.com/spolu/tokamak/blob/main/artifacts/followup/02-bands.json) · [Reproduction](https://github.com/spolu/tokamak/blob/main/artifacts/followup/README.md)
