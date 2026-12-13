# MAST 03 · Fourier retains its profile advantage without future actuators

**Result.** With only pre-cut actuator samples, FNO12 reduced profile error by **2.62%** relative to the similarly sized Local model. It won on all ten matched seeds. But removing future records more than doubled FNO12's error in peak heating response, from **74.3 to 166.6 eV**. Its past-only peak advantage over Local was inconclusive.

## Experiment

We retrained three models, not just masked the inputs of models trained on replay. The comparison reuses their original ten replay fits each. Each arm used seeds 17–26, identical shot windows and batch order, a ten-step 50 ms rollout, AdamW, batch 256, at most 50 epochs and patience eight. The 5,641 training shots provided 56,410 windows. A separate 100 shots selected checkpoints. We report the other 1,257 validation shots (12,570 windows). Prior results informed the protocol: this is exploratory validation. The 2,004 temporal test shots remain sealed.

Replay supplies up to 220 samples per actuator, from −5 to +49.75 ms relative to the actuator cut. Past-only keeps up to 20 strictly earlier samples through −0.25 ms. We removed **both values and availability flags** for everything else. Current and line-density targets lack archived schedule revisions. Beam power is a recorded total, not a command or deposited heat. Gas is an integrated count. We cannot establish which future commands were known at the cut.

The benchmark rounds profiles to a 5 ms grid. The first target lies within ±2 ms of the actuator cut and precedes it in 3,897 report windows. Leads start at the input profile. The heating cohort uses realized onsets. **Past-only is an input restriction, not a live forecast or a test of proposed schedules.**

## Profiles

Lower is better. NRMSE uses the benchmark scales. Mean ± sample SD across training seeds. Intervals below are 95% paired percentile intervals: average seed-specific errors within each shot, then resample whole shots 10,000 times. They describe shot variation conditional on these fits, not training uncertainty.

| Model | Parameters | Replay NRMSE | Past-only NRMSE | Past minus replay [95% interval] |
|---|---:|---:|---:|---:|
| Local | 103,058 | 0.44376 ± 0.00195 | 0.46047 ± 0.00194 | +0.01671 [0.01441, 0.01897] |
| FNO12 | 106,386 | 0.43471 ± 0.00104 | 0.44840 ± 0.00169 | +0.01369 [0.01132, 0.01602] |
| Wide24 | 808,210 | 0.42971 ± 0.00100 | 0.44390 ± 0.00151 | +0.01419 [0.01130, 0.01699] |

Removing future records hurt every model on every seed. It hurt Local more. The interaction below is (past Fourier − past Local) − (replay Fourier − replay Local), computed on common shots. A negative interaction means a larger Fourier advantage in NRMSE units, **not** better absolute forecasts after information removal.

| Fourier vs Local | Replay | Past-only | Interaction [95% interval] |
|---|---:|---:|---:|
| FNO12 | −0.00905 | −0.01208 [−0.01348, −0.01067] | −0.00302 [−0.00407, −0.00197] |
| Wide24 | −0.01405 | −0.01657 [−0.01803, −0.01512] | −0.00252 [−0.00379, −0.00132] |

Both past-only contrasts favored Fourier on all ten seeds; both interactions were negative on nine. The past-only seed SDs of the contrasts were 0.00188 and 0.00263. FNO12 still lost on 280 individual shots and Wide24 on 224.

- **Observed origins:** On 10,177 windows with at least one measured origin value, past-only NRMSE was 0.32759 / 0.31241 / 0.30724 for Local / FNO12 / Wide24. FNO12 minus Local was −0.01518 [−0.01686, −0.01352]. Completely missing origins do not explain the advantage.
- **Temperature:** Past-only change RMSE on jointly measured channels was 103.30 / 98.40 / 96.75 eV. At the final lead, temperature RMSE was 165.05 / 159.44 / 157.93 eV.
- **Sustained heating:** On the 72 fixed starts, replay → past-only profile NRMSE rose from 0.21431 → 0.30556, 0.19806 → 0.28006 and 0.19328 → 0.26696. Interactions were −0.00925 [−0.01623, −0.00261] for FNO12 and −0.01757 [−0.02681, −0.00900] for Wide24. These are whole-profile scores, not peak estimates.

## Heating amplitude and detection

We scored the original 1.15 ± 0.02 m band: at least three measured channels, six baseline frames and ten outcome frames. Peak rise is the largest forecast-period temperature minus the pre-onset mean. At the primary threshold, 67 of 72 shots showed two consecutive readings above that mean plus three sample SDs. The two isolated pulses remain separate and cannot support a timing comparison.

| Model | Peak MAE, replay → past (eV) | Increase [95% interval] (eV) | Past bias (eV) | Misses, replay → past | False alarms, replay → past |
|---|---:|---:|---:|---:|---:|
| Local | 91.56 → 176.21 | +84.65 [61.17, 107.62] | −166.37 | 0.6 → 11.0 | 3.0 → 1.5 |
| FNO12 | 74.34 → 166.63 | +92.29 [73.09, 110.00] | −160.28 | 0.5 → 15.5 | 2.6 → 1.0 |
| Wide24 | 64.48 → 149.12 | +84.64 [67.35, 100.86] | −141.95 | 1.3 → 14.5 | 2.6 → 1.1 |

Counts are means per seed. Past-only peak MAE seed SDs were 11.23, 19.44 and 15.32 eV. The dominant failure was **underpredicting** the excursion, not just placing it late. Lower global profile error did not imply fewer missed arrivals.

- Past-only FNO12 minus Local peak MAE: **−9.59 eV [−23.89, +3.69]**, favorable on 5/10 seeds. The change in this contrast versus replay was +7.64 [−3.46, +18.33] eV.
- Past-only Wide24 minus Local: **−27.09 eV [−46.82, −8.97]**, favorable on 9/10 seeds. Its interaction was −0.01 [−15.01, +14.28] eV. Wide24 is larger, and its lower mean error coexisted with higher errors on 38/72 individual shots.

### Arrival timing

Each row requires detection in truth and both compared arms on every included seed. The two MAEs in a row use exactly those shots. A miss is never zero timing error. Different rows cannot be subtracted.

| Comparison, 3 SD | Joint shots | Left / right MAE (ms) | Difference [95% interval] (ms) |
|---|---:|---:|---:|
| Local, past − replay | 48 | 6.07 / 5.21 | +0.86 [−0.45, +2.18] |
| FNO12, past − replay | 38 | 6.55 / 4.25 | +2.30 [+0.86, +3.80] |
| Wide24, past − replay | 40 | 7.20 / 4.34 | +2.86 [+1.21, +4.56] |
| Past FNO12 − past Local | 35 | 6.37 / 5.91 | +0.46 [−1.36, +2.26] |
| Past Wide24 − past Local | 38 | 7.28 / 5.96 | +1.32 [−0.50, +3.16] |

Neither past-only Fourier model resolved a timing advantage over Local at 2, 3 or 4 SD. The differences even change sign across thresholds. The 3 SD timing interactions were +0.70 [−1.04, +2.49] ms for FNO12 and +1.28 [−0.32, +2.89] ms for Wide24. Conditional timing excludes many misses, and the 5 ms cadence limits interpretation.

## Verification and next test

All 30 restricted fits finished (1,212 epochs, 2.391 training hours, 2.467 H100 runner hours including setup). Replay fits and relayed copies cost no new training. The separate large-model feasibility probe is not part of this ledger.

Two interventions on withheld values and missingness left restricted features unchanged across training, validation and event windows. Prediction checks passed for all three architectures on 256 selection windows on CUDA and all 30 fitted checkpoints on 32 selection windows on CPU. The scorer checked hashes, training and stopping rules, reproduced report metrics exactly from saved predictions and reproduced sustained arrival errors at all thresholds. CPU and CUDA peak errors agreed within 0.05 eV.

**Decision:** The profile benefit survives the removal of future actuator traces. This does not identify a heat-transport mechanism. Experiment 06 separates the information in beam records, targets and gas. Experiment 07 tests whether longer profile history reduces the advantage of spatial mixing.

[Input audit](https://github.com/spolu/tokamak/blob/main/artifacts/followup/03-actuators.json) · [Scores, seed spread, thresholds and lead errors](https://github.com/spolu/tokamak/blob/main/artifacts/followup/03-scores.json) · [Learning curves](https://github.com/spolu/tokamak/blob/main/artifacts/followup/03-curves.json) · [Reproduction](https://github.com/spolu/tokamak/blob/main/artifacts/followup/README.md) · [Paper](https://github.com/spolu/tokamak/blob/main/report/mast-forecasting.pdf)
