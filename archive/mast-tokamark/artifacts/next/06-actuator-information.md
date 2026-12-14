# MAST 06 · Control targets help average forecasts; recorded beam power helps predict heating

**Different records answer different questions.** Adding future current and line-density targets to past-only Wide24 lowered profile NRMSE by 0.01020. Adding the future beam record alone lowered it by just 0.00284, but cut peak heating error from **150.8 to 61.0 eV** and reduced missed arrivals from **14.2 to 0.4** per seed. The Fourier profile advantage persisted under every input restriction.

## Matched screen

We retrained three models under three partial replay conditions (45 new fits) and reused the past-only and full replay endpoints (30 fits). All comparisons use **only seeds 17–21**, not the ten-seed estimates from Experiments 1–3. Each condition keeps the same strictly pre-cut samples of all four actuators. Columns below describe which additional samples at or after the cut are visible. Targets = current and line-density setpoints. Gas = integrated count. Beam = recorded neutral beam power.

All models used the same 5,641 training shots, 100 selection shots, 1,257 report shots (12,570 windows), matched batches, ten-step rollout and 50-epoch limit with patience eight. This is exploratory validation. No official test data. Values below are mean ± seed SD. Lower is better.

| Future records | Local NRMSE | FNO12 NRMSE | Wide24 NRMSE |
|---|---:|---:|---:|
| None | 0.45957 ± 0.00174 | 0.44820 ± 0.00211 | 0.44352 ± 0.00126 |
| Beam | 0.45597 ± 0.00222 | 0.44465 ± 0.00067 | 0.44067 ± 0.00198 |
| Targets | 0.44829 ± 0.00201 | 0.43719 ± 0.00146 | 0.43332 ± 0.00077 |
| Targets + gas | 0.44451 ± 0.00143 | 0.43618 ± 0.00212 | 0.43109 ± 0.00153 |
| All | 0.44462 ± 0.00207 | 0.43446 ± 0.00135 | 0.42973 ± 0.00104 |

On 10,177 windows with an observed input profile, Wide24's target-only gain fell to 0.00250 [0.00184, 0.00318], close to the beam-only gain of 0.00275 [0.00202, 0.00349]. The larger all-window target gain does not carry over unchanged to observed origins. The two subsets differ in both support and score aggregation.

## Heating response

Peak temperature-rise MAE at 1.15 ± 0.02 m, in eV, over the same 72 sustained starts. The last column gives Wide24's mean missed arrivals out of 67 observed and false alarms out of five nonarrivals, at the three-SD threshold.

| Future records | Local | FNO12 | Wide24 | Misses / false alarms |
|---|---:|---:|---:|---:|
| None | 174.7 ± 11.6 | 160.3 ± 19.4 | 150.8 ± 15.4 | 14.2 / 1.0 |
| Beam | 98.1 ± 6.2 | 70.3 ± 7.2 | 61.0 ± 3.1 | 0.4 / 3.2 |
| Targets | 171.7 ± 12.5 | 157.9 ± 12.0 | 144.4 ± 9.2 | 12.4 / 1.0 |
| Targets + gas | 170.4 ± 9.8 | 164.2 ± 10.7 | 144.5 ± 14.8 | 11.0 / 1.0 |
| All | 94.7 ± 5.4 | 74.3 ± 12.0 | 64.7 ± 7.9 | 0.8 / 2.4 |

**Paired Wide24 increments.** Each row subtracts the starting condition from the condition with the named records added. Brackets give 95% paired intervals from 10,000 whole-shot resamples after averaging seed errors within each shot. They do not measure retraining variability. Timing uses only joint arrivals across both models and every seed, not all 72 shots.

| Added to starting condition | Δ NRMSE | Δ peak MAE (eV) | Δ arrival MAE (ms); shots |
|---|---:|---:|---:|
| Beam to past only | −0.00284 [−0.00516, −0.00058] | −89.8 [−108.9, −69.4] | −3.88 [−5.69, −2.14]; 42 |
| Targets to past only | −0.01020 [−0.01260, −0.00779] | −6.4 [−12.1, −0.9] | −0.13 [−1.15, +0.90]; 39 |
| Gas to targets | −0.00223 [−0.00289, −0.00156] | 0.0 [−5.7, +5.6] | −0.90 [−1.98, +0.10]; 40 |
| Beam to targets + gas | −0.00136 [−0.00237, −0.00035] | −79.7 [−95.8, −62.9] | −2.87 [−4.13, −1.62]; 45 |

Both beam increments lowered Wide24's peak and arrival errors on all five seeds. The timing intervals also favored beam at two and four SDs. These are **information gains**, not evidence of faster heat propagation or a spatial architecture's timing advantage. The data have 5 ms cadence; misses never enter as zero timing error. The two isolated pulses remain separate and too few to compare.

## Does the beam record explain the Fourier advantage?

No. Both Fourier models beat Local on profile NRMSE on all five seeds in each condition. Relative to past only, adding beam alone changed the FNO12-minus-Local gap by +0.00004 [−0.00089, +0.00098]. Adding beam after targets and gas widened it by 0.00184 [0.00087, 0.00278]. Adding gas to targets instead narrowed it by 0.00277 [0.00198, 0.00357]. The corresponding signed Wide24 interactions were +0.00075, −0.00147 and +0.00155. Small interactions varied across seeds; these exploratory intervals have no multiplicity correction.

The cohort selects realized starts retrospectively. Recorded beam power is neither a command nor an estimate of absorbed heat. We cannot verify which control targets were known in advance. Even past-only follows the archived cut, which falls after the first target in 3,897 windows. No live-control or causal claim follows.

## Verification

The 45 new fits ran 1,965 epochs in 4.029 H100 runner hours including setup and profiling. Median updates took 30.8–33.0 ms across configurations. The longest fit used 378 s. We retrieved all fits and released the GPU and IP. We checked selection, stopping, file hashes, withheld values and availability flags, exact profile rescores and CPU replay of event timing and peaks. An independent calculation reproduced 90 profile contrasts and shot intervals across the full, observed-origin and sustained cohorts.

[Input audit](https://github.com/spolu/tokamak/blob/main/artifacts/next/06-inputs.json) · [Scores, intervals, lead errors and detection counts](https://github.com/spolu/tokamak/blob/main/artifacts/next/06-scores.json) · [Curves](https://github.com/spolu/tokamak/blob/main/artifacts/next/06-curves.json) · [Protocol](https://github.com/spolu/tokamak/blob/main/configs/information.yaml)
