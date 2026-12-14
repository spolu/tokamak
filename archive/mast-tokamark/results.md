# CPU results — temporal validation only

## Mixer controls · 1,000 training shots · three seeds

**24 modes gave the lowest replay NRMSE: 0.45200. Four modes captured 86% of the 12-mode improvement over local with 62% fewer parameters than 12 modes.** The strongest evidence favors learning spatial variation across the profile. A global average, wider stencil or fixed low-pass filter alone did not reproduce the gain.

| Mixer | Parameters | Seed 17 | Seed 18 | Seed 19 | Mean ↓ | Observed origins only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local | 103,058 | 0.47124 | 0.47781 | 0.47017 | 0.47307 | 0.33639 |
| Local + fixed smoothing | 103,058 | 0.47770 | 0.47579 | 0.48069 | 0.47806 | 0.34006 |
| Dilated local | 103,058 | 0.46813 | 0.46632 | 0.46453 | 0.46633 | 0.32648 |
| Pointwise (no spectral branch) | 8,082 | 0.49365 | 0.49113 | 0.49256 | 0.49245 | 0.35907 |
| Fourier 1 (DC only) | 16,274 | 0.47710 | 0.47985 | 0.47706 | 0.47800 | 0.33997 |
| Fourier 4 | 40,850 | 0.45531 | 0.45801 | 0.45762 | 0.45698 | 0.31556 |
| Fourier 12 | 106,386 | 0.45472 | 0.45715 | **0.45118** | 0.45435 | 0.31268 |
| Fourier 24 | 204,690 | **0.45335** | **0.45046** | 0.45219 | **0.45200** | **0.31040** |

Same inputs, splits, width, optimizer, rollout and 10-epoch budget as the four-model sweep below. Reused the original local and Fourier-12 fits; their per-shot scores reproduced within 10⁻⁶. All comparisons are exploratory, including four-mode contrasts added after seed 17. Intervals resample shots, not seeds, and do not adjust for multiple comparisons.

- **Spatial reach helps, but does not close the gap.** Dilations 1/2/4/8 expand the latent stencil radius from 4 to 15 per step. This recovers 36% of the 12-mode advantage over local. Fourier 12 still beats dilation by 0.01198 [0.00832, 0.01555]. Smoothing the input once makes local worse by 0.00498 [0.00292, 0.00702]; the filter also smooths the skip connection, so this does not rule out other denoisers.
- **The largest mode-count gain comes from adding nonconstant modes.** Four beats DC alone by 0.02103 [0.01846, 0.02362] and beats dilated local by 0.00935 [0.00671, 0.01199] despite having fewer parameters. DC mixes the spatial average of learned features, not just the raw profile mean.
- **Extra modes yield smaller gains.** Twelve beats four by 0.00263 [0.00028, 0.00484]. Twenty-four beats twelve by 0.00235 [0.00080, 0.00396] on average, but loses on seed 19. Mode count also changes capacity. The 24-mode model has 1.92× as many parameters as 12; this is not a fixed-capacity comparison.
- **The signals differ.** Going from four to twelve improves mean shot density RMSE by 0.090 × 10¹⁸ release units without a clear temperature gain. Going from twelve to 24 improves temperature by 1.34 eV [0.70, 1.98] overall and 2.36 eV at 50 ms, without a clear density gain. These are native-unit slices, not the official score.

[Scores and intervals](artifacts/scale1000/ablations/summary.json) · [Per shot](artifacts/scale1000/ablations/per_shot.json) · [Fits and curves](artifacts/scale1000/ablations/fits.json) · [Slices](artifacts/scale1000/ablations/errors.json) · [Error maps](artifacts/scale1000/ablations/error_maps.png)

## Original four-model sweep · 1,000 training shots · three seeds

**Fourier won the four-model replay comparison in every seed.** It reduced NRMSE by 4.0% relative to local and 2.0% relative to CNN+LSTM. The comparison covers ten leads, not just the final frame. No official test evaluation.

| Upstream NRMSE ↓ | Seed 17 | Seed 18 | Seed 19 | Mean | Observed origins only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.78927 | 0.78927 | 0.78927 | 0.78927 | 0.51783 |
| Local | 0.47124 | 0.47781 | 0.47017 | 0.47307 | 0.33639 |
| Attention | 0.46703 | 0.46399 | 0.46588 | 0.46563 | 0.32246 |
| Direct CNN+LSTM | 0.46293 | 0.46272 | 0.46506 | 0.46357 | 0.32701 |
| Fourier (12 modes) | 0.45472 | 0.45715 | 0.45118 | **0.45435** | **0.31268** |

10,000 training windows, 10 epochs, 1,570 updates per fit. The original 16 validation shots select checkpoints. The other 84 contribute 840 scoring windows; 666 have at least one initial profile measurement. Upstream persistence difference **0**. Recorded future controls enter the models. The same 84 shots informed earlier development, so these are validation estimates, not an independent replication.

| Fourier minus | Mean Δ NRMSE | Paired 95% interval | Shots won |
| --- | ---: | ---: | ---: |
| Local | −0.01872 | [−0.02273, −0.01460] | 72/84 |
| Attention | −0.01128 | [−0.01481, −0.00774] | 63/84 |
| CNN+LSTM | −0.00922 | [−0.01344, −0.00500] | 60/84 |

Average seed-specific scores within shot, then bootstrap paired whole shots 10,000 times. Intervals describe shot sampling, not seed or model-selection uncertainty. [Scores](artifacts/scale1000/summary.json) · [Per shot](artifacts/scale1000/per_shot.json) · [Fits, hashes and curves](artifacts/scale1000/fits.json) · [Audit](artifacts/scale1000/manifest.json)

### Where Fourier 12 gains

Exploratory [diagnostics](artifacts/scale1000/errors.json). Pool valid measurements within each shot, then average per-seed RMSE within shot and weight shots equally. Intervals are pointwise. Density remains in native release units.

- **Lead:** Fourier beats local on both signals at 10–50 ms. At 50 ms the differences are −5.85 eV [−8.35, −3.27] and −0.596 × 10¹⁸ density units. CNN+LSTM does better than Fourier on 50 ms temperature alone (132.90 vs 134.60 eV).
- **Missingness matters:** at 5 ms, Fourier minus local is +1.55 eV [−0.42, +3.86] and +0.12 × 10¹⁸ density units. Requiring the same channel at the origin and all ten leads (54,859 window-channel pairs, 83 shots) changes the temperature contrast to −1.55 eV at 5 ms and −7.53 eV at 50 ms. Density ties at 5 ms on this support. Only 13 windows have both profiles fully observed at the origin; 174 have neither.
- **Change:** on 581,928 paired observations per signal, temperature change RMSE falls from 97.41 to 91.30 eV vs local (Δ −6.12 [−8.03, −4.13]); persistence scores 131.12 eV. The largest gain vs local is in the middle diagnostic third, R = 0.70–1.09 m. These are not flux surfaces.
- **Recorded NBI:** temperature RMSE drops 7.01 eV vs local during transitions (134 windows, 57 shots) and 4.00 eV in steady periods (503 windows, 80 shots). Compare the range of eleven 5 ms mean powers: ≥500 kW vs <100 kW, complete traces only. The groups overlap by shot and differ in operating conditions.

![Fourier minus each comparator by lead and major radius](artifacts/scale1000/error_maps.png)

### What the forecasts depend on

For each shot, take the earliest sampled origin with maximal temperature coverage. Compute temperature-to-temperature derivatives from 12 evenly spaced probes to all 120 outputs, holding controls, masks and density fixed. Only perturb measured inputs. Average magnitudes, not signed gradients.

| Mean absolute derivative (eV/eV) | 1–4 channels, 50 ms | >40 channels, 5 ms | >40 channels, 50 ms |
| --- | ---: | ---: | ---: |
| Local | 0.03118 | 0 | ≈0 |
| Attention | 0.00471 | 0.00134 | 0.00319 |
| Fourier | 0.03581 | 0.00455 | 0.00586 |

Fourier responds to nearby **and** distant inputs. At 50 ms its distant sensitivity exceeds attention by 0.00266 [0.00245, 0.00289]. Local's latent stencil reaches at most 40 channels by then. Central differences (±1 eV at one measured probe per shot, float64 to avoid cancellation) agree with off-diagonal derivatives to <0.02% relative L2 for every checked fit. These [checks](artifacts/scale1000/sensitivity.json) show model dependence, not that distant inputs caused the score gain or that heat traveled between probes.

![Absolute temperature sensitivity on the diagnostic grid](artifacts/scale1000/sensitivity.png)

In the [control models](artifacts/scale1000/ablations/sensitivity.json), distant sensitivity at 50 ms increases with mode count: **0.00148 → 0.00382 → 0.00586 → 0.00724** for 1, 4, 12 and 24 modes. Dilation can span the whole grid by 50 ms but shows only 0.000011 mean distant sensitivity. Sensitivity alone does not rank the models: DC responds more than dilation at long range but forecasts worse. [Control sensitivity maps](artifacts/scale1000/ablations/sensitivity.png).

### Can we test heat propagation?

**Insufficient real events.** We fixed the [screen](configs/pulses.yaml) before searching full NBI traces on the 84 shots. Require 30 ms below 100 kW, 5–35 ms above, then off through +50 ms. Require four complete actuator traces and six valid pre-onset temperature frames at R = 1.15 ± 0.02 m. Arrival requires two consecutive 5 ms frames above baseline mean + 3 sample SD.

Only two isolated pulses passed the power screen (24.25 and 30.5 ms). One lacked a valid baseline. The remaining shot's largest excursion occurred in the final frame, so decay is unobserved. Of 44 sustained starts, five passed eligibility, four had complete outcomes and two crossed threshold. Neither group meets the ten-shot minimum. [Screening, misses, false alarms and peak errors](artifacts/scale1000/pulses.json) are descriptive only. No timing comparison, matched energy pair, deposition estimate or predict-first claim.

## Frozen-checkpoint extension: 84 new validation shots

**Both global mixers beat local on the added shots.** This is evidence for better 50 ms replay forecasting for these fits, not proof of nonlocal transport. The 100-shot column includes the original 16 checkpoint-selection shots. The 84-shot column excludes them.

| Seed 17, 100 training shots | All 100 | Added 84 | Added, observed input only |
| --- | ---: | ---: | ---: |
| Persistence | 0.77747 | 0.78927 | 0.51783 |
| Direct CNN+LSTM | 0.52420 | 0.53704 | 0.41157 |
| Local | 0.50438 | 0.51679 | 0.38266 |
| Fourier | 0.48689 | 0.49652 | 0.35552 |
| Fourier, no actuators | 0.50746 | 0.51682 | 0.37249 |
| Attention | 0.49146 | 0.50366 | 0.36977 |

NRMSE ↓. Upstream persistence difference **0** on both cohorts. All original windows matched and each learned model reproduced its original per-shot scores within 1e-6. Of 840 new windows, 666 had at least one valid origin measurement. The advantage persisted on that subset.

- Fourier minus local: **−0.02026** [−0.02725, −0.01321]; attention minus local: **−0.01312** [−0.01713, −0.00898]. Fourier won on 64/84 shots and attention on 76/84. Paired 95% intervals resample complete shots, not seeds.
- Fourier minus zero-actuator Fourier: −0.02030 [−0.02558, −0.01493]. These are recorded traces, not a command-only result.
- Fourier had the lowest mean on the added shots. Its lead over attention was less clear across all 100 shots (−0.00457 [−0.00921, +0.00003]).

### Where the models failed

Exploratory diagnostics only. For each slice, pool valid errors within a shot, then average the per-shot RMSEs. These are not the benchmark's window-weighted scores. Intervals are pointwise, without multiplicity correction.

- At 5 ms, Fourier **lost** to local on both temperature (+3.24 eV) and density. At 50 ms it improved temperature by 15.24 eV [11.55, 18.94]. Attention improved temperature by 2.43 eV at 5 ms and 6.57 eV at 50 ms.
- The largest attention temperature improvement was at channels 80–119 (7.05 eV); Fourier's was at 0–39 (10.02 eV). These are diagnostic channels, not flux surfaces.
- Fourier's temperature improvement was 12.59 eV on windows averaging ≥100 kW recorded NBI over the horizon (57 shots), vs 4.34 eV below (77 shots). Only complete NBI traces counted. Shots may occur in both groups. The comparison does not isolate a causal heating effect.
- On 581,928 paired changes per signal, Fourier reduced temperature change RMSE from 109.60 to 100.02 eV vs local. No matched pulse timing test ran.

[Shot scores](artifacts/validation100/per_shot.json) · [Paired intervals and checkpoint hashes](artifacts/validation100/summary.json) · [Slices](artifacts/validation100/slices.json) · [Audit](artifacts/validation100/manifest.json)

## Original 16-shot pilot

**Learning helped on this subset. Global mixing remains inconclusive.** Attention minus local: −0.01187 NRMSE, paired whole-shot bootstrap 95% interval [−0.02253, +0.00194]. Fourier minus local: −0.00292 [−0.02054, +0.01664]. Keep the local model as the reference. These are replay forecasts, not evidence for nonlocal transport.

100 MAST training shots (1,000 windows), 16 validation shots (160 windows), seed 17, 10 epochs, 160 updates per model. Validation selected checkpoints; every learned run reached its minimum at epoch 10. No test evaluation or pulse selection. Intervals describe shot sampling only, not seed or model-selection uncertainty.

| Model | Upstream NRMSE ↓ | Observed input only¹ | Fit s | Predict 160 windows, s |
| --- | ---: | ---: | ---: | ---: |
| Temporal train mean | 1.01379 | 0.96876 | — | — |
| Persistence | 0.71549 | 0.57158 | — | — |
| Direct CNN+LSTM | 0.45683 | 0.44950 | 1.6 | 0.008 |
| Local | 0.43927 | 0.42055 | 126.9 | 1.308 |
| Fourier | 0.43635 | 0.41552 | 27.6 | 0.202 |
| Fourier, no actuators | 0.45828 | 0.43155 | 26.8 | 0.167 |
| Attention | 0.42740 | 0.41104 | 63.8 | 0.660 |

¹ Post-run sensitivity check: 133 windows with at least one valid input profile value. The sparse upstream loader also accepts windows with actuators but **no** profile (187 train, 27 validation). Persistence then uses temporal train means. All learned models still beat persistence on the restricted windows. On the main cohort, attention beat persistence on every shot but lost 17 individual windows. Largest window loss: shot 14911, window 245, +0.30505 window NRMSE.

Attention minus direct: −0.02943 [−0.05395, −0.00331]. Fourier minus its zero-actuator ablation: −0.02193 [−0.03491, −0.01071]. The direct model is a pilot control, not a reproduction of the published CNN+LSTM. Do not compare subset validation scores to the published temporal test scores.

![Validation curves, ranked failures and lead errors](artifacts/pilot/diagnostics.png)

## Original pilot checks and limitations

- The pinned temporal membership filter gives 5,641 / 1,357 / 2,004 shots. Selected 10 windows per shot from 36,677 train and 6,707 validation candidates. Upstream persistence **0.7154929944431121**, absolute difference **0** on identical IDs. Temporal-scale persistence 0.70961. See [scoring convention](README.md#models-and-scoring).
- One real example: train shot 12724, window 23. One 120 × 2 profile, 220 × 4 controls, 10 × 120 × 2 targets. Thomson major radius 0.30–1.49 m. Per signal: 810,439 valid training targets and 124,406 validation targets. Temperature in eV. Density metadata says m⁻³ on 74 stores, `u * a` on 42. Retained native density values without rescaling; SI interpretation remains provisional. Integrated gas absent on 23 stores; masked, never integrated again.
- Attention mean shot RMSE: 146.83 eV and 4.89 × 10¹⁸ density units. On 110,824 observed origin/target pairs per signal, pooled change RMSE: 110.67 eV and 4.64 × 10¹⁸ vs persistence 146.31 eV and 5.07 × 10¹⁸. No pulse-arrival measurement.
- Apple M4 Max CPU, six threads, float32, PyTorch 2.11.0. Fit includes validation. Prediction is one batched pass from prepared tensors, including conversion to release units, not an end-to-end speed benchmark. Target-free checkpoint predictions matched saved attention predictions exactly. Task arrays: 18.8 MB logical cache. Expanding 17 to 116 stores took 92 s; cached verification and window extraction took 5 s. No GPU or paid compute.
- Separate analytic fixture: fitted diffusivities 0.985 and 2.001 vs specified 1 and 2. No limiter interventions on its final rollout. Real conservative modeling lacks validated magnetic geometry, deposition and loss histories. No TORAX, full test, pulse or predict-first experiment ran.

[Curves](artifacts/pilot/curves.json) · [metrics](artifacts/pilot/metrics.json) · [intervals](artifacts/pilot/summary.md) · [failure examples](artifacts/pilot/sensitivity.json) · [resources](artifacts/pilot/resources.json) · [manifest](artifacts/pilot/manifest.json) · [scorecard](artifacts/objectives.md)
