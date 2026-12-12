# First CPU pilot — temporal validation only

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

## Checks and limitations

- The pinned temporal membership filter gives 5,641 / 1,357 / 2,004 shots. Selected 10 windows per shot from 36,677 train and 6,707 validation candidates. Upstream persistence **0.7154929944431121**, absolute difference **0** on identical IDs. Temporal-scale persistence 0.70961. See [scoring convention](README.md#models-and-scoring).
- One real example: train shot 12724, window 23. One 120 × 2 profile, 220 × 4 controls, 10 × 120 × 2 targets. Thomson major radius 0.30–1.49 m. Per signal: 810,439 valid training targets and 124,406 validation targets. Temperature in eV. Density metadata says m⁻³ on 74 stores, `u * a` on 42. Retained native density values without rescaling; SI interpretation remains provisional. Integrated gas absent on 23 stores; masked, never integrated again.
- Attention mean shot RMSE: 146.83 eV and 4.89 × 10¹⁸ density units. On 110,824 observed origin/target pairs per signal, pooled change RMSE: 110.67 eV and 4.64 × 10¹⁸ vs persistence 146.31 eV and 5.07 × 10¹⁸. No pulse-arrival measurement.
- Apple M4 Max CPU, six threads, float32, PyTorch 2.11.0. Fit includes validation. Prediction is one batched pass from prepared tensors, including conversion to release units, not an end-to-end speed benchmark. Target-free checkpoint predictions matched saved attention predictions exactly. Task arrays: 18.8 MB logical cache. Expanding 17 to 116 stores took 92 s; cached verification and window extraction took 5 s. No GPU or paid compute.
- Separate analytic fixture: fitted diffusivities 0.985 and 2.001 vs specified 1 and 2. No limiter interventions on its final rollout. Real conservative modeling lacks validated magnetic geometry, deposition and loss histories. No TORAX, full test, pulse or predict-first experiment ran.

**Next experiment:** repeat the matched comparison on the nested 1,000-shot training subset with a larger fixed validation cohort and three seeds. Estimate attention minus local before opening the test split.

[Curves](artifacts/pilot/curves.json) · [metrics](artifacts/pilot/metrics.json) · [intervals](artifacts/pilot/summary.md) · [failure examples](artifacts/pilot/sensitivity.json) · [resources](artifacts/pilot/resources.json) · [manifest](artifacts/pilot/manifest.json) · [scorecard](artifacts/objectives.md)
