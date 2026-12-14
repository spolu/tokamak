# M-1 · First matched seed verified

13 December 2026 · Interim check · **One of five seeds, not a ranking**

All four seed-17 checkpoints passed independent checks. All four H100s are working through their next assignments. Training remains on track for approximately 20:15 CET, with early stopping possible.

| Past-only model | Profile NRMSE | Observed origins | Full history | Heating peak MAE (eV) |
|---|---:|---:|---:|---:|
| A · Stacked + Fourier | 0.41524 | 0.28370 | 0.27661 | 149.1 |
| B · GRU + Fourier | 0.41363 | 0.28103 | 0.27434 | 158.5 |
| C · Temporal attention + Fourier | 0.41001 | 0.27937 | 0.27202 | 121.1 |
| D · Temporal + spatial attention | 0.41527 | 0.28165 | 0.27466 | 159.5 |

Lower is better. The primary D − C contrast was **+0.00526** on this seed. The design requires the five-seed paired shot interval and at least four seed wins before calling a direction.

For context, the archived past-only Wide24 model scored 0.44216 on the same seed. The new models also receive much more history and magnetic sensor data, use auxiliary losses and forecast all leads directly. This is not a controlled comparison of architectures against Wide24, nor evidence of physical heat transport.

The report set contains 1,257 validation shots and 12,570 windows. Of those, 10,177 had an observed origin; 8,646 had at least one observation for each variable at each of ten historical frames. Heating peak MAE uses 72 retrospectively selected sustained starts. The official test shots remain sealed.

All five per-fit file hashes, the selection and stopping records, and the matched eviction masks passed. Rescoring the returned forecasts reproduced the saved profile metrics exactly. CPU checkpoint replay on the two isolated and 72 sustained starts reproduced the recorded arrival errors; the largest forecast discrepancy was below 0.000005 evaluator standard deviations.

No change to the sealed 20-fit plan. [Design and decision rule](https://github.com/spolu/tokamak/blob/main/M_EXPERIMENTS.md) · [Launch and allocation](https://github.com/spolu/tokamak/blob/main/artifacts/m/M-1-launch-status.md)
