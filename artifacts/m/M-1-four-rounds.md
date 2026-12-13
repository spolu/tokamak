# M-1 · Four matched seeds verified

13 December 2026 · 19:38 CET · **16/20 fits complete**

**Fourier and spatial attention split the first four seeds 2–2.** Neither can reach the four wins required by the [decision rule](https://github.com/spolu/tokamak/blob/main/M_EXPERIMENTS.md#comparisons-fixed-before-fitting). The primary comparison will therefore remain unresolved, whatever the last seed or the final paired interval shows. This does not establish equivalence.

The other finding is more consistent: each M-1 model lowered profile error relative to past-only Wide24 on all four matched seeds. The mean reductions range from 5.9% to 7.2%. The M models also use longer histories, magnetic observations, joint supervision and direct forecasts. This comparison cannot attribute the gains to a particular change.

| Past-only forecast | Mean profile NRMSE | Seed SD |
|---|---:|---:|
| Archived Wide24 | 0.44330 | 0.00134 |
| A · Stacked history + Fourier | 0.41486 | 0.00105 |
| B · GRU + Fourier | 0.41133 | 0.00213 |
| C · Temporal attention + Fourier | 0.41558 | 0.00558 |
| D · Temporal + spatial attention | 0.41695 | 0.00176 |

Lower is better. These are validation forecasts, not checkpoint-selection scores. D minus C was +0.00526, +0.00758, −0.00186 and −0.00550 for seeds 17–20. We checked the contrasts from paired scores on the same 1,257 discharges. Independent rescoring reproduced the stored metrics for all 16 fits, and CPU checkpoint replay matched the arrival errors on the event panels.

All four H100s are running their final seed. Training should finish around **20:10 CET**, followed by retrieval, release and independent five-seed scoring. The 20-fit plan and 12-hour aggregate cap are unchanged. The official test shots remain sealed.

[Training and verification](https://github.com/spolu/tokamak/blob/main/artifacts/m/README.md) · [Updated research paper on the original controls](https://github.com/spolu/tokamak/blob/main/report/mast-forecasting.pdf)
