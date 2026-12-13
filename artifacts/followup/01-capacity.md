# MAST 01 · Wider spatial reach explains much of the Fourier gain

**Dilation closed 64% of the gap between the ordinary stencil and Wide24 at matched capacity.** Wide24 still lowered mean profile error by 0.51% relative to the dilated model. It won seven of ten seeds overall and all ten on observed origins. The evidence supports a small residual advantage over these controls, not a requirement for Fourier mixing.

## What changed

We trained two width-91 models with the same 803,742 parameters each, 0.55% fewer than Wide24. Four ordinary three-point convolutions can reach four cells on either side per rollout step. Dilations 1, 2, 4 and 8 extend that reach to fifteen. Across ten steps, even this finite stencil can span the grid. Wide24 mixes the whole radius at each step. The models share the lift and readout design, control inputs and ten-step rollout. Boundary treatment and per-layer structure still differ.

We used recorded-actuator replay, not live inputs: 56,410 windows from 5,641 training shots, 100 separate shots for checkpoint selection and 12,570 windows from 1,257 validation shots for reporting. We reused the frozen Fourier and narrow Local runs. All models used seeds 17–26, matched batch order, AdamW, batch 256, at most 50 epochs and patience eight. This exploratory comparison replaces the four-seed snapshot. No temporal test data.

## Forecast errors

Lower is better. Mean ± sample SD across seeds. The observed subset retains 10,177 windows from all 1,257 shots. The last two columns give temperature RMSE at 50 ms and pooled change RMSE where both endpoints were measured.

| Model | Profile NRMSE | Observed origins | 50 ms (eV) | Change (eV) |
|---|---:|---:|---:|---:|
| Local | 0.44376 ± 0.00195 | 0.31870 | 158.22 | 100.53 |
| FNO12 | 0.43471 ± 0.00104 | 0.30564 | 153.80 | 96.34 |
| Stencil91 | 0.43580 ± 0.00176 | 0.30973 | 155.47 | 98.07 |
| Dilated91 | 0.43190 ± 0.00343 | 0.30475 | 154.35 | 96.72 |
| Wide24 | 0.42971 ± 0.00100 | 0.29968 | 152.15 | 94.43 |

| Candidate − reference | NRMSE difference [95% interval] | Seed wins | Shots worse |
|---|---:|---:|---:|
| FNO12 − Local | −0.00905 [−0.01054, −0.00757] | 10/10 | 400 |
| Stencil91 − Local | −0.00796 [−0.00865, −0.00729] | 10/10 | 243 |
| Dilated91 − Stencil91 | −0.00390 [−0.00453, −0.00329] | 8/10 | 423 |
| Wide24 − Stencil91 | −0.00609 [−0.00777, −0.00440] | 10/10 | 487 |
| Wide24 − Dilated91 | −0.00219 [−0.00376, −0.00061] | 7/10 | 552 |

We averaged seed-specific errors within shots, then resampled paired discharges 10,000 times. Intervals describe shot variation conditional on these fits, not variability from retraining. On observed origins Wide24 reduced NRMSE by 0.01005 [0.00856, 0.01154] versus Stencil91 and 0.00507 [0.00373, 0.00643] versus Dilated91. The 64% figure is a ratio of mean differences (0.00390 / 0.00609), not a causal decomposition.

## Heating and cost

At 1.15 m across 72 sustained starts, peak temperature-rise MAE was 77.0 ± 7.2 eV for Stencil91, 71.4 ± 13.5 for Dilated91 and 64.5 ± 6.4 for Wide24. Wide24 minus Stencil91 was −12.5 [−19.9, −5.3] eV; Wide24 minus Dilated91 was inconclusive at −6.9 [−14.5, +0.5] eV, with five seed wins. Neither contrast resolved a timing gain. [Radial analysis](https://github.com/spolu/tokamak/blob/main/artifacts/followup/02-heating.md).

| Model | Parameters | H100 ms/update | Peak GB | Total epochs | Training h |
|---|---:|---:|---:|---:|---:|
| Local | 103,058 | 32.1 | 11.27 | 470 | 0.92 |
| FNO12 | 106,386 | 33.2 | 1.96 | 446 | 0.89 |
| Stencil91 | 803,742 | 116.9 | 29.81 | 462 | 3.44 |
| Dilated91 | 803,742 | 118.6 | 8.14 | 401 | 3.00 |
| Wide24 | 808,210 | 33.4 | 2.68 | 400 | 0.80 |

Times are medians of 100 synchronized updates after warmup. Memory is peak allocated, decimal GB. Training hours sum epoch training time across ten seeds; the two new controls consumed 6.54 runner hours including overhead. All 20 returned fits passed hash and score checks. We independently reproduced all 15 profile contrasts and shot intervals from private per-shot scores.

**Size limit.** The width-512 controls fit in memory but projected to 7.02 and 7.17 hours per fit, above the two-hour cap. We did not train them. No matched-capacity conclusion applies to XL48. Forecast gains do not identify physical heat transport.

[Scores and lead errors](https://github.com/spolu/tokamak/blob/main/artifacts/followup/01-scores.json) · [Learning curves](https://github.com/spolu/tokamak/blob/main/artifacts/followup/01-curves.json) · [Large-model gate](https://github.com/spolu/tokamak/blob/main/artifacts/followup/01-capacity-gate.json)
