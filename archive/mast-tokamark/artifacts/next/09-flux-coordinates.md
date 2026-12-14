# MAST 09 · Magnetic coordinates pass the projection checks, not the forecast-time check

**Decision: stop before fitting.** A magnetic coordinate can represent these profiles with modest interpolation error. We cannot establish that the equilibrium reconstruction was available at forecast time. Using it as an input could give a model information unavailable to the real forecaster. No model was trained, and there is no coordinate-system forecast ranking.

## What was measured

We used the same training-only cohort as the [energy audit](https://github.com/spolu/tokamak/blob/main/artifacts/next/05-energy-balance.md): 20 development shots, then 80 audit shots with ten archived input profiles each. The cohort favors well-instrumented discharges. No future profile, target mask, validation or test shot entered this calculation. The [projection criteria](https://github.com/spolu/tokamak/blob/5e78044/NEXT_EXPERIMENTS.md) and [implementation](https://github.com/spolu/tokamak/blob/84d95b5/scripts/coordinate_audit.py) were frozen before the 80-shot run.

We mapped the Thomson chord onto the equilibrium mesh, split it at the sampled minimum of normalized poloidal flux and kept each side separate. This matters because the pressure profiles in Experiment 05 disagreed by 19.6% on overlapping surfaces. The minimum need not coincide with the magnetic axis. We never assigned measurements outside the last closed surface to a shell.

For each branch we compared major radius R with ρ = √ψₙ, where ψₙ is poloidal flux normalized from the magnetic axis to the last closed flux surface. We linearly interpolated the signal numerator and observation mask to 60 equally spaced nodes per branch and back, dividing by the reconstructed mask wherever positive. Only originally measured channels reconstructed by **both** grids enter the error. We normalized each variable's RMSE by its training standard deviation and averaged the two errors. This is a round-trip diagnostic, **not benchmark forecast NRMSE**.

The primary equilibrium snapshot is timestamped 5 ms before the input profile. Both sensitivity lags are relative to that same profile, not to the actuator cut. We took medians over windows within shot and then over shots. Brackets below are 95% percentile intervals over 10,000 whole-shot resamples, not physical measurement uncertainties.

## Primary results

| Check | 80-shot audit | Prespecified requirement |
|---|---:|---:|
| Usable shots and origins | 80/80; 596/800 | ≥50 shots; ≥400 origins |
| Retained measured values | 94.18% [93.88, 94.63] | ≥85% |
| R round-trip error | 0.00618 [0.00567, 0.00708] | ≤0.05 |
| ρ round-trip error | 0.00798 [0.00648, 0.00879] | ≤0.05 |
| 90th percentile of shot-median absolute error differences | 0.00358 | ≤0.02 |

Of 204 rejected origins, 161 had empty input profiles, 22 lacked a magnetic axis, 11 had non-increasing branch coordinates and 10 had fewer than 12 measured samples per variable on a branch. No replacements. The median of within-origin absolute error differences was 0.00123 [0.00106, 0.00144]. It need not equal the difference of the table medians.

## Sensitivity to snapshot age

All three timestamp choices worked on the same 576 origins from 80 shots. The final column measures absolute ρ changes on common measured channels versus the snapshot timestamped at the input profile. It does not measure equilibrium accuracy.

| Timestamp lag | Usable origins before intersection | R error, common origins | ρ error, common origins | Median absolute ρ shift |
|---|---:|---:|---:|---:|
| 0 ms | 599 | 0.00666 | 0.00761 | 0 |
| 5 ms | 596 | 0.00620 | 0.00773 | 0.00937 |
| 10 ms | 589 | 0.00618 | 0.00701 | 0.01542 |

Small interpolation errors coexist with increasing coordinate shifts. These checks do not establish that the same magnetic surface can be followed for 50 ms.

## Why no forecast comparison

The equilibrium metadata in all 100 stores exposed a physical time coordinate but no verified publication time, delivery delay or revision history. The [TokaMark dataset card](https://huggingface.co/datasets/UKAEA-IBM-STFC/tokamark-v1) identifies the equilibrium as derived from EFIT. [Rousseau et al., §3.1.1](https://arxiv.org/pdf/2602.10132v3) describe routine **post-discharge** reconstruction. Subtracting 5 or 10 ms from the input timestamp does not make an offline solution available during a discharge.

A valid forecast comparison needs timestamped as-issued equilibrium estimates or a separately validated causal reconstruction using only available diagnostics. Until then, these maps support retrospective analysis only. This gate is independent of the missing energy-balance terms in Experiment 05.

Reproduce after Experiment 05 with `uv run --locked python scripts/coordinate_audit.py`. [Aggregate outputs and exclusions](https://github.com/spolu/tokamak/blob/main/artifacts/next/09-coordinate-checks.json) · [Paper](https://github.com/spolu/tokamak/blob/main/report/mast-forecasting.pdf).
