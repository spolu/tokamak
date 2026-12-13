# MAST C2/D2 · all 60 fits admitted on four H100s

**13 December 2026, 21:42 CET.** All twelve variants passed profiling. Four dedicated M nodes started with C2.0 and D2.0, seeds 17 and 18. Each node has 15 assignments. The complete comparison uses five seeds per model, one common 26-epoch ceiling and patience eight.

Each of the four initial fits completed its first 221 updates with finite losses: 109–111 seconds of training for C2.0 and 141 seconds for D2.0. All 200 local tests passed.

**Estimated timing:** first matched seed around 22:45 CET tonight, all ten scale-only fits around 00:40, and all six stages around 12:40 CET on 14 December. Estimates use measured median update times, selection, checkpoint and reporting allowances without early stopping. They exclude independent offline review.

This is a launch report, not a forecast result. We will compare each intervention against its immediate predecessor in **both** families: scale → predicted magnetic geometry → flux-surface context → thermodynamic state → conservation → conductive power plus residual. We separately test whether each change benefits spatial attention more than Fourier mixing.

## Measured H100 profiles

| Model | Parameters | Median ms/update | p95 ms | Peak GB | Shell windows / 256 |
|---|---:|---:|---:|---:|---:|
| C2.0 | 3030480 | 485.3 | 490.8 | 42.28 | — |
| D2.0 | 3030864 | 638.4 | 641.3 | 48.88 | — |
| C2.2 | 3030480 | 500.1 | 507.1 | 42.29 | — |
| D2.2 | 3030864 | 628.2 | 641.1 | 48.89 | — |
| C2.3 | 3040848 | 521.8 | 527.2 | 43.18 | — |
| D2.3 | 3041232 | 670.6 | 677.9 | 49.78 | — |
| C2.1 | 3041312 | 538.4 | 540.5 | 43.23 | — |
| D2.1 | 3041696 | 665.6 | 669.1 | 49.83 | — |
| C2.4 | 3056866 | 530.2 | 532.8 | 43.55 | 74 |
| D2.4 | 3057250 | 679.6 | 682.0 | 50.14 | 85 |
| C2.5 | 3056930 | 543.6 | 545.1 | 43.59 | 90 |
| D2.5 | 3057314 | 670.6 | 675.1 | 50.19 | 97 |

All probes ran in float32 at batch 256 without microbatching or OOM. Five warmups and 100 synchronized measured updates per variant, followed by full selection and initialized AdamW checkpoint round-trip. Restored outputs matched exactly. Each node reused its own verified data; no new raw data transfer.

The last column counts training windows with at least one native channel on the conservative path after the probe. The maximum relative global balance defect was 5.33 × 10⁻⁷. This checks accounting, **not** heat-flux identification. Report-set coverage, fallback errors and limiter use still need evaluation. All four conservative models must forecast the entire cohort.

## Admission

The most expensive pair would require 49,260 seconds at 30 epochs and 44,535 at 27. **26 epochs** fits every 43,200-second stage limit, with a maximum of 42,965 seconds and a maximum individual projection of 4,657 seconds. C2/D2 differences will be budget-matched; the scale comparison with the older 30-epoch M-1 fits will not be. Independent CPU replay reverified all ten archived C/D fits.

The six stages reserve **69.832 aggregate H100-hours** including setup, profiling and release, not 69.832 hours elapsed. That is about €200 of compute at the listed €2.8665/hour if the entire reservation were consumed. Actual time will come from the separate allocation ledger after release. The original-series hosts remain stopped. No test shots or future actuator traces are used.

[Protocol and fallback rules](https://github.com/spolu/tokamak/blob/6e135c6/artifacts/m/CD2-protocol.md) · [Architecture](https://github.com/spolu/tokamak/blob/6e135c6/M_EXPERIMENTS.md) · [Verification code](https://github.com/spolu/tokamak/blob/3d315b6/scripts/cd_scores.py)

Sealed plan SHA-256: `9b64204770007c4634dffd8a4b2c20dd565fb6e572cb1ddc8f1646be73eee26d`.
