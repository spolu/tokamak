# XXL 1.6M · Does lower forecast error improve transport?

**MAE helps when turbulence is already present. It fails to sustain realistic transport from frame zero.** MAE reduced [fourth-step forecast MSE](../pairs.md) by 26.58% and improved warm radial flux error in 11/16 cases. Yet 15/16 cold runs ended below 8% of their own Gkeyll separatrix flux. Keep the MSE reference for cold starts. Neither fit passes the whole-grid requirement in all 16 cases.

**25 December 2026 · first completed alternative.** Same validation runs, seed, initialization, target order, batch four and train220 calibration. Actual terminal checkpoints, FP32 forecasts. Warm: four observations followed by 100 predictions without resets. Cold: only frame zero observed, then continuous predictions. Both scores use the same final 100 frames per run. All 32 MAE trajectories completed without a numerical stop (12,640 cold and 1,600 warm predictions). Completion does not imply physical validity.

| Terminal metric | MSE | MAE |
|---|---:|---:|
| Cold · median radial turbulent flux error ↓ | 19.39% | undefined (2/16 complete) |
| Warm · median radial turbulent flux error ↓ | 14.02% | **10.80%** |
| Cold · at least half the archived separatrix flux | **16/16** | 1/16 |
| Warm · fluctuation power within tolerance | 21/21 | 21/21 |
| Warm · whole-grid passes | 0/16 | **5/16** |
| Warm · correction MSE ↓ | 3.880 × 10⁻⁷ | **3.823 × 10⁻⁷** |

[Summary](summary.csv) · [Per-case separatrix values](separatrix.csv) · [Radial errors](radial-summary.csv) · [Power](power.csv) · [Screen](screen.csv) · [Correction](correction.csv) · [Violations](violations.csv)

[![Signed turbulent particle flux at the separatrix, by case and initialization](flux.png)](flux.png)

## Cold transport

The median of the 16 signed predicted/Gkeyll flux ratios is **1.50% for MAE vs 111.94% for MSE**. Only `00255` reaches half the archived flux with MAE (79.6%); `00044` reverses direction. MSE is closer in absolute flux in 15/16 runs. The deficit is already visible at the common age of 800–998 µs: MAE reaches a median 3.12% of Gkeyll, with four inward cases. MSE reaches 124.73%, all outward.

The local turbulent flux is the covariance of electron density and radial E×B velocity. It equals the product of their standard deviations and correlation. MAE loses fluctuation amplitude and alignment in cold runs. These are separate case medians, not factors to multiply across cases.

| Final separatrix diagnostic | Cold MSE | Cold MAE | Warm MSE | Warm MAE |
|---|---:|---:|---:|---:|
| Density fluctuation RMS / Gkeyll | 105.0% | 33.9% | 107.1% | 99.8% |
| Radial velocity RMS / Gkeyll | 117.3% | 13.4% | 111.2% | 96.7% |
| Density–velocity correlation (Gkeyll 0.381) | 0.341 | 0.119 | 0.339 | 0.378 |
| Turbulent particle flux / Gkeyll | 111.94% | 1.50% | 108.22% | 94.34% |

All 16 separatrix sites are measurable. Elsewhere nonpositive midplane density invalidates 137 of 544 cold-final run/radius measurements with MAE. The radial score requires all 34 interior radii per run and every run for the median relative L1 error. Two complete profiles cannot determine that median. No imputation, masking or repair. The final cold window fails whole-grid limits in every case for both fits; MAE exceeds the ion-density limit in all 16.

## Warm profiles and validity

MAE reduces the median absolute error in separatrix particle flux from 1.14 to 0.64 × 10²⁰ m⁻² s⁻¹ (12/16 wins). Electron heat flux error at that site rises slightly, from 1.73 to 1.77 kW/m². Across the full profile, median relative L1 error falls for electron heat flux (18.13% → 12.58%), electron temperature (10.28% → 2.74%) and density fluctuation amplitude relative to mean density (10.67% → 7.28%). All 16 profiles are complete for each warm comparison.

Warm nonpositive electron parallel temperatures at positive density fall from 1.152% to 0.161% of all grid samples. MAE still fails the per-run whole-grid screen in 11 cases. Correction MSE measures the distance to physically admissible moments in train32 units, not an intervention. It falls 1.47% on average, with eight paired wins.

## Shaping

Compare positive minus negative triangularity at fixed elongation, |δ|, input power and site. Eight pairs at three midplane sites give 24 correlated contrasts. Warm flux signs match Gkeyll in 17/24 with MAE vs 16/24 with MSE. Both match 3/4 resolved signs. Cold final: 11/21 each on shared support, with only two resolved contrasts (MAE 1/2, MSE 2/2). Three comparisons lack support. No evidence here of a reliable shaping advantage. These local measurements do not measure global confinement.

[Shaping scores](shaping.csv) use the [frozen resolution rule](../../../E4b/compare.py): matching reference-window signs, sufficient samples and an absolute final contrast exceeding twice its block standard error. Each row keeps the MSE comparator on the same support as its alternative.

## Verification

B completed all 400,000 updates. The terminal checkpoint also minimized full reset MSE. Verified the publication ledger for all 967 private objects (54,375,814,680 bytes), including 40 recovery links, and checked the warm fields and case diagnostics against their digests. Recomputed flux ratios, profile support, grid passes and sign counts from the saved diagnostics. The independent retirement checks confirmed both hosts, their disks, IPs and groups absent and watchdog access revoked by 07:44:33 CET. Estimated B lease cost €104.30 including its watchdog, excluding persistent storage and tax.

[Paired reduction](../../endpoints.py) · [Terminal tables and plot](../terminal.py) · [Experiment](../README.md)
