# XXL 1.6M · Does lower forecast error improve transport?

**Only relative L2 passes the warm screen: 16/16 stable, 21/21 power checks. Keep MSE as the cold-start transport reference.** All three alternative losses reduce [fourth-step forecast MSE](../pairs.md) by 23–27%. None matches MSE’s cold transport. Across the four models, no run passes the whole-grid check over its entire cold trajectory. The final-window checks below are less demanding.

**25 December 2026 · all three alternatives complete.** Same validation runs, seed, initialization, target order, batch four and train220 calibration. Actual terminal checkpoints, FP32 forecasts. Warm: four observations followed by 100 predictions without resets. Cold: only frame zero observed, then continuous predictions. Both scores use the same final 100 frames per run. Each alternative finished all 32 trajectories without a numerical stop (12,640 cold and 1,600 warm predictions per model). Completion does not imply physical validity.

| Terminal metric | MSE | RMSE | MAE | Relative L2 |
|---|---:|---:|---:|---:|
| Cold · median radial turbulent flux error ↓ | 19.39% | undefined | undefined | undefined |
| Cold · complete radial profiles | 16/16 | 5/16 | 2/16 | 15/16 |
| Warm · median radial turbulent flux error ↓ | 14.02% | 16.14% | **10.80%** | 13.94% |
| Cold · at least half the archived separatrix flux | **16/16** | 7/16 | 1/16 | 9/16 |
| Cold · inward separatrix flux | 0/16 | 9/16 | 1/16 | 6/16 |
| Cold · median signed flux / Gkeyll | 111.94% | −0.66% | 1.50% | 82.59% |
| Cold · final-window whole-grid passes | 0/16 | 0/16 | 0/16 | **13/16** |
| Warm · fluctuation power within tolerance | 21/21 | 20/21 | 21/21 | 21/21 |
| Warm · whole-grid passes | 0/16 | 0/16 | 5/16 | **16/16** |
| Warm · correction MSE ↓ | 3.880 × 10⁻⁷ | 3.657 × 10⁻⁷ | 3.823 × 10⁻⁷ | **3.208 × 10⁻⁷** |

[Summary](summary.csv) · [Per-case separatrix values](separatrix.csv) · [Radial errors](radial-summary.csv) · [Power](power.csv) · [Screen](screen.csv) · [Correction](correction.csv) · [Violations](violations.csv)

[![Signed turbulent particle flux at the separatrix, by case and initialization](flux.png)](flux.png)

## Relative L2 · warm success, cold reversals

Warm radial flux error is nearly unchanged from MSE (eight paired wins). Correction MSE drops 17.33%, with 11/16 wins. All 16 meet the calibrated limits; this does not mean every cell is physical. The median separatrix flux is 84.50% of Gkeyll warm and 82.59% cold. The similar medians hide a major difference.

- At 800–998 µs, 15/16 cold runs reach half the reference flux, all outward. At the final window only 9/16 reach half. Six reverse direction.
- At κ = 1.2 and |δ| = 0.15, **both signs of δ at 0.1, 0.5 and 1 MW** end between −0.62% and −0.31% of Gkeyll. Density–velocity correlation is negative in all six. At 5 MW, the two runs instead reach 198% and 203%. No such reversal occurs at κ = 1.8 and |δ| = 0.6. This split cannot isolate elongation from |δ|.
- The six reversals all pass the final-window grid check. Over the entire cold trajectory, no case passes the grid check. Physical limits alone do not measure transport accuracy.
- Three missing radii in `00255` block the cold radial median. For any nonnegative completion its possible range is **77.50–86.86%**, well above MSE’s 19.39%. These are order-statistic bounds, not an estimate. All 16 separatrix sites are measurable.

## RMSE · nine cold reversals

RMSE and relative L2 differ by only 0.062% on reset MSE. Yet RMSE exceeds the warm electron parallel-temperature violation limit in every case. It also misses the ion temperature fluctuation-power check in the scrape-off layer (median power ratio 1.529). The warm median radial flux error is 16.14%, versus 14.02% for MSE. RMSE improves 11/16 individual cases, so the median error and paired win count favor different fits.

At 800–998 µs, ten cold cases reach half the reference flux. Seven do so at the end. The other nine have weak inward flux (−1.91% to −0.62% of Gkeyll) and negative density–velocity correlation. They include all six relative L2 reversals plus the three lower-power runs at κ = 1.8, δ = −0.6. All four 5 MW cases keep outward flux. Thirty-seven missing radii leave only five complete final profiles, insufficient to determine the median radial error.

## MAE · cold transport

The median of the 16 signed predicted/Gkeyll flux ratios is **1.50% for MAE vs 111.94% for MSE**. Only `00255` reaches half the archived flux with MAE (79.6%); `00044` reverses direction. MSE is closer in absolute flux in 15/16 runs. The deficit is already visible at the common age of 800–998 µs: MAE reaches a median 3.12% of Gkeyll, with four inward cases. MSE reaches 124.73%, all outward.

The local turbulent flux is the covariance of electron density and radial E×B velocity. It equals the product of their standard deviations and correlation. MAE loses fluctuation amplitude and alignment in cold runs. These are separate case medians, not factors to multiply across cases.

| Final separatrix diagnostic | Cold MSE | Cold MAE | Warm MSE | Warm MAE |
|---|---:|---:|---:|---:|
| Density fluctuation RMS / Gkeyll | 105.0% | 33.9% | 107.1% | 99.8% |
| Radial velocity RMS / Gkeyll | 117.3% | 13.4% | 111.2% | 96.7% |
| Density–velocity correlation (Gkeyll 0.381) | 0.341 | 0.119 | 0.339 | 0.378 |
| Turbulent particle flux / Gkeyll | 111.94% | 1.50% | 108.22% | 94.34% |

All 16 separatrix sites are measurable. Elsewhere nonpositive midplane density invalidates 137 of 544 cold-final run/radius measurements with MAE. The radial score requires all 34 interior radii per run and every run for the median relative L1 error. Two complete profiles cannot determine that median. No imputation, masking or repair. The final cold window fails whole-grid limits in every case for both fits; MAE exceeds the ion-density limit in all 16.

## MAE · warm profiles and validity

MAE reduces the median absolute error in separatrix particle flux from 1.14 to 0.64 × 10²⁰ m⁻² s⁻¹ (12/16 wins). Electron heat flux error at that site rises slightly, from 1.73 to 1.77 kW/m². Across the full profile, median relative L1 error falls for electron heat flux (18.13% → 12.58%), electron temperature (10.28% → 2.74%) and density fluctuation amplitude relative to mean density (10.67% → 7.28%). All 16 profiles are complete for each warm comparison.

Warm nonpositive electron parallel temperatures at positive density fall from 1.152% to 0.161% of all grid samples. MAE still fails the per-run whole-grid screen in 11 cases. Correction MSE measures the distance to physically admissible moments in train32 units, not an intervention. It falls 1.47% on average, with eight paired wins.

## Shaping

Compare positive minus negative triangularity at fixed elongation, |δ|, input power and site. Eight pairs at three midplane sites give 24 correlated contrasts. Warm flux signs match Gkeyll in 17/24 with MAE vs 16/24 with MSE. Both match 3/4 resolved signs. Cold final: 11/21 each on shared support, with only two resolved contrasts (MAE 1/2, MSE 2/2). Three comparisons lack support. No evidence here of a reliable shaping advantage. These local measurements do not measure global confinement.

RMSE matches 13/24 warm flux signs and 7/24 cold (4/4 and 1/4 resolved). Relative L2 matches 18/24 warm flux signs versus MSE’s 16/24 and 16/24 cold versus 14/24. It matches all four resolved contrasts in each window. These small counts do not outweigh the cold transport failures.

[Shaping scores](shaping.csv) use the [frozen resolution rule](../../../E4b/compare.py): matching reference-window signs, sufficient samples and an absolute final contrast exceeding twice its block standard error. Each row keeps the MSE comparator on the same support as its alternative.

## Verification

A completed 400,000 updates and reached its best full reset MSE at the terminal checkpoint. Verified 967 objects (54,375,829,926 bytes), all 40 recovery links and warm field digests. Cross-checked the summaries against saved case diagnostics. Worker, watchdog and dedicated resources independently verified absent; access revoked by 09:10:37 CET. Estimated A lease cost €104.18 for the completed fit with watchdog, before storage and tax. [Campaign totals](../README.md#closeout) include the failed preflight.

B completed all 400,000 updates. The terminal checkpoint also minimized full reset MSE. Verified the publication ledger for all 967 private objects (54,375,814,680 bytes), including 40 recovery links, and checked the warm fields and case diagnostics against their digests. Recomputed flux ratios, profile support, grid passes and sign counts from the saved diagnostics. The independent retirement checks confirmed both hosts, their disks, IPs and groups absent and watchdog access revoked by 07:44:33 CET. Estimated B lease cost €104.30 including its watchdog, excluding persistent storage and tax.

C also completed 400,000 updates; terminal and best reset checkpoints coincide. Its full training MSE was 0.00212755 over 173,963 origins, versus 0.00246092 on validation. Verified 967 objects (54,375,668,590 bytes), 40 recovery links and all 16 warm field digests. Cross-checked the summaries against saved case diagnostics. Worker, watchdog and dedicated resources independently verified absent; access revoked by 08:51:39 CET. Estimated C lease cost €104.00 including watchdog, excluding persistent storage and tax.

[Paired reduction](../../endpoints.py) · [Terminal tables and plot](../terminal.py) · [Experiment](../README.md)
