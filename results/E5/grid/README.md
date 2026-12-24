# E5 · Physical quality during training

**24 December · Endpoint comparison.** The two E5 models fail the strict grid test in all 16 cases, yet their violations differ in magnitude. XXL needs **28.7% less mean squared correction** than XL. Its correction MSE is near the archived solver’s, even though its nonpositive parallel electron temperatures are far more frequent. The strict test measures frequency per condition and run. The continuous score measures distance averaged over the whole state.

| Endpoint | Cold flux error ↓ | Warm flux error ↓ | Cold ≥ half flux ↑ | Power ↑ | Grid ↑ | Correction MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Original XL 400k | 77.8% | 31.6% | 0/16 | 12/21 | 11/16 | 1.981 × 10⁻⁷ |
| XL 1.6M | 43.2% | 21.4% | 15/16 | 19/21 | 0/16 | 5.440 × 10⁻⁷ |
| XXL 1.6M | **19.4%** | **14.0%** | **16/16** | **21/21** | 0/16 | 3.880 × 10⁻⁷ |

[![Five physics checks and correction MSE against optimizer updates](curves.png)](curves.png)

[Measurements](curves.csv) · [Correction by field](contributions.csv) · [Gkeyll reference](reference.csv) · [Reduction and plot](curves.py)

Gkeyll’s final windows score **3.943 × 10⁻⁷**. A lower number does not mean a better forecast: a smooth, inaccurate field can satisfy all the inequalities. Ion density and parallel second moment together account for **87–92%** of the squared correction across these endpoints. Those are components of the nearest joint correction, not independent causes. No model passes the original physical screen.

## Closed · 120/120 warm and 119/120 cold

**The cold sweep reached its time limit during the XXL 1.56M checkpoint** (390k updates). We verified 11 of its 16 complete trajectory files; five cases and the checkpoint summary are missing. We retained the 11 files privately but excluded the entire panel from all curves and statistics. The 1.6M endpoint was already available. No extension, retry or substitution.

**No warm checkpoint passes the grid limits in all 16 runs.** The best count is 14/16. Seven checkpoints pass all 21 power checks; each of those seven passes the grid limits in **0/16** runs. Power is fully measurable at 92/120 checkpoints. A missing test is not a measured failure.

All 3,728 newly evaluated trajectories in these panels reached the archive endpoint. Numerical completion does not guarantee positive densities or usable profiles. Only **46/120 warm and 23/119 cold** panels have complete radial errors for all 16 cases. The three reused endpoints per start are included in checkpoint counts, not in the new trajectory total.

**The best warm statistical losses do not guarantee sustained cold transport.** The original XXL 1.6M schedule reaches its lowest [warm power and signed flux losses](../losses/README.md) at 1.44M targets. That checkpoint passes all 21 warm power tests and has 13.6% warm radial flux error. But from a cold start it predicts inward flux in 8/16 cases. Just 5/16 reach half the positive archived flux. Its median forecast/Gkeyll separatrix ratio is 0.0046. The endpoint reaches half in 16/16 despite slightly higher warm losses.

| XXL targets | Warm power passes | Warm radial error | Cold ≥ half | Cold inward | Cold radial profiles |
|---|---:|---:|---:|---:|---:|
| 1.36M | 21/21 | 19.5% | 14/16 | 1 | 12/16 |
| 1.44M | 21/21 | 13.6% | 5/16 | 8 | 9/16 |
| 1.48M | 17/21 | 22.8% | 6/16 | 8 | 12/16 |
| 1.52M | 19/21 | 13.1% | 8/16 | 7 | 9/16 |
| 1.60M | 21/21 | 14.0% | 16/16 | 0 | 16/16 |

All five rows have 16 measurable cold separatrix fluxes. The last column counts cases with all 34 interior radial cells measurable, not physical passes. Only the endpoint in this table supports a 16-run cold radial median. All five fail the whole-grid warm test in every case.

**Cold XXL transport splits into two groups at 1.28M targets.** At 1.24M, all 16 cases reach half the archived separatrix flux, the median forecast/Gkeyll ratio is 0.957 and the median radial flux error is 20.0%. At 1.28M, seven cases retain 72–128% of the archived flux. The other nine produce only −1.93% to +0.31%, including six weak reversals. The median ratio falls to 0.002; 14/16 individual ratios fall. All 16 separatrix sites remain measurable, but only 14 radial profiles do. Meanwhile the warm grid pass count rises from 0 to 4 and warm power passes fall from 18 to 13. These are adjacent checkpoints from one fit, not independent trials.

**All 16 cold XXL trajectories predict inward separatrix flux at 960k targets**, against positive archived flux. At 1M, every forecast lies within 1.7% of zero in units of its own archived flux. At 1.04M all 16 predict outward flux and 14 reach at least half the archived value. The median forecast/Gkeyll ratio changes from −0.118 to 0.001 to 0.784. All three checkpoints have complete separatrix support, but only 12, 10 and 8 complete radial profiles respectively. The 1.04M checkpoint also passes 13/16 warm grid checks and 17/21 warm power checks. This is the original 1.6M schedule, **not** the [new 1M fit](../short/README.md).

**Cold transport can change sharply between adjacent checkpoints.** XXL reaches half the archived separatrix flux in 10/16 runs at 800k targets but just 1/16 at 840k. Both have all 16 separatrix measurements. The median forecast/Gkeyll ratio falls from 0.919 to 0.182; 11 of 16 individual ratios fall. Only 12 and 10 runs respectively have complete radial profiles, so neither has a 16-run radial error median. At 640k, all 16 XXL profiles are measurable but the median error is 86.5% and only 1/16 reaches half the separatrix flux.

At **320k targets**, E5 XL passes the warm grid test in 14/16 runs but just 1/21 power checks. At **920k targets**, XXL has the lowest warm correction MSE observed so far (7.88 × 10⁻⁸), yet passes only 9/16 grid and 9/21 power checks. Neither measure alone captures physical quality.

**XXL’s grid and power checks move in opposite directions.** At 160k targets, XXL passes the whole-grid test in **13/16** runs but just **3/21** power checks. At 1.6M it passes **0/16** and **21/21**. Warm radial flux error drops from 60.9% to 14.0%. The whole-state correction is similar at those two checkpoints (3.98 vs 3.88 × 10⁻⁷). This is a retrospective comparison, not a new selection rule.

The trajectories are not monotonic. At 800k, 1M and 1.2M targets, warm correction MSE in units of 10⁻⁶ is 0.486 → 2.12 → 0.339 for XL and 0.221 → 0.839 → 0.382 for XXL. Both show a spike near the [short-forecast error increase](../progress.md) at 1M. The data do not establish a common cause.

The [XXL loss diagnostics](../losses/README.md) separate first-step violations from feedback, measure boundary bias and follow three candidate losses over all 40 warm checkpoints.

**The binary grid screen misses a large change.** Between 400k and 1.6M targets, E5 XL’s warm correction MSE falls **58.6%** (1.315 × 10⁻⁶ to 5.440 × 10⁻⁷) even though both checkpoints pass zero grid tests out of 16. At 1.4M it passes two. Power passes rise from 5 to 19. Over the same interval XXL’s correction falls **29.5%** (5.503 × 10⁻⁷ to 3.880 × 10⁻⁷) and power passes rise from 9 to 21, also with zero grid passes. At 400k targets only 6/16 XL and 12/16 XXL warm profiles are complete. These measurements do not establish a monotonic trend between checkpoints. The original XL’s correction drops from 1.068 × 10⁻⁵ at 100k targets to 1.981 × 10⁻⁷ at 400k. Its 100k power panel is incomplete, not 21 measured failures.

At **400k sampled targets** (100k optimizer updates), E5 XL 1.6M already sustains at least half the archived separatrix flux in **12/16** runs. The original XL 400k endpoint does so in **0/16**. Their training data, startup coverage and learning-rate schedules differ. This is not a controlled comparison of dataset size.

The original XL reaches half the archived flux in 7/16 cases at 200k targets, versus 0/16 at its endpoint. Even the E5 fits can lose sustained transport mid-training: XL reaches half the archived reference in 0/16 cases at 600k and XXL in 0/16 at 1M. Nonpositive midplane densities prevent complete radial comparisons: only 2/16 profiles at this E5 checkpoint and 8/16 at the original XL’s 100k-target checkpoint have support across all 34 cells. The missing medians appear as ticks below the error panel. At the original 100k point, two cases reach half the reference flux, 13 fall below and one lacks separatrix support.

## Checkpoint coverage

Each point represents 16 cases. The correction axis is logarithmic. Ticks below a panel identify missing statistics, not zero error or zero passes. A cross marks a missing checkpoint panel and breaks the line. The header counts measured checkpoints by start type, including the three reused endpoints. The comparison covers 40 saved checkpoints each from the original XL 400k and the two E5 1.6M fits. No training, checkpoint selection or test data. For each of the 117 intermediate states, the plan was to run the same 16 validation simulations twice in FP32, with TF32 off, one trajectory at a time per GPU.

| Model | Warm panels | Complete warm radial errors | Cold panels | Complete cold radial errors |
|---|---:|---:|---:|---:|
| Original XL 400k | 40 | 13 | 40 | 12 |
| XL 1.6M | 40 | 18 | 40 | 7 |
| XXL 1.6M | 40 | 15 | 39 | 4 |

**Archive and cleanup.** The private `e5/grid-01/` archive holds 1,872 new warm and 1,867 new cold windows. Verified 3,974 objects (186,122,978,916 bytes), including all 116 complete cold reports and the 11 unscored cold windows. The deadline prevented the cold worker from writing its terminal success manifest. We verified the saved file hashes against the worker inventory, checked every scored trajectory link and read back the 11 unscored windows in full. The [archive helper](../../../e1/grid_window.py) preserves the native target clock even when the warm replay omits revision metadata. Both GPU hosts, the independent watchdog, dedicated disks, temporary IPs, security groups and watchdog credentials were removed and independently checked. Estimated leases: €3.83 warm (both attempts), €27.84 cold and €0.41 watchdog, **€32.08 total**, excluding storage and tax.

- **Warm:** four native frames before the last 100 targets, then no observations. Measure radial turbulent particle flux error, fluctuation power, grid pass count and the continuous validity score below.
- **Cold:** the standardized initial frame and three null slots, then uninterrupted prediction to archive end. Measure final-window radial flux error and the number of cases reaching half the Gkeyll separatrix turbulent flux. The original 400k cold control also uses null slots, as in E4b.
- **Support:** matched final 200 µs. Archive each scored window and its clock privately. A numerical stop is a failed case, never a successful shortened window. Leave incomplete panel statistics undefined and report coverage. Never fill gaps from prediction MSE or neighboring steps.

## Whole-state physical correction MSE

For each predicted cell, compute the smallest squared change in the nine native fields needed to reach the **closed** set of admissible moments. Use common train32 field standard deviations as units. For each species require nonnegative density, nonnegative second moments, and $M_0 M_{2\parallel} \ge M_1^2$. Potential is unrestricted. The two species project independently; the parallel moment triplet must be corrected jointly. This is a diagnostic only: predictions feed back unchanged.

$$
L_{\mathrm{phys}}=\operatorname{mean}_{\mathrm{run},t,x,y,z}
\left[\min_{v\in\mathcal C}\frac{1}{9}\sum_j\left(\frac{u_j-v_j}{\sigma_{j,32}}\right)^2\right].
$$

Lower is better. Every cell contributes, including zero penalty for admissible cells. A violation twice as far outside the physical set costs four times as much. The metric does not divide by density and does not compare the prediction to future truth. A zero-temperature boundary has zero distance to the closed set but still fails the original strict positivity test. Keep that frequency-based test alongside the continuous curve. Neither metric certifies kinetic realizability, conservation or forecasting skill.

Radial error is the per-run sum of absolute differences divided by the sum of absolute Gkeyll values over all 34 interior radial cells, then the median over 16 cases. Power uses seven quantities at three sites, each with a panel median absolute log power ratio against a training-only P90 tolerance. Plot each fit’s training calibration to reproduce its endpoint. The CSV also applies the same historical train32 limits to every model: power passes then read 12, 18 and 21; grid counts are unchanged. For incomplete windows the CSV reports support separately. A stopped trajectory cannot pass, and an unavailable power test cannot pass. Incomplete panels have no median profile error or correction MSE. The half-flux count describes transport, not physical admissibility.

From `e1/`, redraw with `PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E5.grid.curves`. Private reduction takes `--source GRID_DIR` containing verified reference and endpoint summaries plus per-checkpoint reports. Warm endpoints use the saved predictions; cold endpoints use the published radial profiles. The 48 warm trajectories reproduce all 288 validity counts and 63 power discrepancies. Private logical artifact root: `e5/grid-01/`.

[Evaluation code](../../../e1/grid_path.py) · [Endpoint physics](../physics/README.md) · [Training and validation](../progress.md)
