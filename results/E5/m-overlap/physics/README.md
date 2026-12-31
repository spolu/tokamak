# E5 · Overlap and realizability in autonomous forecasts

[Experiment](../README.md) · [Plan](../PLAN.md) · [Six site scores and matched support](../site-errors.md) · [All completed fits](../../scorecard/README.md)

**The penalty improves physical validity without improving transport at the separatrix.** E reduces warm nonpositive electron temperatures before the model feeds back a single prediction. That gain persists over 100 steps. But E runs hot from a cold start and overpredicts particle flux. Neither C nor E passes the full physical screen.

A = 222, B = 122, C = overlapping radial pairs, E = the same overlapping pairs plus the moment-realizability penalty. C and E have identical initial weights and draws. All use their terminal 400k checkpoint, C4 B8, seed 17. Each fit completed 16 cold and 16 warm trajectories without numerical stops: 12,640 cold and 1,600 warm predictions. Cold starts use only observed G₀ and null padding; warm starts use the four observed frames preceding the last 100. No resets, clipping or corrections. The final 100 frames match within each simulation, not across simulations.

## Six site errors

Lower is better. Arithmetic means on available runs. Parentheses give usable count when less than 16. At each site, normalize absolute errors in nₑ, Tₑ, Tᵢ, turbulent Γ and conductive Qₑ and Qᵢ by each quantity's mean absolute Gkeyll value over all 16 simulations. Average equally over quantities and then runs. A nonpositive density anywhere at the site in the window makes the estimate missing, not zero. Keep signed and reversed fluxes.

| Fit | Cold Edge | Cold Separatrix | Cold SOL | Warm Edge | Warm Separatrix | Warm SOL |
|---|---:|---:|---:|---:|---:|---:|
| A | .5295 | .4770 | .6073 | .2180 | .2896 | .2522 |
| B | .3950 | .8438 (15) | .4237 (9) | .2310 | .3741 | .2695 (15) |
| C | .5859 | .7091 | .6462 (14) | .1473 | .2771 | .2949 (15) |
| E | .5535 | .9276 (15) | 1.0089 | .1954 | .3489 | .2735 |

**C → E on matched runs only:** cold Separatrix Error rises .7477 → .9276 (15), cold SOL .6462 → .9883 (14). Warm Separatrix Error rises .2771 → .3489 (16), while warm SOL improves .2949 → .2545 (15). The [four-fit comparison](../site-errors.md) uses a different intersection, just 7/16 for cold SOL. Do not rank incomplete means without checking coverage.

## First prediction vs feedback

[![First-step violations, turbulent amplitudes, coverage and flux](physics.png)](physics.png)

| Fit | First nonpositive T∥e cells | Last 50 per frame per run | Warm grid passes | Warm stable | Warm power tests | Cold grid passes |
|---|---:|---:|---:|---:|---:|---:|
| A | 628 | 119.0 | 0/16 | 0/16 | 15/21 | 0/16 |
| B | 2,347 | 342.5 | 0/16 | 0/16 | — | 0/16 |
| C | 898 | 172.8 | 0/16 | 0/16 | — | 0/16 |
| E | 157 | 53.9 | 10/16 | 8/16 | 16/21 | 0/16 |

First column sums one warm prediction per simulation (16 × 13,824 cells). Figure a shows the corresponding per-run means. Count invalid densities separately from undefined temperatures. E cut first-step nonpositive T∥e by **82.5%** and T⊥e from 873 to 17, with fewer of each in **16/16** runs. Outer six radii accounted for 97.2% and 97.5% of first-step T∥e violations in C and E. E still exceeded the cold electron-density and T∥e limits on all 16 runs.

Warm stability adds midplane and density-ratio checks to the grid limits. Eligibility requires 16 stable runs and all 21 power tests, in addition to beating persistence. A dash means no complete 16-run power comparison, not zero passes. C lacks a usable warm density ratio on `00252`.

**Not uniform damping.** At +200 µs, median fluctuation RMS / Gkeyll for C → E rose .939 → 1.261 for potential and 1.013 → 1.142 for electron density. Potential correlations were already near zero (−.037 and +.030). Mean warm +200 µs MSE rose .2304 → .2825. These statistics concern one autonomous warm start per case, not the full reset scan. Amplitude agreement does not imply phase agreement.

## Transport, heating and radial failures

| Fit | Cold radii | Cold complete profiles | Cold Γ within 20% | Warm radii | Warm complete profiles | Warm Γ within 20% |
|---|---:|---:|---:|---:|---:|---:|
| A | 542/544 | 14/16 | 7/16 | 542/544 | 14/16 | 8/16 |
| B | 410/544 | 8/16 | 3/15 | 513/544 | 12/16 | 10/16 |
| C | 488/544 | 11/16 | 5/16 | 509/544 | 12/16 | 10/16 |
| E | 534/544 | 13/16 | 3/15 | 542/544 | 15/16 | 9/16 |

- **Matched cold final separatrix, 15 cases.** E lacks `00224`. From C → E, mean signed Tₑ bias changed −10.3 → +81.3 eV, Tᵢ bias −14.6 → +41.4 eV. E overpredicted Tₑ in 15/15. Median radial velocity fluctuation RMS / Gkeyll rose .705 → 1.293; median Γ / Gkeyll rose .737 → 1.744. E exceeded 120% of reference Γ on 11/15. Mean absolute Qₑ error rose 6.72 → 8.74 kW/m² and Qᵢ error 3.79 → 4.19 kW/m². Qᵢ sign agreement rose 5/15 → 8/15. These measurements do not identify a causal pathway.
- **Warm final separatrix, all 16.** Median Γ / Gkeyll rose .873 → 1.027, yet mean absolute Γ error increased 1.61 → 2.04 × 10²⁰ m⁻² s⁻¹. A median near one can hide compensating errors. Model Γ estimates carried short-sample or drift flags on 3/16 C and 10/16 E runs. [Signed quantities, jackknife errors and flags](transport.csv) retain these cases.
- **Common cold age, 800–998 µs.** Γ within 20%: C 7/16, E 0/14. For 1 minus 0.1 MW at fixed geometry the four-shape mean Tᵢ response was +59.35 eV in Gkeyll, +2.72 in A and −2.70 in C. B and E each lack one pair. No three-pair substitute. E missed the resolved Gkeyll Tᵢ dip in `00252` at the final cold window. C was inconclusive there.
- **Radial contrasts.** Scan all interior adjacent ion-density pairs relative to their two outer neighbors. On the final cold window C had two ratios below .5, both at odd start x1: `00252` (.231) and `00253` (.476). On `00252`, C also reversed Γ (−4.4% of Gkeyll). E had no such severe dips; minimum .659 at x12. Neither reproduced a severe x22–23 stripe. This 16-case comparison does not establish a fix for the earlier dense-grid failure.

## Do the overlapping predictions agree?

[![RMS differences before merging overlapping pairs](disagreement.png)](disagreement.png)

The decoder produces two estimates at x1–10 and x13–34. Compute the RMS of their difference before averaging, in standardized field units. The four unshared cells have no difference measurement. Each panel weights runs and frames equally. Pooling the nine fields and 32 shared radii, C and E had similar warm disagreement (.387 and .384), despite different validity. Final cold disagreement rose .352 → .579, particularly inside the separatrix (.580 → .979). These are differences between estimates, **not** errors against Gkeyll. A large difference can cancel in the mean.

[Grid and power](screens.csv) · [Per-window support and stripe scan](rollouts.csv) · [Grid counts](violations.csv) · [First and late warm validity](validity.csv) · [Amplitude and correlation](amplitude.csv) · [Thermal dips](holes.csv) · [Decoder differences](overlap.csv)

**Rebuild.** From E1 with the repository and E1 on the Python path, run `python ../results/E5/m-overlap/replays.py CONTROLS CE DF OUT m222 m122 mo-c mo-e` with the three evidence roots and adjacent authenticated per-fit ledgers. Run `python ../results/E5/m-overlap/replay_plots.py OUT` with Matplotlib 3.11.2. The `sites/` output duplicates the parent report's site summaries. No inference or checkpoint downloads. [Reducer](../replays.py) · [Figures](../replay_plots.py) · [Data and attribution](../../scorecard/README.md)
