# E5 · Overlap and realizability in autonomous forecasts

[A/C/D/E stability analysis](stability.md) · [Experiment](../README.md) · [Plan](../PLAN.md) · [Six site scores and matched support](../site-errors.md) · [All completed fits](../../scorecard/README.md)

**The penalty improves warm physical validity on both architectures, but raises cold Separatrix Error on both.** D has the best warm particle flux coverage within 20% of Gkeyll (13/16) and the lowest warm Separatrix Error (.2733) of these six fits. E has the most warm grid passes (10/16). No fit passes the warm screen or a single cold whole-grid check. Completing a radial profile only establishes that densities support the measurement.

A = 222, B = 122, C = overlapping radial pairs, D = 222 with the realizability penalty, E = overlapping pairs with the penalty. FCN3-style replaces the encoder and decoder but retains the M processor. A/D and C/E share initial weights within each pair. All six share draws, C4 B8 and seed 17. All replays use terminal 400k checkpoints. Each fit completed 16 cold and 16 warm trajectories without numerical stops: 12,640 cold and 1,600 warm predictions. Cold starts use only observed G₀ and null padding; warm starts use the four observed frames preceding the last 100. No resets, clipping or corrections. The final 100 frames match within each simulation, not across simulations.

## Six site errors

Lower is better. Arithmetic means on available runs. Parentheses give usable count when less than 16. At each site, normalize absolute errors in nₑ, Tₑ, Tᵢ, turbulent Γ and conductive Qₑ and Qᵢ by each quantity's mean absolute Gkeyll value over all 16 simulations. Average equally over quantities and then runs. A nonpositive density anywhere at the site in the window makes the estimate missing, not zero. Keep signed and reversed fluxes.

| Fit | Cold Edge | Cold Separatrix | Cold SOL | Warm Edge | Warm Separatrix | Warm SOL |
|---|---:|---:|---:|---:|---:|---:|
| A | .5295 | .4770 | .6073 | .2180 | .2896 | .2522 |
| B | .3950 | .8438 (15) | .4237 (9) | .2310 | .3741 | .2695 (15) |
| C | .5859 | .7091 | .6462 (14) | .1473 | .2771 | .2949 (15) |
| D | .4464 | .6936 | .6006 | .1724 | .2733 | .2822 |
| E | .5535 | .9276 (15) | 1.0089 | .1954 | .3489 | .2735 |
| FCN3-style | — (0) | — (0) | .6744 (4) | 1.0376 (3) | .5307 (2) | — (0) |

### Which quantity changed the error?

**A → D, all 16 cases.** The penalty reduced warm Separatrix Error by .0163, but raised cold Separatrix Error by .2165. Conductive ion heat flux Qᵢ contributed **+.2060**, 95% of the net cold increase. Mean absolute Qᵢ error doubled from 1.69 to 3.38 kW/m², while Qₑ error fell from 7.27 to 4.99 kW/m². Three runs at κ 1.8, δ +.60 accounted for 80% of the net Qᵢ error increase:

| Run | Power | Gkeyll Qᵢ | A Qᵢ | D Qᵢ | D drift flag |
|---|---:|---:|---:|---:|---|
| `00252` | 0.1 MW | −0.24 ± 0.30 | −0.95 ± 0.60 | +8.14 ± 1.57 | Yes |
| `00253` | 0.5 MW | −0.88 ± 0.50 | −0.05 ± 0.41 | +6.91 ± 1.84 | No |
| `00254` | 1 MW | −2.76 ± 0.34 | +0.11 ± 0.18 | +7.02 ± 3.01 | Yes |

Cold final separatrix, kW/m², mean ± five-block jackknife standard error. Positive is outward. Gkeyll is close to zero in the first two cases; do not infer a resolved reversal from signs alone. Drift limits the interpretation of a stationary mean. All cases remain in the score.

**C → E, matched runs only.** Cold Separatrix Error rises .7477 → .9276 (15), cold SOL .6462 → .9883 (14). Tₑ, Γ and Qᵢ contribute +.0550, +.0527 and +.0479 of the +.1799 separatrix increase. Warm Separatrix Error rises .2771 → .3489 (16), while warm SOL improves .2949 → .2545 (15).

**Architecture comparison.** C has lower cold Separatrix Error than B (.7477 vs .8438 on 15 shared cases), but higher than A (.7091 vs .4770 on 16). E trails D (.9276 vs .7132 on 15). In the 15 cases shared by A, C, D and E, the penalty increases cold Separatrix Error by .2302 on 222 and .1799 on overlap. The difference of those effects is −.0503; for warm starts it is +.0881 (16). One seed, not a population estimate.

[Matched pairs](site-pairs.csv) use the two fits' common runs per site and window. Changes are alternative minus baseline. The six contributions sum to the change; wins count strictly lower errors. [Interaction](site-interaction.csv) requires support from all four factorial fits. The [six-fit intersection](../site-errors.md) is empty for all three cold sites because FCN3-style has so little support. Do not rank incomplete means as directly comparable.

## First prediction vs feedback

[![First-step violations, turbulent amplitudes, coverage and flux](physics.png)](physics.png)

| Fit | First nonpositive T∥e cells | Last 50 per frame per run | Warm grid passes | Warm stable | Warm power tests | Cold grid passes |
|---|---:|---:|---:|---:|---:|---:|
| A | 628 | 119.0 | 0/16 | 0/16 | 15/21 | 0/16 |
| B | 2,347 | 342.5 | 0/16 | 0/16 | — | 0/16 |
| C | 898 | 172.8 | 0/16 | 0/16 | — | 0/16 |
| D | 290 | 25.4 | 5/16 | 5/16 | 18/21 | 0/16 |
| E | 157 | 53.9 | 10/16 | 8/16 | 16/21 | 0/16 |
| FCN3-style | 3,196 | 1,228.4 | 0/16 | 0/16 | — | 0/16 |

First column sums one warm prediction per simulation (16 × 13,824 cells). Figure a shows the corresponding per-run means. Count invalid densities separately from undefined temperatures.

- **A → D:** first-step nonpositive T∥e fell 53.8% (13/16 runs improved), T⊥e fell from 971 to 212. Over the last 50 steps both counts fell in all 16 simulations. The outer six radii accounted for 96.2% of D's first-step T∥e violations. Cold T∥e violations fell from 1.84M to .57M, still over the limit in every case.
- **C → E:** E cut first-step nonpositive T∥e by **82.5%** and T⊥e from 873 to 17, with fewer of each in **16/16** runs. Outer six radii accounted for 97.2% and 97.5% of first-step T∥e violations in C and E. E still exceeded the cold electron-density and T∥e limits on all 16 runs.

Warm stability adds midplane and density-ratio checks to the grid limits. Eligibility requires 16 stable runs and all 21 power tests, in addition to beating persistence. A dash means no complete 16-run power comparison, not zero passes. C lacks a usable warm density ratio on `00252`.

**Not uniform damping.** At +200 µs, A → D lowered the median potential fluctuation RMS / Gkeyll from 1.448 to 1.227. The electron density ratio stayed near 1.135. For C → E the ratios rose .939 → 1.261 for potential and 1.013 → 1.142 for electron density. Potential correlations were already near zero (−.037 and +.030). Mean warm +200 µs MSE rose .2304 → .2825. These statistics concern one autonomous warm start per case, not the full reset scan. Amplitude agreement does not imply phase agreement.

## Transport, heating and radial failures

| Fit | Cold radii | Cold complete profiles | Cold Γ within 20% | Warm radii | Warm complete profiles | Warm Γ within 20% |
|---|---:|---:|---:|---:|---:|---:|
| A | 542/544 | 14/16 | 7/16 | 542/544 | 14/16 | 8/16 |
| B | 410/544 | 8/16 | 3/15 | 513/544 | 12/16 | 10/16 |
| C | 488/544 | 11/16 | 5/16 | 509/544 | 12/16 | 10/16 |
| D | 544/544 | 16/16 | 6/16 | 544/544 | 16/16 | 13/16 |
| E | 534/544 | 13/16 | 3/15 | 542/544 | 15/16 | 9/16 |
| FCN3-style | 85/544 | 0/16 | — | 76/544 | 0/16 | 1/2 |

- **A → D, all 16 cases.** D covers every interior radius in both final windows and at 800–998 µs. Warm mean absolute Γ error fell from 2.27 to 1.38 × 10²⁰ m⁻² s⁻¹. Cold error rose 3.27 → 3.70 in the same units. D overpredicted cold Tₑ in 15/16 cases (mean bias +62.5 eV), with Γ above 120% in seven and below half in two. None reversed. Qᵢ matched the Gkeyll sign in 6/16 cold cases vs A's 9/16.
- **C → E, matched cold final separatrix, 15 cases.** E lacks `00224`. From C → E, mean signed Tₑ bias changed −10.3 → +81.3 eV, Tᵢ bias −14.6 → +41.4 eV. E overpredicted Tₑ in 15/15. Median radial velocity fluctuation RMS / Gkeyll rose .705 → 1.293; median Γ / Gkeyll rose .737 → 1.744. E exceeded 120% of reference Γ on 11/15. Mean absolute Qₑ error rose 6.72 → 8.74 kW/m² and Qᵢ error 3.79 → 4.19 kW/m². Qᵢ sign agreement rose 5/15 → 8/15. These measurements do not identify a causal pathway.
- **C → E, warm final separatrix, all 16.** Median Γ / Gkeyll rose .873 → 1.027, yet mean absolute Γ error increased 1.61 → 2.04 × 10²⁰ m⁻² s⁻¹. A median near one can hide compensating errors. Model Γ estimates carried short-sample or drift flags on 3/16 C and 10/16 E runs. [Signed quantities, jackknife errors and flags](transport.csv) retain these cases.
- **Common cold age, 800–998 µs.** Γ within 20%: A 7/16, B 1/15, C 7/16, D 7/16, E 0/14. For 1 minus 0.1 MW at fixed geometry the four-shape mean Tᵢ response was +59.35 eV in Gkeyll, +2.72 in A, −2.70 in C and +1.15 in D. B and E each lack one pair. No three-pair substitute. D and E missed the resolved Gkeyll Tᵢ dip in `00252` at the final cold window. C was inconclusive there.
- **Radial contrasts.** Scan all interior adjacent ion-density pairs relative to their two outer neighbors. On the final cold window C had two ratios below .5, both at odd start x1: `00252` (.231) and `00253` (.476). On `00252`, C also reversed Γ (−4.4% of Gkeyll). D had one severe dip at even x2 (`00252`, .374); the adjacent high-density shoulder at x4–5 contributes to this low ratio. E had none; minimum .659 at x12. No A–E run reproduced a severe x22–23 stripe. This 16-case comparison does not establish a fix for the earlier dense-grid failure.

## FCN3-style: numerical completion without physical support

At the terminal checkpoint, 48.4% of cold electron-density samples and 49.3% of cold ion-density samples were nonpositive. All 16 cold and all 16 warm trajectories exceeded all six grid limits. Only 85 of 544 cold radius-windows and 76 of 544 warm ones supported profile measurements. There was no measurable cold separatrix flux, heating pair or cold stripe minimum: every cold contrast scan had nonpositive neighboring sums. This is not evidence that the stripes vanished. Four of the 12 measurable warm scans had minima below .5, at x13, x16 or x17.

Median warm electron-density fluctuation RMS / Gkeyll fell to .274 at +200 µs. Mean +200 µs MSE reached 2.202. The [training loss spike](../README.md#fcn3-style-training-instability-after-300k) preceded these terminal results; no physics replay exists for the best-reset 300k checkpoint. The experiment cannot separate the effects of the spike, encoder and decoder.

## Do the overlapping predictions agree?

[![RMS differences before merging overlapping pairs](disagreement.png)](disagreement.png)

The decoder produces two estimates at x1–10 and x13–34. Compute the RMS of their difference before averaging, in standardized field units. The four unshared cells have no difference measurement. Each panel weights runs and frames equally. Pooling the nine fields and 32 shared radii, C and E had similar warm disagreement (.387 and .384), despite different validity. Final cold disagreement rose .352 → .579, particularly inside the separatrix (.580 → .979). These are differences between estimates, **not** errors against Gkeyll. A large difference can cancel in the mean.

[Grid and power](screens.csv) · [Per-window support and stripe scan](rollouts.csv) · [Grid counts](violations.csv) · [First and late warm validity](validity.csv) · [Amplitude and correlation](amplitude.csv) · [Thermal dips](holes.csv) · [Decoder differences](overlap.csv)

**Rebuild.** From E1 with the repository and E1 on the Python path, run `python ../results/E5/m-overlap/replays.py CONTROLS CE DF OUT m222 m122 mo-c mo-e mo-d mo-fcn3` with the three evidence roots and adjacent authenticated per-fit ledgers. Run `python ../results/E5/m-overlap/replay_plots.py OUT` with Matplotlib 3.11.2. The `sites/` output duplicates the parent report's site summaries. No inference or checkpoint downloads. [Reducer](../replays.py) · [Figures](../replay_plots.py) · [Data and attribution](../../scorecard/README.md)
