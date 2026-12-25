# XL relative L2 · terminal physics

**B8 improved warm particle transport but failed the grid screen in all 16 cases.** B4 passed in seven. Neither fit sustained outward transport from frame zero across the panel. Keep the original [MSE-trained XL 1.6M](../../endpoints/README.md) as the stronger cold-start transport reference among these XL fits: it reached half the archived flux in 15/16 cases with no reversals. It also failed the warm grid screen.

[Training comparison](../README.md) · [Summary](summary.csv) · [Screen](screen.csv) · [Per-case flux](separatrix.csv) · [Reproduction](../README.md#reproduction)

Both models completed 16 cold and 16 warm trajectories without numerical stops: 12,640 cold and 1,600 warm predictions per model, **28,480 predictions total**. Both used the actual terminal checkpoint, which also had the lowest full reset error. All cases are validation simulations; no sealed tests. The schedules differ in physical batch size, learning rate and number of examples, not just batch size.

## Transport from two initializations

[![Separatrix turbulent particle flux in all 16 cases](flux.png)](flux.png)

The plotted quantity is the signed turbulent particle flux ⟨δnₑ δvᵣ⟩ at the outboard midplane, cell 12, divided by each run’s positive archived value. The model supplies both density and potential. This differs from the [full signed species fluxes](transport.csv). All 16 separatrix sites were measurable in every window.

**Cold** starts from frame zero and three normalized null slots. The common age window covers frames 400–499 (800–998 µs). The final window takes the last 100 frames of that same uninterrupted trajectory; ages differ across runs. **Warm** starts from the four true frames just before those same final 100 targets, then runs without resets.

| Window | Fit | Median ratio | ≥ half | Inward | Particle flux error¹ | Electron heat error² |
|---|---|---:|---:|---:|---:|---:|
| Cold · 800–998 µs | B4 | 1.125 | 15/16 | 1/16 | 2.20 | 5.14 |
| | B8 | 0.764 | 12/16 | 1/16 | 4.96 | 10.60 |
| Cold · final | B4 | 0.864 | 9/16 | 7/16 | 3.01 | 8.74 |
| | B8 | 0.289 | 8/16 | 8/16 | 8.09 | 10.52 |
| Warm · final | B4 | 0.925 | 16/16 | 0/16 | 0.89 | 1.87 |
| | B8 | 1.007 | 16/16 | 0/16 | 0.67 | 2.36 |

¹ Median absolute paired error in 10²⁰ m⁻² s⁻¹. ² Median absolute paired conductive heat error in kW/m². The archived median particle flux is 8.12 at common age and 8.65 in the final window. The ratio column takes the median **after** division per run.

- **Cold:** B4 had smaller final particle flux error in 14/16 cases. Six runs reversed for both models (`00044`–`00046`, `00048`–`00050`). B4 also reversed `00255`; B8 also reversed `00224` and `00225`. All reversed magnitudes were under 7.4% of the positive reference: near-collapse rather than strong inward transport. B8 also overshot in other runs, reaching 8.69× Gkeyll in `00226` at common age.
- **Warm:** B8 had smaller particle flux error in 10/16 cases. The median density fluctuation amplitude and radial velocity amplitude were 1.05× and 1.00× Gkeyll. Median density–velocity correlation was +0.363 for both models. In the final cold window B8’s median velocity amplitude fell to 0.49× and its median correlation to −0.006. These are separate summaries, not a causal explanation.
- **Startup:** all cases crossed the initial separatrix fluctuation threshold. Five B4 and four B8 trajectories fell below it in both final 20 µs bins of the first millisecond. [Growth](growth.csv) · [Traces](traces.csv)

## Grid validity and support

| Check | B4 | B8 |
|---|---:|---:|
| Entire cold trajectory · grid | 0/16 | 0/16 |
| Cold common age · grid / midplane | 8 / 14 | 1 / 4 |
| Cold final · grid / midplane | 7 / 15 | 4 / 9 |
| Warm final · grid / midplane | 7 / 16 | 0 / 14 |
| Warm power | 21/21 | 21/21 |
| Warm correction MSE · train32 units | 2.706 × 10⁻⁷ | 4.623 × 10⁻⁷ |
| Warm nonpositive electron T∥ at positive density | 0.200% | 1.453% |
| Warm nonpositive electron T⊥ at positive density | 0.093% | 1.069% |

The percentages pool 22,118,400 grid samples per channel **including** nonpositive-density cells in the denominator. The frozen screen applies limits **per run** and counts density failures separately. Both electron temperature rates exceeded their limits in every warm B8 run. B4 exceeded the parallel limit in nine and the perpendicular limit in three. The correction metric measures distance to the closed physical set, not error against future truth. No repairs, clipping or masking.

[Whole trajectories](cold-validity.csv) · [Violations](violations.csv) · [Correction](correction.csv) · [Power checks](power.csv) · [Warm horizon](horizon.csv)

### Radial particle flux

Each run requires all 34 interior radial cells. Report the median of 16 relative L1 errors only with full support. Otherwise give the two order-statistic bounds for any nonnegative completion. These are not confidence intervals. The missing cells remain missing.

| Window | B4 complete | B4 error or bounds | B8 complete | B8 error or bounds |
|---|---:|---:|---:|---:|
| Cold · common age | 15/16 | 32.3–36.1% | 11/16 | 21.4–121.2% |
| Cold · final | 15/16 | 38.2–49.5% | 9/16 | 41.7–280.9% |
| Warm · final | 16/16 | 14.6% | 15/16 | 11.3–12.8% |

B8’s entire warm flux interval lies below B4’s median even though `00252` lacks cells 31, 33 and 34. The cold intervals overlap, so they cannot rank radial accuracy. B4 lacks cells 1–10 and 34 in `00255` in both cold windows. B8 lacks 15 of 544 common-age and 10 of 544 final cold run/radius values. Warm density, electron temperature and ion temperature instead favor B4: 4.14%, 3.18%, 1.63% versus B8 bounds of 5.72–6.01%, 3.80–3.91%, 2.31–2.59%.

[Radial summaries](radial-summary.csv) · [Per-run scores](profile-scores.csv) · [Profiles](profiles.csv) · [Paired errors](profile-errors.csv)

## Shaping and ion-temperature rebound

Positive-minus-negative triangularity contrasts use eight shape/power pairs at three sites. The 24 comparisons are correlated. Both models got all 24 warm ion-temperature directions right. B4 got 18/24 warm particle-flux signs right, including 4/4 resolved signs. B8 got 16/24 and 2/4 respectively. Earlier Gkeyll windows got 11/24. Median absolute warm flux contrast errors were 0.59/0.67, versus 0.76 for zero contrast (10²⁰ m⁻² s⁻¹). Cold final ion-temperature signs were 20/23 available for B4 and 7/24 for B8. One B4 edge comparison is undefined. These results do not establish reliable shaping responses from initialization.

| Ion rebound H · median / P90 absolute error, eV | B4 | B8 |
|---|---:|---:|
| Cold · common age | Missing | 9.74 / 155.97 |
| Cold · final | Missing | 5.89 / 134.90 |
| Warm · final | 3.94 / 7.79 | 2.46 / 12.11 |

Nonpositive ion density blocks the B4 cold diagnostic for `00255`; do not compute a 15-run median. Warm B8’s median error is lower than the earlier Gkeyll window (2.67 eV) and held four-frame baseline (3.11 eV), but its upper tail is larger than B4’s. For `00252` at 0.1 MW, Gkeyll rebounded +7.94 eV; warm B4 predicted +10.47 eV (hit), B8 +9.22 eV (inconclusive). For `00254` at 1 MW, the archived +13.07 eV drifts. B8 predicted −156.26 eV cold and +8.23 eV warm; both comparisons remain inconclusive. The [frozen diagnostic](../../../../e1/freerun/hole.py) requires a resolved dip and rebound, not just a positive H.

[Contrasts](contrasts.csv) · [Contrast errors](contrast-errors.csv) · [Hole classifications and five blocks](holes.csv) · [Hole errors](hole-errors.csv) · [Public consistency tests](../../../../e1/tests/test_xl_batch_results.py)
