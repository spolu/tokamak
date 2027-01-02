# M222 ensembles · validation

[Available](available.csv) · [Matched](matched.csv) · [Site errors and counts](site-errors.md) · [Pairwise contrasts](pairs.csv)

| Model | Reset MSE | +8 µs MSE | Complete C/W | Grid C/W | Profiles C/W | Γ ±20% C/W | Stable | Power | Warm gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| m222 | 0.004926 | 0.028712 | 16 / 16 | 0 / 0 | 14 / 14 | 7 / 8 | 0 | 15 | Fail |
| mf-f | 0.004770 | 0.025182 | 16 / 16 | 0 / 0 | 11 / 16 | 5 / 10 | 0 | 15 | Fail |
| mf-i | 0.004924 | 0.028705 | 16 / 16 | 0 / 0 | 9 / 9 | 2 / 8 | 0 | 16 | Fail |
| mo-d | 0.004931 | 0.028172 | 16 / 16 | 0 / 5 | 16 / 16 | 6 / 13 | 5 | 18 | Fail |
| trajectory-AD | — | — | — | — | 14 / 14 | 9 / 10 | — | — | — |
| trajectory-FD | — | — | — | — | 11 / 16 | 4 / 12 | — | — | — |
| trajectory-AFID | — | — | — | — | 6 / 7 | 9 / 11 | — | — | — |
| weights-AD | 0.018130 | 0.096760 | 16 / 16 | 0 / 6 | 16 / 16 | 0 / 0 | 6 | 0 | Fail |
| weights-FD | 0.103370 | 0.296137 | 16 / 16 | 0 / 0 | 16 / 16 | 0 / 0 | 0 | 2 | Fail |
| weights-AFID | 0.072760 | 0.217135 | 16 / 16 | 0 / 0 | 16 / 16 | 0 / 0 | 0 | 1 | Fail |
| stepwise-AD | 0.004564 | 0.026025 | 16 / 16 | 0 / 5 | 16 / 15 | 7 / 9 | 3 | 16 | Fail |
| stepwise-FD | 0.004331 | 0.023135 | 16 / 16 | 0 / 1 | 15 / 16 | 9 / 13 | 1 | 21 | Fail |
| stepwise-AFID | 0.004265 | 0.023731 | 16 / 16 | 0 / 1 | 15 / 16 | 8 / 8 | 1 | 18 | Fail |

C/W = cold / warm. Counts out of 16; power tests out of 21. Γ counts separatrix estimates within 20% of Gkeyll. CSV: flux_n counts supported runs for signed Γ, Qₑ and Qᵢ means and their Gkeyll references (SI units); Qᵢ MAE in kW/m².

Cold heating: separatrix Tᵢ at 1 minus 0.1 MW, 800–998 µs. Report the mean in eV only with all four geometry pairs.

— = unavailable or not applicable. Forecast MSE requires all 16 cases. Trajectory means combine diagnostics, not fields: no forecast, completion, grid or warm gate. Gaps never count as measurements.

Only site errors and site counts change in matched.csv. Match all 13 per site and window; pairs.csv matches only the two named models. Change = alternative − baseline.
