# XL C8 · startup sampling helps cold transport, but the gain fades

**Reweighting reduced absolute particle-flux error at the separatrix in 13/16 runs at 800–998 µs and 14/16 in the final window.** It also raised +8 µs forecast MSE by 5.03%. Neither C8 fit passed the physical screen.

[![Default and reweighted eight-frame XL: signed flux in each simulation](flux.png)](flux.png)

[All four fits](../README.md) · [C4 comparison](../c4/README.md) · [XXL comparisons](../xxl/README.md) · [Per-run flux](separatrix.csv) · [Window estimates and drift flags](separatrix-checks.csv)

Both models start cold with G₀ and seven standardized null slots. From G₉ on, only predictions supply dynamic inputs. Warm starts use the eight observations preceding the same final 100 targets. There are no resets during either rollout. All 32 cold and 32 warm trajectories completed. Each model saw 3.2M training examples and used its actual final checkpoint.

## Particle transport

Ratios compare signed turbulent particle flux at cell 12 near the outboard separatrix to its positive Gkeyll value. The common window covers frames 400–499. The final window covers each run’s last 100 frames. At κ=1.8 some final windows overlap the common window. These are not independent repeats.

| Separatrix diagnostic | Default | Startup |
|---|---:|---:|
| Common: ≥half Gkeyll | 10/16 | 16/16 |
| Common: within 20% | 3/16 | 11/16 |
| Common: median absolute flux error | 7.89 | 1.30 |
| Final: ≥half Gkeyll | 9/16 | 11/16 |
| Final: within 20% | 2/16 | 7/16 |
| Final: median absolute flux error | 9.41 | 2.47 |
| Final: inward | 7/16 | 4/16 |
| Final: complete 34-cell radial profiles | 7/16 | 10/16 |

Errors in 10²⁰ m⁻² s⁻¹. A small negative ratio can mean almost no transport. A ratio well above one passes the half-flux threshold but overshoots the reference. In fact, the default median ratio of 1.07 hides seven near-zero values and five above two across both geometry groups.

- **κ=1.2, |δ|=0.15.** Default ends below 0.30% of Gkeyll in absolute magnitude in seven runs; the eighth reaches 208%. Startup retains ≥half in five, versus eight with [C4 startup](../c4/README.md). In `00044`, `00047` and `00048`, startup falls from 94%, 119% and 101% at common age to effectively zero. Final density RMS is just 0.30–0.58% of Gkeyll and velocity RMS 2.0–3.5%. At the other extreme, `00051` ends outward but 64% too high.
- **κ=1.8, δ=−0.60.** Startup ends at 91%, 97%, 75% and 170% for 0.1, 0.5, 1 and 5 MW. It retains ≥half at all four powers, but overpredicts at 5 MW. Default reaches 220%, 233%, 199% and 111%.
- **κ=1.8, δ=+0.60.** Startup ends at 112%, 25%, **−43%** and 110%. At 1 MW (`00254`), the reversal is not a quiet state. Density RMS reaches 8.55× Gkeyll, radial velocity RMS 0.31×, and their correlation is −0.054 instead of +0.333. The warm forecast reaches +142% at the same timestamps. The cold flux estimate carries a drift flag. It describes this window, not a steady inward flow.

The turbulent flux is density RMS × radial velocity RMS × correlation, centered over binormal position and time within the window. Seven startup final fluxes and five final Gkeyll fluxes carry drift flags. No flagged case was removed. Geometry, |δ| and simulation duration covary. Warm starts change both the starting state and the forecast horizon.

## Radial and heat transport

The final startup median radial particle-flux error lies between **14.0% and 31.9%**. The ion heat-flux error lies between **57.1% and 122.7%**. These bounds cover every nonnegative completion of the six missing profile errors, not sampling uncertainty. Default has no finite upper bound with nine missing profiles. Nonpositive density blocks derived profiles; a valid single cell does not restore the full profile.

For each measurable profile the error is the sum of absolute differences over all 34 interior radial cells divided by the sum of absolute Gkeyll values. All warm profiles are complete. Reweighting raised median radial particle-flux error from 12.5% to 16.6% and ion heat-flux error from 32.3% to 41.4%. It also reduced the common-age mean 1 minus 0.1 MW ion-temperature response from +37.0 to +10.0 eV, versus +59.3 eV in Gkeyll. [Matched heating contrasts](../heating.csv) · [Radial bounds](radial-summary.csv) · [Profile errors](profile-scores.csv) · [Warm signed transport](transport.csv)

## Physical and shaping checks

- **No cold grid passes**, even on just the common or just the final window. Every full cold trajectory exceeded both electron temperature nonpositivity limits. In warm forecasts only `00227` passed the grid limits for either fit. Both passed the warm midplane checks in all 16 cases. Warm power checks: 20/21 default, 19/21 startup. Both miss ion-temperature fluctuation power in the scrape-off layer; startup also misses at the separatrix.
- **Triangularity:** at the three diagnostic radii, warm startup matched 17/24 particle-flux contrast signs and all four resolved signs. Its median absolute contrast error was 1.12 × 10²⁰ m⁻² s⁻¹, versus 0.80 default and 0.76 for a zero contrast. Warm ion-temperature signs matched 23/24 default and 24/24 startup; the eight observed frames already supplied 23/24. Contrasts are positive minus negative triangularity at fixed κ, |δ|, radius and power.
- **Ion-temperature hole:** Gkeyll resolves a hole at `00252` with H = +7.94 eV. Cold startup gives +6.45 eV, but H does not clear twice the block SE (2 × 4.06 eV). Default gives +12.13 eV but fails the inner-slope drift check. Both are inconclusive, as are both warm estimates. Startup also gives three false positives at common age (`00045`, `00047`, `00049`). The reference at `00254` remains inconclusive.

[Physical screen](screen.csv) · [Power checks](power.csv) · [Violations](violations.csv) · [Whole cold validity](cold-validity.csv) · [Warm corrections](correction.csv) · [Shaping](shaping.csv) · [Hole statistics](holes.csv) · [Classifications](hole-errors.csv) · [Onset](growth.csv)

## Reproduction

[Summary](../summary.csv) uses the verified four-fit ledger. `base` and `boost` denote default and startup. `age`, `tail` and `warm` mean common cold, final cold and final warm. In the diagnostic tables A is the earlier Gkeyll window, B the target Gkeyll window and C the prediction. Blank values preserve missing support. In `shaping.csv` and `separatrix-checks.csv`, `*_se`, `*_short` and `*_drift` retain the block uncertainty, undersampling and drift diagnostics.

With private verified inputs, run `python -m results.E5.startup.endpoint --source EVIDENCE FIELDS RECEIPTS LEDGER --dest OUT` in the E1 environment. The [reducer](../endpoint.py) checks warm inputs, shared references and checkpoint links. Rebuild this figure from the public CSV alone with `python -m results.E5.startup.interim --slots 8 --dest results/E5/startup/c8` in the plotting environment. No training or inference required.
