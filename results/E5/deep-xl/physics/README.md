# Deep XL · What survives autonomous replay?

**Relative L2 improved warm transport, but MSE sustained cold particle flux in more cases. Neither fit passed the physical screen.** Relative L2 cut +8 µs forecast error by 24.97% in [full validation](../README.md). Yet its cold forecasts lost nearly all outward transport in both 5 MW runs at κ=1.2. The MSE fit avoided those collapses but substantially underestimated the response to heating.

[Figure 11 radial comparisons](../fig11/README.md) · [Summary](terminal.csv) · [Flux by run](separatrix.csv) · [Uncertainty and drift](separatrix-checks.csv) · [Heating](heating.csv) · [Physical screen](screen.csv) · [Reducer](../endpoint.py)

[![Signed separatrix particle flux in the 16 validation simulations](flux.png)](flux.png)

## What the comparison measures

Both fits replayed their actual 400,000-update checkpoint, not the earlier minimum-reset checkpoint. Each completed 16 cold and 16 warm trajectories without a numerical stop: 12,640 cold and 1,600 warm predictions per fit, **28,480 total**. No clipping, correction, replacement runs or resets. The two fits share initialization, architecture, startup sampling, ordered examples and physical batch; only the training loss differs. One seed, validation only.

- **Cold:** the observed G₀ plus seven standardized null frames. From G₉ on, only predictions supply dynamic inputs. Geometry and prescribed power remain known.
- **Warm:** eight observed frames before the last 100 targets, then continuous feedback. Warm and cold final windows use the same timestamps but different starting states and forecast horizons.
- **Windows:** `age` covers G₄₀₀–G₄₉₉ (800–998 µs); `tail` and `warm` cover each run’s last 100 frames. Final ages differ. Some shorter runs overlap the common window. These are not independent repeats.
- **Flux:** signed turbulent electron particle flux, cov(nₑ, vᵣ), at the outboard midplane sample nearest the separatrix (cell 12, +0.167 cm). Positive points outward. This is not the full species flux, which also includes grad-B drift. The reference is positive in every window.

## How often did cold transport persist?

| Separatrix diagnostic | MSE | Relative L2 |
|---|---:|---:|
| Common age: ≥half Gkeyll | 16/16 | 16/16 |
| Common age: within 20% | 7/16 | 8/16 |
| Common age: median absolute flux error | 1.81 | 1.49 |
| Final: ≥half Gkeyll | 16/16 | 14/16 |
| Final: within 20% | 8/16 | 8/16 |
| Final: inward | 0/16 | 2/16 |
| Final: median signed ratio to Gkeyll | 110.5% | 95.2% |
| Final: median absolute flux error | 1.72 | 1.79 |
| Final: complete 34-cell radial profiles | 10/16 | 7/16 |

Errors in 10²⁰ m⁻² s⁻¹. All 16 separatrix values were measurable in every window. Relative L2 had the smaller absolute flux error in 10/16 pairs at common age, 7/16 at the end and 10/16 warm. A ratio above half is a persistence check, not an accuracy test. For instance, MSE ended at 133–162% of Gkeyll in all four κ=1.8, δ=+0.60 simulations. Three final fluxes in each fit and five Gkeyll references carry drift flags. No flagged run was removed.

**Onset was early in every run.** At κ=1.2 both fits crossed the density-fluctuation threshold at 40 µs versus 60 µs in Gkeyll. At κ=1.8 the networks crossed at 40–80 µs versus 80–100 µs in Gkeyll. The threshold is half the common-age reference mean of instantaneous density RMS divided by mean density, exceeded in two successive 20 µs bins. Early onset did not guarantee persistence. [Onset by run](growth.csv)

## Two late collapses at 5 MW

[![Signed flux and mean electron density over all four 5 MW cold simulations](five-mw.png)](five-mw.png)

The relative L2 fit initially overshot the reference, then lost almost all transport near the separatrix. The [5 MW radial curves](../fig11/tail-5MW.png) show that the loss of transport did not extend across the entire scrape-off layer. The final flux was weakly inward, not a large sustained inward flow. Mean density climbed above seven times the reference while the fluctuations that carry flux shrank.

| Relative L2 at κ=1.2 | `00047` · δ=−0.15 | `00051` · δ=+0.15 |
|---|---:|---:|
| Common-age flux / Gkeyll | 148% | 159% |
| Final cold flux / Gkeyll | −1.99% | −2.03% |
| Final warm flux / Gkeyll | 108% | 76% |
| Final cold mean nₑ / Gkeyll | 7.11× | 7.36× |
| Final cold density RMS / Gkeyll | 14.1% | 12.7% |
| Final cold radial velocity RMS / Gkeyll | 9.7% | 10.8% |
| Final cold correlation, forecast / Gkeyll | −0.497 / +0.342 | −0.467 / +0.314 |
| Final cold MSE fit: flux / Gkeyll | 122% | 108% |

The final-window flux equals density RMS × radial velocity RMS × correlation, centered over binormal position and time. The [history plot](five-mw.csv) instead centers each snapshot in the binormal direction, then averages over 20 frames (40 µs), retaining the last partial bin. Every bin from 1,202 µs through 2,022 µs in `00047` and from 1,042 µs through 1,952 µs in `00051` had negative mean flux for relative L2. MSE and Gkeyll stayed positive in every bin. The `00047` relative L2 endpoint carries a drift flag.

The dotted lines mark solver revision changes, not model inputs or resets. Both κ=1.8 runs end earlier. These observations do not separate the effects of geometry, duration or solver revision, or prove what caused the collapse.

## Radial transport and physical admissibility

| Final warm diagnostic | MSE | Relative L2 |
|---|---:|---:|
| Median radial particle-flux error | 17.9% | 13.0% |
| Median radial electron heat-flux error | 20.5% | 13.5% |
| Median radial ion heat-flux error | 50.6% | 36.7% |
| Median radial ion-temperature error | 3.9% | 2.2% |
| Separatrix ion heat-flux sign matches | 12/16 | 13/16 |
| Fluctuation power checks | 18/21 | 21/21 |
| Midplane passes | 16/16 | 15/16 |
| Whole-grid passes | 0/16 | 1/16 |
| Mean correction MSE × 10⁷ | 4.36 | 3.14 |

For each simulation, sum absolute errors over all 34 interior radial cells and divide by the sum of absolute reference values. Then take the median across 16 simulations. Warm profiles were complete. Relative L2 lowered radial particle-flux error in 9/16 pairs and ion heat-flux error in 12/16. It passed all 21 power checks; MSE missed ion-temperature power and both E×B spectral checks in the scrape-off layer. Only `00226` passed the relative L2 warm grid screen. `00252` also failed the midplane screen.

**Neither fit passed the grid limits over any entire cold trajectory.** Both parallel and perpendicular electron temperature exceeded their nonpositivity limits in all 32 cold trajectories. In the warm windows, 99.7% of MSE’s and 98.6% of relative L2’s parallel electron-temperature violations occurred in the outer six radial cells. The minimum squared correction to the closed physical moment constraints, in common train32 units, was over 99% ion contributions in both fits. Frequency and correction size measure different failures. No correction entered the rollout.

Nonpositive density blocks derived profiles. For the MSE fit, six incomplete final cold profiles leave the 16-run median particle-flux error between 11.1% and 47.5%; the ion heat-flux error lies between 47.9% and 219.5%. Relative L2 has nine incomplete profiles, so neither median has a finite upper bound. These are bounds over all nonnegative completions, not sampling intervals. A good separatrix value cannot establish full radial fidelity.

[Radial bounds](radial-summary.csv) · [Per-run profile errors](profile-scores.csv) · [Signed species transport](transport.csv) · [Power](power.csv) · [Violations](violations.csv) · [Whole cold validity](cold-validity.csv) · [Warm corrections](correction.csv)

## Does ion temperature respond to heating?

Common-age separatrix Tᵢ at 1 MW minus 0.1 MW, at fixed geometry, in eV:

| κ, δ | Gkeyll | MSE | Relative L2 |
|---|---:|---:|---:|
| 1.2, −0.15 | +47.15 | +4.48 | +7.16 |
| 1.2, +0.15 | +57.90 | +8.25 | +4.01 |
| 1.8, −0.60 | +49.56 | +22.49 | +57.83 |
| 1.8, +0.60 | +82.78 | +2.54 | +18.80 |
| Mean | **+59.35** | **+9.44** | **+21.95** |
| Mean absolute error | — | 49.91 | 41.53 |

Both fits got all four signs right. MSE recovered only 16% of the mean response and relative L2 recovered 37%. Relative L2 overshot at κ=1.8, δ=−0.60 but underestimated the other three. Already at 200–398 µs, the mean responses were +6.79 and +9.38 eV versus +24.37 eV in Gkeyll. The first 100 predictions lack complete temperature support for three MSE and one relative L2 contrast at this site. No imputation. These are contrasts between archived runs, not controlled changes to the heating of one kinetic state. [All 84 site and age contrasts](heating.csv)

## Shaping and ion-temperature hole

**Triangularity.** For positive minus negative δ at matched κ, |δ|, power and radius, warm forecasts matched the sign of 19/24 turbulent particle-flux contrasts for MSE and 16/24 for relative L2. Only four reference contrasts were resolved: MSE matched all four and relative L2 matched three. Median absolute errors were 0.695 and 0.706 versus 0.763 for predicting zero contrast, in 10²⁰ m⁻² s⁻¹. These 24 comparisons share runs and radii.

Neither fit beat zero contrast for final cold flux. Relative L2’s median error was 1.862. MSE had only 20/24 measurable contrasts; its median lies between 1.788 and 2.506 across all nonnegative completions. A reference contrast counts as resolved when the earlier and target windows agree in sign, the target is not undersampled and its magnitude exceeds twice its block SE. [Contrasts and uncertainty flags](shaping.csv)

**Ion-temperature hole.** In `00252` Gkeyll resolves a final dip with H = Tᵢ[15] − Tᵢ[10] = +7.94 eV. Neither fit recovered a resolved dip. MSE gave +17.90 eV cold and +9.20 eV warm, but the inner drop D = Tᵢ[5] − Tᵢ[10] failed the drift check. Relative L2 gave +2.72 eV cold (below twice the block SE) and +11.45 eV warm (undersampled and drifting). MSE also predicted a false dip in `00050` at common and final ages. The reference in `00254` remained inconclusive. The test requires both D and H to be significantly positive without drift or undersampling. [Hole measurements](holes.csv) · [Classifications](hole-errors.csv)

## Reproduction

`mse` and `relative` identify the two fits in paired tables. A is the preceding Gkeyll window, B the target, I the held input and C the prediction. `*_se`, `*_short` and `*_drift` retain uncertainty, undersampling and drift diagnostics. Blank values preserve missing support.

With the verified private inputs, run `python -m results.E5.deep-xl.endpoint --source EVIDENCE FIELDS RECEIPTS LEDGER --dest OUT` and `python -m results.E5.deep-xl.five_mw --source EVIDENCE LEDGER --dest OUT` in the E1 plotting environment. To rebuild both figures from the public tables alone, omit `--source` and set `--dest results/E5/deep-xl/physics`. [5 MW reducer](../five_mw.py) · [Experiment and forecast results](../README.md)
