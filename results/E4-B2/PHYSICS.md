# E4-B2 · Autonomous transport and physical validity

**Ion M3 sustained outward particle transport best. Electron M3 passed the most warm grid checks. No fit passed the physical screen.** A better short forecast did not predict better autonomous transport. The nine-field control had the lowest reset error in every case but lost particle transport in seven final cold windows.

[Decision and forecasts](README.md) · [Plan](PLAN.md) · [Summary](summary.csv) · [Heating](heating.csv) · [Control](../E5/startup/c8/README.md)

[![Signed separatrix flux as a fraction of Gkeyll by model, window and simulation](flux.png)](flux.png)

All four new fits ran their actual 3.2M-target checkpoints on the same 16 simulations. Each produced 12,640 cold and 1,600 warm predictions. All 128 trajectories finished without nonfinite output or a standardized channel RMS above 100. That numerical check included M3, even for supervision only. Physical validity is stricter.

- **Cold:** the initial solver state G₀ plus seven null slots, then predictions alone. From G₉ on, no observed dynamic field remains. No reset at the solver revision change. Geometry and prescribed power remain known.
- **Common age:** frames 400–499 (800–998 µs). **Cold tail:** the final 100 frames of the same trajectory. Tail windows begin at frames 459–958 depending on the simulation. Some overlap the common window. These are not independent repeats.
- **Warm:** the same final 100 targets, starting from the preceding eight observed frames. The model then takes 100 uninterrupted steps. Starting state and horizon both differ from cold. The supervision-only model never receives M3, even during warm initialization.

## Particle transport

Signed turbulent flux is the covariance of electron density and radial E×B velocity at the outboard midplane, cell 12 near the separatrix. Positive means outward. Absolute errors below are medians across 16 simulations in 10²⁰ m⁻² s⁻¹. Counts compare each model with its own Gkeyll target. ≥½ measures sustained flux, not accuracy: a 2.5× overshoot clears that threshold.

| Model | Common ≥½ | Common error | Tail ≥½ | Tail within 20% | Tail inward | Tail error | Warm within 20% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nine fields | 10/16 | 7.89 | 9/16 | 2/16 | 7/16 | 9.41 | 11/16 |
| Electron M3 | 10/16 | 2.60 | 9/16 | 4/16 | 5/16 | 3.91 | 10/16 |
| Ion M3 | **16/16** | **1.57** | **14/16** | 4/16 | **0/16** | **2.62** | **15/16** |
| Both M3 | 15/16 | 1.84 | 11/16 | 3/16 | 4/16 | 3.45 | 10/16 |
| Supervision only | 5/16 | 7.20 | 3/14 | 3/14 | 11/14 | — | 12/16 |

**Ion M3 vs control.** Absolute error fell in 13/16 common windows and 12/16 tails. Median error fell 80% and 72%, respectively. At κ=1.2 it retained ≥half the final flux in 6/8 cases instead of 1/8; at κ=1.8 both did so in 8/8. The two remaining collapses (`00044`, `00048`) are the 0.1 MW cases at κ=1.2. Their final density fluctuation RMS was below 7% of Gkeyll, radial velocity RMS below 9%. Conversely, `00051` reached 2.53× Gkeyll: density and velocity RMS were 1.49× and 1.76×, with similar correlation (0.304 vs 0.314).

**Both vs supervision only.** Holding the 13 targets fixed, observing and feeding back M3 improved common-age absolute error in 13/16 simulations. In the final window, the model with M3 inputs improved absolute error in only 7/14 comparable cases despite sustaining more flux. For supervision only, nonpositive ion density blocks the separatrix statistic at `00227` and `00252`. No imputation, partial median or removal of difficult cases. Eleven of its 14 measurable tails point inward, all below 2% of reference magnitude. They indicate near-zero transport, not strong reversed flows.

**Startup vs sustained fluctuations.** All models and Gkeyll crossed the separatrix density-fluctuation threshold by 200 µs in all 16 cases. Yet 11 supervision-only cases and four electron M3 cases fell below it in both final 20 µs bins of the first millisecond. Threshold: half each run’s mean Gkeyll relative density RMS at common age, crossed in two consecutive 20 µs bins. Snapshot-centered fluctuations differ from the joint time–binormal covariance used for window transport.

[![Electron and ion M3 flux by simulation](species/flux.png)](species/flux.png)

[![M3 history and supervision-only flux by simulation](history/flux.png)](history/flux.png)

## Physical screen

**Every cold trajectory exceeded both grid limits on nonpositive electron temperatures** (parallel and perpendicular). Some shorter windows passed. Grid and plane columns give pass counts out of 16 simulations; power counts checks out of 21. “Plane” means the three outboard midplane sites, not the full grid.

| Model | Common grid / plane | Tail grid / plane | Warm grid / plane | Warm power | Warm correction MSE ×10⁷ |
|---|---:|---:|---:|---:|---:|
| Nine fields | 0 / 7 | 0 / 11 | 1 / 16 | 20 | 3.40 |
| Electron M3 | 2 / 11 | 2 / 15 | **10 / 16** | 19 | 3.46 |
| Ion M3 | 0 / 12 | 0 / 13 | 0 / 16 | **21** | 3.42 |
| Both M3 | 0 / 11 | 0 / 14 | 3 / 16 | **21** | **2.99** |
| Supervision only | 1 / 3 | 3 / 4 | 0 / 14 | 19 | 3.22 |

Ion M3 passed all 21 warm power checks and all 16 warm midplane checks, but every warm run exceeded the grid limit on nonpositive parallel electron temperature. Electron M3 and supervision only missed ion-temperature fluctuation power at the separatrix and in the scrape-off layer. The control missed the latter. The power limits come from adjacent training windows. Passing them does not establish correct transport.

Correction MSE measures the smallest change to the original nine fields needed to reach the closed species moment cones. It uses the common train32 scales, not the train220 forecast scales. It measures violation magnitude rather than frequency. No correction was applied to any forecast. Eligibility requires better reset than persistence, all 16 warm runs physically valid and all 21 power checks. No fit qualified for ranking.

## Radial profiles and heat

For each simulation, sum absolute errors over all 34 interior radial cells and divide by the sum of absolute reference values. Report the 16-simulation median. Nonpositive density blocks derived profiles at affected cells. Ranges bound the median over all nonnegative completions of missing errors; they are not uncertainty intervals. The control lacks a finite upper bound at the cold tail. All warm profiles are complete.

| Model | Complete tail profiles | Tail turbulent flux | Tail ion heat | Warm turbulent flux | Warm electron heat | Warm ion heat |
|---|---:|---:|---:|---:|---:|---:|
| Nine fields | 7/16 | — | — | 12.5% | 16.6% | 32.3% |
| Electron M3 | 11/16 | 25.8–67.0% | 134.4–217.8% | 15.2% | 15.0% | 74.0% |
| Ion M3 | 12/16 | 21.5–48.8% | 58.6–85.1% | 13.8% | 12.4% | 28.9% |
| Both M3 | 15/16 | 48.8–53.2% | 80.8–83.4% | 15.6% | 15.0% | 30.0% |
| Supervision only | 11/16 | 93.7–97.7% | 96.7–105.6% | 13.5% | 12.3% | 60.2% |

**Signed warm transport.** Medians at the separatrix. Species particle fluxes Γ include grad-B drift and differ from the turbulent E×B covariance above. Conductive heat flux Q uses the covariance of temperature and the species particle flux. Positive is outward. Units: 10²⁰ m⁻² s⁻¹ for Γ, kW m⁻² for Q.

| Model | Γe | Γi | Qe | Qi |
|---|---:|---:|---:|---:|
| Gkeyll | 9.328 | 6.330 | 18.135 | −1.216 |
| Nine fields | 9.310 | 5.929 | 13.474 | −.929 |
| Electron M3 | 8.956 | 5.244 | 15.262 | −2.721 |
| Ion M3 | 9.994 | 6.654 | 17.563 | −1.379 |
| Both M3 | 7.992 | 5.489 | 14.669 | −1.288 |
| Supervision only | 9.387 | 6.822 | 15.891 | −1.973 |

**Heating sensitivity.** At common age the separatrix ion-temperature rise from 0.1 to 1 MW averaged +59.3 eV in Gkeyll across the four matched geometries. Nine fields predicted +37.0 eV; electron +16.7, ion +4.7, both +7.2, supervision only +12.9. Ion M3’s better particle transport did not translate to the correct heating response. This comparison uses full trajectories at distinct prescribed powers, not a local derivative of a network. [All 84 contrasts](heating.csv)

## Shaping and ion-temperature hole

**Triangularity:** subtract the negative-δ value from the positive-δ value at fixed κ, |δ|, power and radius. Eight pairs at three radii give 24 correlated contrasts. A reference contrast counts as resolved when A and B have the same sign, B clears twice its SE and B has no undersampling flag.

| Model | Cold tail flux signs | Warm flux signs | Warm resolved flux signs | Warm flux contrast error | Warm Ti signs |
|---|---:|---:|---:|---:|---:|
| Nine fields | 14/24 | 12/24 | 2/4 | .804 | 23/24 |
| Electron M3 | 13/24 | 12/24 | 3/4 | .886 | 24/24 |
| Ion M3 | 9/23 | 16/24 | 4/4 | .705 | 24/24 |
| Both M3 | 10/24 | 15/24 | 3/4 | .865 | 24/24 |
| Supervision only | 11/19 | 15/24 | 4/4 | 1.385 | 24/24 |

For warm particle flux, only ion M3 beat the median absolute error of predicting zero contrast (.763 in 10²⁰ m⁻² s⁻¹). Its cold-tail signs matched in just nine of 23 measurable contrasts. The eight observed frames before warm rollout already supplied 23/24 ion-temperature signs. Warm sign agreement alone tells little about the learned sensitivity to geometry.

The hole requires a resolved inner drop and outer recovery at cells 5, 10 and 15. Each slope must clear twice its five-block SE without a drift or undersampling flag. Gkeyll resolves a final hole in `00252`, with outer recovery H = +7.94 eV. Electron M3 resolves it cold (+12.07) and warm (+13.02). Both M3 resolves it cold (+4.03); supervision only resolves it warm (+5.41). Other estimates for that case are inconclusive. The hole uses ion density at different cells from the separatrix diagnostic. Supervision only also reports false positives in the cold tails of `00048` and `00227`. At `00254` the reference remains inconclusive.

## Evidence and definitions

Use `electron` and `ion` in the [species tables](species/), `both` and `aux` in the [history tables](history/). `age`, `tail`, `warm` denote the three windows above. A = preceding Gkeyll window, B = target Gkeyll window, C = model, I = held observed input. Missing estimates are blank. SEs use five 40 µs blocks; retain drift and undersampling flags. Five Gkeyll tails and five ion M3 tails carry separatrix flux drift flags. Treat these as window estimates, not steady states.

| Measurement | Species | History vs supervision |
|---|---|---|
| Particle flux and components | [Ratios](species/separatrix.csv) · [Uncertainty](species/separatrix-checks.csv) | [Ratios](history/separatrix.csv) · [Uncertainty](history/separatrix-checks.csv) |
| Physical eligibility | [Screen](species/screen.csv) · [Power](species/power.csv) · [Correction](species/correction.csv) | [Screen](history/screen.csv) · [Power](history/power.csv) · [Correction](history/correction.csv) |
| Validity | [Full cold](species/cold-validity.csv) · [Windows](species/violations.csv) · [Onset](species/growth.csv) | [Full cold](history/cold-validity.csv) · [Windows](history/violations.csv) · [Onset](history/growth.csv) |
| Radial and signed transport | [Bounds](species/radial-summary.csv) · [Cases](species/profile-scores.csv) · [Warm flux](species/transport.csv) | [Bounds](history/radial-summary.csv) · [Cases](history/profile-scores.csv) · [Warm flux](history/transport.csv) |
| Shaping and hole | [Contrasts](species/shaping.csv) · [Hole](species/holes.csv) · [Errors](species/hole-errors.csv) | [Contrasts](history/shaping.csv) · [Hole](history/holes.csv) · [Errors](history/hole-errors.csv) |

[Reducer](endpoint.py) · [Reproduction](README.md#reproduction) · [Hoffmann et al. dataset](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
