# E3B · Shaping trends from startup

**Repeating frame zero fails. Six microseconds of Gkeyll history recovers most of the edge fluctuation amplitude, but neither bootstrap produces a physically valid simulation.** All 48 trajectories reached their archived endpoints. All 48 exceeded the frozen whole-grid limit for nonpositive parallel electron temperature, even in the 800–998 µs comparison window. Triangularity effects on turbulent transport remain inconclusive.

![Edge fluctuations and whole-grid physical violations](edge.png)

[Design](PLAN.md) · [Startup traces](startup.png) · [All eight shape pairs](pairs.png) · [Mean profiles](profiles.png) · [Fluctuations](turbulence.png) · [Transport](transport.png) · [Shape response at 1 MW](shaping.png)

## What the comparison measures

The [earlier experiment](../E3/shaping.md) gave FAFT four frames of established turbulence. Those inputs already contained much of the shape signal. Here, all 16 validation runs start from the same analytic profiles projected by Gkeyll onto their own grids. We give **FAFT zero-shift XL 1M** the geometry, heating power and one of three histories:

| Start | Supplied Gkeyll ages (µs) | First prediction | Predictions through 1 ms |
|---|---|---:|---:|
| Cold | 0, 0, 0, 0 | 2 µs | 500 |
| Short | 0, 2, 4, 6 | 8 µs | 497 |
| Long | 94, 96, 98, 100 | 102 µs | 450 |

No new training, forcing noise, resets, clipping or use of future observations. A cold start supplies an initial state, not just geometry. Cold and short starts precede the earliest training-eligible origin (62 µs). All comparisons use the same simulation ages, not the same numbers of model steps. The earlier warm starts target different ages and are not a fourth arm.

**Initial state.** The 16 projected electron density profiles match each other, with zero detectable binormal variation. Maximum departures from the panel mean for electron and ion temperature profiles are 0.47% and 0.18%. Maximum relative differences from the analytic deck at cell centers are 0.93% for density, 2.35% for electron temperature and 0.74% for ion temperature. Initial |φ| ≤ 2.02 × 10⁻¹¹ V; parallel speeds < 3 × 10⁻⁹ m/s. We kept the projected differences.

## Edge turbulence grows, then dies away in the cold runs

This is not a failure to start fluctuating. The cold runs all cross half the reference edge fluctuation level. The median paired difference is 20 µs earlier than Gkeyll. But by the 20 µs bin ending at 200 µs, the median instantaneous relative density RMS has fallen to **2.15% vs 10.44%** in Gkeyll. At 260 µs it is **0.74% vs 8.17%**. The cold median binormal drift overshoots to 22.2 km/s vs 6.6 km/s in the bin ending at 200 µs. This coincidence does not establish a cause.

| Edge diagnostic, median over 16 cases unless noted | Gkeyll | Cold | 6 µs | 100 µs |
|---|---:|---:|---:|---:|
| Quiet in both final 20 µs bins, cases | 0 | **16** | 1 | 0 |
| Instantaneous relative density RMS, final 40 µs | 7.79% | 0.74% | 7.42% | 7.47% |
| Relative density RMS, primary window | 8.29% | 1.33% | 7.94% | 8.20% |
| Density (10¹⁹ m⁻³) | 3.09 | 4.65 | 3.19 | 3.23 |
| Electron temperature (eV) | 199 | 411 | 201 | 224 |
| Ion temperature (eV) | 204 | 346 | 206 | 215 |
| Turbulent particle flux (10²⁰ m⁻² s⁻¹) | 4.03 | 0.028 | 3.86 | 4.07 |
| Electron conductive heat flux (kW/m²) | 22.9 | 0.48 | 27.9 | 28.7 |

The collapse is **radially localized**: no cold case meets the quiet criterion at the separatrix or SOL. The 100 µs start already crosses the threshold in its first complete bin in 47/48 run/site combinations, so it cannot establish onset timing. No measurable crossing lag reaches the 40 µs delay flag. Sampling and drift still limit saturation claims. [Time histories](startup.png) · [Growth flags](growth.csv).

Here “quiet” means both final bins have relative density RMS below half the Gkeyll B average of the same instantaneous statistic. A crossing requires two consecutive bins at or above that threshold. The 6 µs history is the shortest tested that sustains typical edge fluctuations. It does not consistently recover each run. For example, median absolute edge electron-temperature errors are **170, 15.9 and 24.9 eV** (cold, short, long) vs **4.0 eV** between Gkeyll windows. At the separatrix, median absolute electron heat-flux errors are **9.21, 3.54 and 3.58 kW/m²** vs **2.51**. At the SOL, nonpositive densities block five cold and one short estimate. [1 MW profiles](profiles.png) · [Fluctuations](turbulence.png) · [Heat and particles](transport.png).

## Does the model predict the shape effect?

**Not reliably.** To compare starts on identical support, the table uses the 20/24 pair/site contrasts defined for all three. Four SOL comparisons lack a valid density in at least one member. The separate [scorecard](contrast-errors.csv) retains all 20 cold, 23 short and 24 long contrasts wherever defined. Entries below are median absolute errors of the **positive minus negative** effect, not errors of the absolute profiles. Lower is better.

| Observable | No effect | Earlier Gkeyll A | Cold | 6 µs | 100 µs |
|---|---:|---:|---:|---:|---:|
| Density (10¹⁸ m⁻³) | 0.582 | 0.428 | 4.356 | 1.051 | 0.868 |
| Electron temperature (eV) | 8.45 | 6.83 | 66.52 | 11.19 | 12.56 |
| Ion temperature (eV) | 11.60 | 2.38 | 24.69 | 18.36 | 17.00 |
| Density skewness | 0.188 | 0.273 | 0.438 | 0.181 | 0.127 |
| Turbulent particle flux (10²⁰ m⁻² s⁻¹) | 0.910 | 1.288 | 1.646 | 1.583 | 1.438 |
| Turbulent flux skewness | 0.390 | 0.615 | 0.751 | 0.473 | 0.758 |
| Electron particle flux (10²⁰ m⁻² s⁻¹) | 2.30 | 2.11 | 10.02 | 2.21 | 2.65 |
| Ion particle flux (10²⁰ m⁻² s⁻¹) | 4.54 | 1.97 | 10.61 | 2.51 | 2.09 |
| Electron conductive heat flux (kW/m²) | 2.68 | 3.56 | 5.19 | 3.72 | 4.91 |
| Ion conductive heat flux (kW/m²) | 1.04 | 0.97 | 2.16 | 1.71 | 1.76 |

![Shape response by power, shape group and radius](pairs.png)

- **The two groups differ.** At κ = 1.8, |δ| = 0.60, on eight shared edge/separatrix comparisons, the 6 µs start reduces median electron-temperature contrast error to 10.44 eV vs 27.42 eV for no effect. At κ = 1.2, |δ| = 0.15, it instead gives 11.21 vs 5.24 eV on 12 comparisons. Do not attribute this to κ alone; the available sites also differ.
- **A useful sign is not enough.** The short start gets the ion-temperature sign right on 22/23 supported comparisons vs 7/23 for repeating the supplied frames. Yet Gkeyll’s sign is positive in *every* case, and the model’s median error is 17.45 eV vs 14.50 eV for the inputs and 3.08 eV for A. The 100 µs start gets all 24 total ion particle-flux signs right and beats zero contrast 21 times. All 24 Gkeyll signs are negative. It beats repeating the input on only 9/19 common comparisons; five input contrasts are undefined. This total includes grad-B drift and is distinct from turbulent E×B flux.
- **Turbulent transport is unresolved.** Only 3/24 turbulent particle-flux and 2/24 electron heat-flux contrasts pass the sign-resolution check. On all 24, the long start beats zero contrast only 7 and 9 times, respectively. Density skewness shows smaller median errors but only 1/24 resolved signs. Neither the favorable nor unfavorable sign counts establish general shaping skill. [All radii at 1 MW](shaping.png).

## Physical validity and longer runs

All 48 trajectories produce at least one nonpositive density or directional temperature somewhere on the first predicted grid. A single such cell does **not** by itself fail the frozen grid test. The test compares each channel’s frequency with twice the worst full-record training fraction.

| Check | Cold | 6 µs | 100 µs |
|---|---:|---:|---:|
| Numerical stops | 0/16 | 0/16 | 0/16 |
| Over a whole-grid limit, full trajectory | 16/16 | 16/16 | 16/16 |
| Over a whole-grid limit, primary window | 16/16 | 16/16 | 16/16 |
| Median nonpositive electron T∥, primary grid (limit 0.113%) | 3.769% | 1.060% | 1.081% |
| Over a three-site midplane limit, primary window | 11/16 | 7/16 | 8/16 |
| Density-blocked radial estimates, primary window | 94/544 | 11/544 | 9/544 |

Even the smallest model T∥ violation fraction in the primary window is **0.512%**. For scale, independently checked Gkeyll B grids at 1 MW have 0, 0, 17 and 4 nonpositive electron T∥ samples out of 1,382,400 each; all four meet every grid limit. Across all 16 Gkeyll runs the three fixed midplane sites have no violations in A or B. This is not a claim that the entire solver grid is positive.

**Frame 500.** Median standardized nine-field squared change from 499 to 500 is 0.144 for κ = 1.2 (revision change) vs 0.148 for κ = 1.8 (no change). Cold/short/long give 0.011/0.150/0.162 and 0.003/0.126/0.207 respectively. This is a within-trajectory increment, not a forecast error or a causal estimate of revision effects. Only `00044`, `00045`, `00047` reach 2 ms. No matched opposite-sign pair survives there. [Individual endpoints](outcomes.csv).

## How to read the measurements

- **Timing.** Gkeyll A = 600–798 µs and B = 800–998 µs. Compare FAFT C to B, using A vs B as a variability reference, not a noise floor. These are nominal ages; all 100 native timestamps per window were checked. No windows cross a solver revision change.
- **Spatial support.** Outboard midplane, all 34 interior radial cells. Three fixed sites: edge, separatrix and scrape-off layer (SOL), near r/a = 0.9, 1.0 and 1.2. Equal frame weights, Jacobian and trapezoidal binormal weights. Each trajectory supplies its own potential for the E×B drift. See [radial diagnostics](../../e1/freerun/radial.py).
- **Fluctuations.** The startup traces subtract each frame’s binormal mean. Primary statistics instead center over both time and binormal position in each window. Density skewness measures asymmetry of the density distribution; turbulent flux skewness measures asymmetry of the local product δnₑ δvˣ. Its mean is the signed turbulent particle flux. Species particle fluxes include grad-B drift. Conductive heat flux is (3/2)e cov(T, Γ), with T in eV. Take signed means before differences.
- **Contrasts.** Δ = positive minus negative triangularity, at fixed κ, |δ| and heating power. Compute each observable before subtraction. Eight pairs at three sites give 24 correlated comparisons, not 24 independent experiments. κ and |δ| vary together; this does not isolate elongation. A zero contrast predicts no effect. The input baseline repeats the four supplied frames, not the last forecast. Undefined skewness stays blank.
- **Uncertainty.** Recalculate the entire window statistic after dropping each of five 40 µs blocks. A sign is unresolved if it changes from A to B, either B error is unresolved, or |ΔB| is at most twice the quadrature sum of B standard errors. Drift flags are separate. These checks do not establish stationarity or statistical significance.
- **Validity.** Preserve every nonpositive prediction. A nonpositive density of either species anywhere in a time/radius window blocks its midplane profile estimates. No cells are removed to compute a replacement mean. Nonpositive directional temperatures remain visible and count against the [frozen limits](../E3/setup.md). A finite diagnostic is not evidence that the whole state is physical.

## Evidence and reproduction

| Evidence | Contents |
|---|---|
| [Initial state](initial.csv) · [Outcomes](outcomes.csv) | Projection errors, support, timing, numerical stops, frame-500 changes and validity flags |
| [Grid and site counts](validity.csv) · [Radial counts](midplane.csv) | Nonpositive counts per channel; counts can overlap. Full forecast, prefix through 1 ms, primary window, and A/B references |
| [Time traces](traces.csv) · [Growth](growth.csv) | Complete 20 µs bins only, no supplied frames; crossings, censoring, lag and quiet flags |
| [Profiles](profiles.csv) · [Profile errors](profile-errors.csv) | Per-run values, errors, drift and sampling flags; median, P90 and paired wins by site and group |
| [Contrasts](contrasts.csv) · [Contrast errors](contrast-errors.csv) | All powers and radii, sign resolution, error, direction and paired wins against input, zero contrast and A |

CSV units: SI except temperatures (eV), nominal times (µs), replay durations (s), power (MW), distance to separatrix (cm). Relative amplitudes are fractions. Blank = undefined or unsupported, never zero. `support` requires finite B, A and the given forecast; `input_support` additionally requires its four-input baseline. `*_shared_*` uses the intersection across all three starts. Wins require strictly smaller absolute error.

**Execution closed.** [Pinned source](https://github.com/spolu/tokamak/commit/c1637fcf0a7935e79e43f385b2d8102afc34bc49), single L40S, FP32, 36,868 predictions in 1,052.75 s of replay calls. Private `e3b/startup-01/panel/`: 67 objects, 18,370,336,342 bytes. Full off-host payload readback, independent inventory and summary checks. A separate range-read audit reproduced six validity counts and three binormal diagnostics on 36 stored forecasts (all 1 MW shapes × three starts × first prediction and frames 400, 499). Independent checks against the four 1 MW exports reproduced five Gkeyll profiles on all 34 interior cells in both windows. GPU and watchdog, disks, IPs, security groups and temporary IAM removed and verified. Estimated leases €0.563, not an invoice.

Reproduce from the audited private summaries, not a second replay. From `e1/`:

```sh
PYTHONPATH=.. .venv/bin/python -B -m results.E3B.analyze "$AUDITED_PANEL"
MPLBACKEND=Agg PYTHONPATH=.. uv run --locked --no-sync --with matplotlib==3.11.2 python -B -m results.E3B.plots
```

[Replay](../../e1/freerun/startup.py) · [Measurements](../../e1/freerun/startup_metrics.py) · [Aggregation](analyze.py) · [Plots](plots.py). Source simulations: Hoffmann et al., [doi:10.1088/1741-4326/ae4eff](https://doi.org/10.1088/1741-4326/ae4eff). Validation diagnostics only; no test cases or speedup claim.
