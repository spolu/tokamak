# E5 · e5-ensemble

[Three-page PDF](TCV-ensemble.pdf) · [Forecasts and physics](forecasts.png) · [Site errors](sites.png) · [Fluctuation amplitudes](dynamics.png) · [Plan](PLAN.md) · [Original M222 fits](../m222/README.md)

**Averaging predictions at each step improved forecasts and several transport estimates. It did not make the simulations physically reliable.** All 192 new trajectories finished. No autonomous ensemble passed the warm physics gate. None passed the cold grid check on even one simulation.

- **Stepwise F+D** had the lowest four-step and +8 µs MSE and passed all 21 warm power tests. It also had the lowest matched cold Edge, cold SOL and warm SOL errors. Only 1/16 warm runs was stable.
- **Stepwise A+F+I+D** had the lowest reset and +200 µs MSE and the lowest cold Separatrix Error. Its heating response was +3.62 eV versus Gkeyll’s +59.35 eV.
- **Independent trajectory averages** improved some statistics without additional inference. A+F+I+D had the lowest warm Separatrix Error but only 6/16 complete cold profiles.
- **Averaging weights failed.** Even A+D, stable on 6/16 warm runs, failed every power test. All three weight averages missed the turbulent particle flux tolerance on every run, cold and warm.

## Forecasts and physical checks

Use the terminal 400k checkpoints: A = MSE, F = relative L2, I = MSE + signed ion heat, D = MSE + realizability (λ=1). Same initialization, ordered examples, M222 architecture and training scales. No training, correction or sealed-test access. [All 13 rows](summary.md) · [Per-run forecasts](forecasts.csv) · [Completion and limits](completion.csv) · [Power tests](power.csv)

![Forecasts, physical checks, transport and heating](forecasts.png)

**Stepwise F+D versus F alone.** Reset MSE fell 9.2% (16/16 wins); +8 µs MSE fell 8.1% (14/16 wins). Cold Separatrix Error fell from 1.0875 to 0.4699 (12/16 wins). Signed ion heat accounts for 0.3899 of the 0.6176 reduction. In `00227` the cold separatrix Qᵢ prediction changed from −53.16 to −1.05 kW/m², versus −1.52 for Gkeyll. The effect remains without that outlier: 0.6836 to 0.4896 across the other 15. All primary estimates retain it.

**Stepwise A+F+I+D versus A.** Cold Separatrix Error fell from 0.4770 to 0.4082 (10/16 wins). Five quantities improved, but mean absolute ion heat error increased from 1.69 to 1.85 kW/m². The six-term score alone does not establish accurate heat transport.

**Heating remains weak.** At the separatrix, compare 1 minus 0.1 MW at 800–998 µs, averaging four matched geometry pairs. F alone gave +34.20 eV. Stepwise F+D gave +9.95 eV; the independent F+D average gave +17.67 eV. No ensemble recovered the +59.35 eV Gkeyll response.

## Site errors

[Every available estimate](available.csv) · [Matched means](matched.csv) · [Tables with support](site-errors.md) · [Run-level gaps](site-errors-by-run.csv) · [Pairwise changes and contributions](pairs.csv)

![Available and matched site errors for all 13 estimators](sites.png)

All 16 runs support five of the six site comparisons. Cold SOL has 13 common runs. Stepwise F+D has 15 usable cold SOL runs: its mean is 0.3493 on those 15 and 0.3737 on the shared 13. On the 15 it shares with D, it beats D in 10 cases (D: 0.5781). Each pair uses its own intersection.

Both stepwise F+D and A+F+I+D lose cold profile support in `00252` (κ=1.8, δ=+0.60, 0.1 MW): 17 and 21 of 34 radii, respectively. All other cold profiles for these two methods are complete. A single nonpositive species density makes the radius-window unsupported. No interpolation or zero fill.

The independent A+F+I+D estimate has 477/544 supported cold radius-windows and 535/544 warm. On its shared cases it beats the four individual models at the cold edge and warm separatrix and SOL. These are averages of **signed physical measurements**, not of errors or fields. A missing member blocks the estimate. [Independent averages alone](trajectory/site-errors.md) · [All-member checks](trajectory/member-diagnostics.csv)

## Why stability and power disagree

[First and late violations](validity.csv) · [Warm amplitudes and correlations](amplitude.csv)

![Warm fluctuation amplitudes and nonpositive grid cells](dynamics.png)

Power tests compare fluctuation magnitudes across 16 runs. Stability instead requires each run to finish, satisfy grid and midplane limits, and have defined density ratios. A warm pass requires all 16 stable, all 21 power tests and reset MSE below persistence.

- Stepwise F+D retained a median 1.032× Gkeyll potential fluctuation RMS at +200 µs and passed 21/21 power checks. Yet 15/16 runs exceeded the grid limit on nonpositive parallel electron temperature. Only `00044` was stable. For stepwise A+F+I+D the same limit failed 15/16; only `00227` was stable. D alone had 5/16 stable runs.
- Weight averaging suppressed fluctuations. At +200 µs, median potential fluctuation RMS was 0.156×, 0.285× and 0.215× Gkeyll for AD, FD and AFID. Weight-averaged F+D predicted inward separatrix particle flux in **all 16 cold and all 16 warm runs**, despite full profile coverage. Gkeyll was outward in every case.

The results distinguish feedback from averaging statistics. They do not establish numerical instability, loss causality or robustness across seeds. All four fits share a backbone and seed. The 16 validation simulations cover four geometries, not 16 independent shapes.

## Method and evidence

[Evaluation code](../../../e1/m_ensemble.py) · [Trajectory reducer](trajectory.py) · [Joint reducer](report.py) · [Plotter](plots.py) · [Frozen evaluation revision](https://github.com/spolu/tokamak/commit/79c4f6b534a72c199a1ec6842071820030b7d1a6)

Weights average parameters once. Stepwise models average standardized predictions in FP32 before advancing a shared history, costing two or four forwards per step. Trajectory means reuse four verified independent replays and have no single-state forecast MSE or gate. Full BF16 reset and four-step validation used 12,144 and 12,096 origins respectively. The +200 µs diagnostic is the last prediction of each uninterrupted FP32 warm rollout.

Six autonomous ensembles × 16 validation runs × cold and warm starts = 192 trajectories, 85,440 predicted frames, zero optimizer updates. Verified 484 private objects (42,902,388,002 bytes). The 8×H100 worker ran for 17 min 54 s including setup and shutdown. Estimated worker and watchdog cost €9.56 before tax, not an invoice. Both hosts, their dedicated disks, IPs and security groups were verified absent; temporary watchdog permissions were revoked.

Hoffmann et al. [Gkeyll TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff).
