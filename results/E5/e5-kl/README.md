# E5 · K and L · 2 January 2027

**L improves forecasts over F, but neither new objective retains D’s physical stability.** K has the lowest one-step MSE among these five fits. Yet in 15 of 16 cold runs, K predicts less than 0.02% of the magnitude of the reference turbulent particle flux at the separatrix. L reverses the flux in all eight low-elongation runs. Neither is suitable for autonomous shaping.

[Six predictors · summary CSV](physics/with-fd/summary.csv) · [Site errors and counts](physics/with-fd/site-errors.md) · [Training curves](progress.png) · [Physics](physics/physics.png) · [Plan](PLAN.md)

## Forecasts at 400k updates

All five fits reached the budget. The terminal checkpoint also minimized full reset MSE for each fit. Stepwise F+D averages the two predicted fields before each advance of one shared history. It takes two model evaluations per step; K and L take one.

| Predictor | Reset MSE | Four-step MSE | +8 µs MSE | Warm +200 µs MSE | Optimizer H100·h |
|---|---:|---:|---:|---:|---:|
| A · MSE | .004926 | .015373 | .028712 | .271947 | 25.09 |
| F · Relative L2 | .004770 | .013711 | .025182 | .222936 | 15.30 |
| D · MSE + R | .004931 | .015204 | .028172 | .280397 | 25.63 |
| K · 50/50 + R | **.004734** | .013576 | .024826 | .252113 | 25.81 |
| L · Scaled relative L2 + R | .004783 | **.013353** | **.024045** | **.215669** | 25.65 |
| Stepwise F+D · two forwards | .004331 | .012647 | .023135 | .206804 | — |

- **L vs F:** +8 µs MSE fell 4.5% (11/16 wins) and warm +200 µs MSE fell 3.3%. Reset MSE rose 0.27%. L still trails stepwise F+D by 3.9% at +8 µs and 4.3% at +200 µs.
- **K vs F:** reset MSE fell 0.75% (10/16 wins). At +8 µs the mean fell 1.4%, but K won only 6/16 runs. Warm +200 µs MSE rose 13.1%.
- **L vs K:** L won 13/16 at +8 µs, reducing mean MSE by 3.1%. K led reset MSE on each full scan from 100k onward. The +8 µs leader changed across the eight scans: F, L, K, D, K, K, L, L.

Ordinary standardized MSE over nine fields, equally weighted across 16 validation simulations. Full scans use 12,144 reset and 12,096 four-step origins. Warm +200 µs is the final lead of a separate uninterrupted 100-step forecast. Fixed monitors use fewer origins. Compare matched updates, not raw training losses. F used two GPUs, the other fits four. H100-hours count optimization only.

[Terminal and selected checkpoints](terminal.csv) · [Scores](progress.csv) · [Paired changes and wins](matched.csv) · [Ensemble study](../e5-ensemble/README.md)

![Validation MSE by update and optimizer H100-hours](progress.png)

## Physical reliability and transport

All 64 new trajectories completed without numerical stops: 28,480 predictions. No fit or ensemble here passes the whole cold grid or the warm physical gate. Numerical completion is not physical validity.

| Predictor | Warm stable /16 | Power /21 | Complete profiles C/W /16 | Γ within 20% C/W /16 | Cold inward Γ /16 | Cold ΔTᵢ (eV) |
|---|---:|---:|---:|---:|---:|---:|
| A | 0 | 15 | 14 / 14 | 7 / 8 | 0 | +2.72 |
| F | 0 | 15 | 11 / 16 | 5 / 10 | 1 | +34.20 |
| D | 5 | 18 | 16 / 16 | 6 / 13 | 0 | +1.15 |
| K | 0 | 13 | 12 / 16 | 0 / 8 | 10 | +1.79 |
| L | 0 | 18 | 14 / 16 | 1 / 11 | 8 | +37.32 |
| Stepwise F+D | 1 | 21 | 15 / 16 | 9 / 13 | 0 | +9.95 |

**Stability.** K and L each exceeded the grid limits for nonpositive parallel and perpendicular electron temperature on every warm run. Over warm steps 51–100, mean cell counts per frame with nonpositive parallel electron temperature were 362 for K, 291 for L and 25 for D. L matched D’s 18 power passes but failed different checks: edge ion temperature variance and both SOL E×B spectral energies. The gate requires reset below persistence, 16 stable runs and all 21 power checks.

**Transport.** Gkeyll’s cold turbulent Γ is outward in all 16 cases. K’s only substantial prediction was 78.9% of reference in `00051`, still outside tolerance. L predicted inward flux in every κ=1.2 case and outward flux in every κ=1.8 case. The two groups also differ in |δ|, so this does not isolate elongation. Cold and warm refer to the same final 100 frames, reached from startup or from four observed frames immediately before the window. Complete profiles require support at all 34 interior radii.

**Heating.** At the first open cell, the mean 1 minus 0.1 MW ion-temperature change across four matched geometries was +59.35 eV in Gkeyll. L captured +37.32 eV; K captured only +1.79 eV. This comparison uses cold frames 400–499 (800–998 µs), not the final window.

[Screen and heating](physics/screens.csv) · [Power tests](physics/power.csv) · [Signed transport](physics/transport.csv) · [Coverage and flux ratios](physics/rollouts.csv) · [Violations](physics/violations.csv) · [Thermal drift](physics/stability.png)

![Warm temperature violations, fluctuations, profile coverage and cold and warm separatrix flux](physics/physics.png)

## Site errors

Available runs, 16/16 unless noted. Lower is better. At each site, divide each absolute model–Gkeyll difference by the mean absolute Gkeyll value across all 16 runs for that quantity. Average nₑ, Tₑ, Tᵢ, turbulent Γ, Qₑ and Qᵢ equally, then average the supported runs. Missing estimates are not zeros.

| Predictor | Cold Edge | Cold Separatrix | Cold SOL | Warm Edge | Warm Separatrix | Warm SOL |
|---|---:|---:|---:|---:|---:|---:|
| A | .5295 | .4770 | .6073 | .2180 | .2896 | .2522 |
| F | .6597 | 1.0875 | .5786 | .0982 | .2805 | .2907 |
| D | .4464 | .6936 | .6006 | .1724 | .2733 | .2822 |
| K | .8883 | .6624 | .7137 | .1265 | .3428 | .2441 |
| L | .6152 | .7143 | .5837 | .1251 | **.1965** | .2265 |
| Stepwise F+D | .3133 | .4699 | .3493 (15) | .1392 | .2237 | .1939 |

L improved warm Separatrix Error by 29.9% vs F and 12.1% vs stepwise F+D, winning 9/16 against each. Most of the gain vs F came from ion heat: mean absolute Qᵢ error fell from 1.68 to 1.03 kW/m². On cold starts, L’s Separatrix Error exceeded the ensemble’s by 52.0%. On the same 15 cold SOL runs K scored .7380, L .6068 and stepwise F+D .3493. All other final-window sites share all 16 runs.

[Five-fit support](physics/sites/site-errors.md) · [With F+D](physics/with-fd/site-errors.md) · [Fit contrasts](physics/site-pairs.csv) · [F+D contrasts](physics/with-fd/vs-fd.csv)

## Calibration and execution

Same 3,615,240-parameter M222 backbone, seed 17, C4 B8 H1, train220, 85/10/5 sampling and ordered draws. K and L trained concurrently on one 8×H100 node with local batch two, 3.2M targets per fit. No inference correction. One seed per setting; the comparisons do not establish robustness across seeds.

**Frozen scale: $c=2.03321172259754$.** On the first 64 training examples, mean output-gradient norms were .006531917 for MSE and .003212610 for relative L2. With $M$ = MSE, $F$ = relative L2 and $R$ = D’s unit realizability penalty, K uses $0.5 M + 0.5 c F + R$ and L uses $c F + R$. K balances initial gradient magnitudes, not loss values. F itself used unscaled relative L2, so L vs F changes the scaling as well as adding R.

Concurrent disposable probes measured 140.14 and 142.58 training targets/s for K and L. Both restarted exactly. BF16 vs FP32 loss gaps were .0179% and .0131%; gradient cosines were .999985 and .999983. The production fits started from the original initialization. Verified 1,927 stored objects (17.95 GB). Worker and watchdog released by 19:03 CET. Estimated compute and infrastructure cost €226.90, not an invoice.

[Frozen deployment](https://github.com/spolu/tokamak/commit/ef67e8969d5ebb06e7d120aee1bad0cd5fe415c4) · [Loss](../../../e1/forecast/kl.py) · [Configuration](../../../e1/m_kl.py) · [Forecast reducer](compare.py) · [Physics reducer](replays.py)

Hoffmann et al. [Gkeyll TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff).
