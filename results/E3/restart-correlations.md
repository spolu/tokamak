# E3-2b · How fast do Gkeyll restarts diverge?

**All eight restarts reached +32 µs.** The turbulent pattern changed quickly in both geometries, but the different runs tracked nearly the same changes. At +32 µs, the unchanged pairs had correlations **0.999872 and 0.999055**, versus **0.999867 and 0.998865** for unchanged versus perturbed. Neither state shows a clear separation between the effect of this perturbation and numerical variability.

[κ = 1.8 overview](restart-correlations-high.png) · [κ = 1.8 fields](restart-fields-high.png) · [Neural comparison](#is-the-neural-network-making-changes-of-the-right-size)

[κ = 1.2 overview](restart-correlations.png) · [κ = 1.2 fields](restart-fields.png) · [All correlations and 1 − ρ (CSV)](restart-correlations.csv) · [Experiment design](paired-restarts.md)

![An unchanged restart quickly loses correlation with its own start but remains close to a second restart. Decorrelation between restarts stays small even with opposite perturbations.](restart-correlations.png)

## κ = 1.2, δ = −0.15

**21–22 December 2026 · Two 0.5 MW states, four restarts each.** At each origin D0 and D1 started from byte-identical electron and ion distributions on different L40S GPUs. E+ and E− started from the same distributions with opposite perturbations to the parallel-velocity slope of both species (mode 4, ε = 10⁻¹⁰). At κ = 1.2 the relative coefficient changes were 6.30 × 10⁻¹¹ for electrons and 5.96 × 10⁻¹¹ for ions.

Each number below is the mean of nine field correlations. The first three comparisons use **the same physical time** on both sides. D vs E averages D0/E+, D0/E−, D1/E+ and D1/E−. The last column instead compares D0 at that time with **D0 at time zero**. Leads are nominal; the calculation matches exact archived timestamps.

| Lead (µs) | D0 vs D1 | D vs E | E+ vs E− | D0 vs its start |
|---:|---:|---:|---:|---:|
| 0 | 1.000000000 | 1.000000000 | 1.000000000 | 1.0000 |
| 2 | 0.999999562 | 0.999999627 | 0.999999997 | 0.0444 |
| 4 | 0.999990013 | 0.999996094 | 0.999999896 | 0.1383 |
| 6 | 0.999995521 | 0.999998272 | 0.999998899 | 0.3062 |
| 8 | 0.999985359 | 0.999995422 | 0.999997081 | 0.1791 |
| 10 | 0.999999560 | 0.999999589 | 0.999999491 | −0.0473 |
| 12 | 0.999996356 | 0.999997085 | 0.999996673 | 0.0244 |
| 14 | 0.999995087 | 0.999997903 | 0.999998930 | −0.0754 |
| 16 | 0.999996631 | 0.999997444 | 0.999998508 | 0.0952 |
| 18 | 0.999990946 | 0.999994053 | 0.999997698 | −0.1315 |
| 20 | 0.999994959 | 0.999995231 | 0.999998143 | −0.1109 |
| 22 | 0.999985107 | 0.999985785 | 0.999994893 | −0.0687 |
| 24 | 0.999979711 | 0.999978577 | 0.999992980 | −0.0554 |
| 26 | 0.999974811 | 0.999967195 | 0.999986685 | −0.0653 |
| 28 | 0.999960720 | 0.999950687 | 0.999981698 | 0.2212 |
| 30 | 0.999925026 | 0.999914533 | 0.999973398 | 0.1465 |
| 32 | 0.999872477 | 0.999867110 | 0.999958831 | −0.0256 |

At +32 µs the four D/E correlations ranged from **0.999782 to 0.999951**, spanning the unchanged pair. The opposite perturbations stayed closer to each other than the unchanged pair did at this lead. The perturbation did not produce a clear additional loss of correlation relative to numerical repeatability. This is one origin and one perturbation direction, not four independent trials. The controls themselves took 7,442 and 7,444 accepted steps; the two perturbed runs each took 7,445. Identical inputs did not imply identical adaptive histories.

### Which fields separate?

No matched restart pair fell below 0.5 in any field through +32 µs. Across all six pairs and all saved times, the minimum was **0.999737** for ion M1 (D1 vs E+, +32 µs). The early peaks in the mean are not monotone divergence: at +8 µs, electron M1 accounted for 98.6% of the unchanged pair’s total 1 − ρ across fields.

![Decorrelation 1 minus rho at every saved lead for each moment and potential. The eight moment fields and potential all retain correlations above 0.9997 for the six restart pairs.](restart-fields.png)

In contrast, for **each trajectory versus its own start**, all eight moments were below 0.5 at the first saved lead (+2 µs). Potential first fell below 0.5 at +10 µs. For example, D0 electron M1 at +2 µs had ρ = −0.4262 with its origin and ρ = 0.999999728 with D1. A moving or oscillating pattern can lose correlation with its past without losing reproducibility.

## κ = 1.8, δ = −0.60

The second geometry has larger discrepancies. At +32 µs the four D/E correlations ranged from **0.998011 to 0.999319**, again spanning the unchanged pair. The lowest single-field correlation across the six restart pairs and all saved times was **0.996335** for electron M1 (E+ vs E−, +14 µs). All eight moments fell below 0.5 versus their own starts at +2 µs and potential at +12 µs, for all four trajectories.

![Second geometry: the two restarts remain correlated as their patterns lose correlation with the origin.](restart-correlations-high.png)

| Lead (µs) | D0 vs D1 | D vs E | E+ vs E− | D0 vs its start |
|---:|---:|---:|---:|---:|
| 0 | 1.000000000 | 1.000000000 | 1.000000000 | 1.0000 |
| 2 | 0.999998591 | 0.999987234 | 0.999995022 | 0.1223 |
| 4 | 0.999959365 | 0.999969619 | 0.999989319 | −0.0500 |
| 6 | 0.999974371 | 0.999904777 | 0.999898255 | 0.0911 |
| 8 | 0.999778591 | 0.999859419 | 0.999990457 | 0.0049 |
| 10 | 0.999801710 | 0.999918003 | 0.999965147 | 0.0395 |
| 12 | 0.999894142 | 0.999909649 | 0.999976671 | 0.1337 |
| 14 | 0.999968460 | 0.999837412 | 0.999577993 | 0.1133 |
| 16 | 0.999932214 | 0.999901994 | 0.999905732 | 0.0286 |
| 18 | 0.999809937 | 0.999804486 | 0.999756805 | 0.0156 |
| 20 | 0.999807035 | 0.999833217 | 0.999927433 | −0.0029 |
| 22 | 0.999771886 | 0.999672311 | 0.999878276 | 0.0885 |
| 24 | 0.999708981 | 0.999699217 | 0.999789346 | 0.1867 |
| 26 | 0.999729026 | 0.999589236 | 0.999833253 | 0.0864 |
| 28 | 0.999474979 | 0.999488683 | 0.999758663 | −0.0345 |
| 30 | 0.999429285 | 0.999180878 | 0.999597543 | −0.1193 |
| 32 | 0.999054652 | 0.998865426 | 0.999352995 | −0.0899 |

D0, D1, E+ and E− took 12,493, 12,505, 12,491 and 12,500 accepted steps. The relative kinetic perturbations were 6.37 × 10⁻¹¹ for electrons and 5.96 × 10⁻¹¹ for ions. One origin per geometry does not establish a causal effect of shaping.

![Decorrelation for the second state, with the same axes and pair definitions as the first.](restart-fields-high.png)

## Restart versus the original archive

The archive is a different control: the archived numerical history need not match a restart that recomputes potential and caps adaptive steps at each requested output. The recomputed potential differed from the archive at the origin by 1.69 × 10⁻⁵ relative RMS at κ = 1.2 and 5.83 × 10⁻⁵ at κ = 1.8. The archive comparison does not isolate perturbation growth.

| Lead (µs) | κ = 1.2, archive vs D0/D1 mean | κ = 1.2, archive vs E+/E− mean | κ = 1.8, archive vs D0/D1 mean | κ = 1.8, archive vs E+/E− mean |
|---:|---:|---:|---:|---:|
| 2 | 0.99999957 | 0.99999997 | 0.99999699 | 0.99997783 |
| 4 | 0.99999586 | 0.99999989 | 0.99998735 | 0.99998282 |
| 8 | 0.99999297 | 0.99999702 | 0.99991276 | 0.99996489 |
| 16 | 0.99999524 | 0.99999413 | 0.99992576 | 0.99986789 |
| 24 | 0.99994311 | 0.99993112 | 0.99973744 | 0.99966125 |
| 32 | 0.99947255 | 0.99933786 | 0.99836859 | 0.99803780 |

**Coverage.** The H100 attempt produced no time advances. Five L40S continuations finished before a completion-key lookup error prevented the planned handoff. The three missing branches at κ = 1.8 ran separately on the same GPU model with the same verified executable. All 136 frames (eight origins plus 128 advances to archived output times) passed the independent audits. No completed branch was repeated.

## Is the neural network making changes of the right size?

**Roughly yes, but not in the right places at later leads.** Over 16 successive 2 µs intervals and both origins, mean squared change from each trajectory’s own previous frame is 0.12171 for the archive, 0.12082 for the unchanged restart D0 and 0.11437 for FAFT zero-shift XL 1M. This measures how much the state changes, not prediction error.

![Frame-to-frame changes are similar. The neural forecast departs from the archive while the Gkeyll restart stays closely correlated.](restart-forecast.png)

[Full-size PNG](restart-forecast.png) · [Per-origin values and error split](restart-forecast.csv) · [Analysis](restart_forecast.py)

Compare both continuations against **the same archived future at the same time**. Use D0 in both geometries, the frozen XL 1M forecast from the aligned four-frame history, and no resets. Weight the two origins equally. The full-field MSE includes the binormal mean; fluctuation ρ removes it.

| Lead (µs) | D0 MSE | XL MSE | D0 ρ | XL ρ |
|---:|---:|---:|---:|---:|
| 2 | 0.0000692 | 0.004358 | 0.999998 | 0.9875 |
| 4 | 0.0009828 | 0.005661 | 0.999991 | 0.9678 |
| 8 | 0.0014419 | 0.015220 | 0.999986 | 0.8990 |
| 16 | 0.0001995 | 0.088629 | 0.999971 | 0.5124 |
| 24 | 0.0001672 | 0.099752 | 0.999831 | 0.2756 |
| 32 | 0.0001923 | 0.135955 | 0.998915 | 0.0249 |

The nine-field mean XL correlation first falls below 0.5 at +16 µs for κ = 1.2 and +18 µs for κ = 1.8. At +32 µs the values are −0.098 and +0.148, respectively. Neither D0 crosses. This is a two-origin diagnostic, not a population horizon or a test of long-run transport.

MSE and fluctuation correlation can also move differently. At +8 µs, 99.7% of the D0 error is in the binormal mean (0.0014380 of 0.0014419); for XL, 88.1% is in the fluctuations (0.013416 of 0.015220). At +32 µs, 95.9% of XL error is in the fluctuations. The model sees only the observed moments and potential, not the full kinetic state available at restart. These comparisons do not isolate the cause of divergence.

## Measurement and reproduction

Use native float64 cell averages (DG coefficient zero divided by √8), all 36 × 24 × 16 cells, and the same fluctuation definition as [E3-2](free-runs.md). At each time and for each field separately, remove its own mean along periodic y at each x,z. For the resulting flattened vectors a and b, ρ is their normalized inner product. Compute **1 − ρ = ½ ‖a/‖a‖ − b/‖b‖‖²** directly so near-perfect agreement does not round to zero decorrelation. Origin values in the table round to one. The CSV retains the small differences; values near machine precision should not be physically interpreted.

No shifts, fitted time lags, clipping or masking. Average the nine correlations with equal weight, not the native fields. This measures spatial pattern agreement, not amplitude, transport fidelity, a Lyapunov exponent or an irreducible forecast error. The observation window only bounds the first saved crossing; do not extrapolate it.

The [CSV](restart-correlations.csv) includes every individual pair (`matched`) and each trajectory versus its own origin (`origin`), at 0–32 µs every 2 µs. Each has nine fields and `mean9`. An independent Fourier check discarding only the zero binormal mode reproduced all 5,100 rows within 7 × 10⁻¹⁶ absolute error.

Solver revision `6362e2a19fa5`; [driver](../../e1/freerun/continuation.py) at `e042b2c`. Read the verified reference cache for `e3/restarts-01/{low,high}/` and the eight audited output folders from `e3/restarts-02/`. The [analysis](restart_correlations.py) checks identities, hashes, full coverage and exact clocks. The [plots](restart_plots.py) require only the public CSV.

```sh
cd e1
PYTHONPATH=.. uv run --locked python -B -m results.E3.restart_correlations \
  "$REFERENCES" "$LOW_D0" "$LOW_D1" "$LOW_PLUS" "$LOW_MINUS" \
  "$HIGH_D0" "$HIGH_D1" "$HIGH_PLUS" "$HIGH_MINUS"
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E3.restart_plots
PYTHONPATH=.. uv run --locked python -B -m results.E3.restart_forecast \
  --inputs "$REFERENCES" "$LOW_D0" "$HIGH_D0"
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E3.restart_forecast
```

Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use. Publication approval and co-authorship remain unconfirmed.
