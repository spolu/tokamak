# E10-SEP-C · Full-turn comparison

[Fixed plan](../results/E10/sep/turn/PLAN.md) · [Native operator checks](../results/E10/sep/turn/OPERATOR.md) · [Original connection](../results/E10/sep/TRACE.md) · [A/B methods](PHASE.md) · [Window sensitivity](TIME.md)

## What changes?

Let $s(x)$ be the lower target's upper donor displacement in binormal periods. A uses the published callbacks, $s ≈ 1.5q$. B adds half a period without changing the derivative. C doubles the two numerical callbacks before periodic reduction: the lower donor moves by $2s ≈ 3q$, the upper by $-2s$. The [driver](sep_turn.py) changes only the two callback expressions. It does **not** apply the projected operator twice. C changes the phase, radial shift gradient and potentially the projection error. It tests a geometric identification, not an author-confirmed correction.

At integer $m=3kq$, A gives the factor $(-1)^m$; C gives 1 for both parities in the ideal map. Test whether the preference for **even m** falls across modes 3, 4 and 5. B instead targeted **odd k** by multiplying each mode by $(-1)^k$. B is context, not a control for C.

## Evidence required

- Reuse the two unchanged runs per shape and both B runs. For C use the same distributions, single-rank SM89 library, step policy and 17 actual observation times per shape. Rebuild the unchanged driver and compare its executable text byte for byte with A. Check each observation against its clock, signed connection and off-host readback before allowing the next step. A recomputed potential at time zero is not evolved transport.
- [Project the potential](sep_turn_operator.py) using shifts at the radial edges and all four coefficients of each xy trace. Split at donor-cell intersections. The guest uses six-point quadrature and compares C against both A and B at each of the 17 observations. [Offline](sep_readout.py), recompute the shifts from the verified geometry and integrate with four-point quadrature. Require the C fluctuation residual below 10⁻⁶ and smaller than each alternative. For the six prior arms retain their original A-versus-B comparison; the [operator gate](../results/E10/sep/turn/OPERATOR.md) separately checks them against C.
- [Reduce all eight trajectories](sep_turn_report.py) only with complete verified inputs. Reconcile all 144 A/B mode records and 9,792 A/B radial values with the [published summaries](../results/E10/sep/phase/). Keep every cell and trajectory. Use the same [particle, kinetic energy, open-end streaming and validity checks](PHASE.md#readout). The streaming proxy is not a numerical sheath flux.

## Decisions

1. **Preference.** For each shape, window and observable, use the [original parity stencil](../results/E10/sep/PARITY.md) on z=2…13. First average the signed deviations from local trends within each mode. Then average modes equally: $P=(P_3+P_4+P_5)/3$. This is neither B’s odd-mode mean nor its contrast U. Do not shift the interior data. Calculate coherence from the power sums over each window, not the mean of snapshot ratios.
2. **Primary test.** In `preference.csv` select `late,phi,closed,P` for NT and PT. For each shape $A=(A_0+A_1)/2$. The prediction requires $A>0$ and $A-C>|A_0-A_1|+10^{-6}$ **in both**. `lower` tests only the inequality; `loss` also requires a positive A. Report `smaller_absolute` and `reversed` separately. A reversal can strengthen alternation. Repeat separately for density and signed ion rate, with tolerances 10⁻⁶ and 10⁻⁴ respectively. Compare x1–11, x12–22 and closed minus open. Coherence scores are fractions; multiply by 100 for percentage points. Rate unit: 10²⁰ ions/s.
3. **Regional crossover.** Compute the signed **NT − PT** difference for each [scale measurement](SEP.md#signed-scale-diagnostics). Use the diagnostic’s analytic donor at each closed cell center for the parallel derivative: +1.5q for A, +1.5q + ½ for B, +3q for C at the lower end; opposite at the upper end. This is a derivative of cell means, distinct from the face check. Repeat with the middle 12 angles only. The regional test requires negative x1–11 and positive x12–34. Only call retention or loss if **all four** unchanged NT/PT combinations first show both signs. The four combinations reuse controls; they are not independent samples. Check x11 and x12 separately. Distinguish all three measures passing from just one.
4. **Support.** `origin` is frame 505 before updates. `early`, `late` and `all` are leads 1–8, 9–16 and 1–16, nominally +2…16, +18…32 and +2…32 µs. Do not choose a window after observing C. The runs inherit about 1,010 µs of A evolution; they probe prompt sensitivity, not equilibrated transport.

## Reproduction

From the repository root, no cloud access or evolution:

```sh
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
py=e1/.venv/bin/python
$py -B -m pytest -q -c e1/pyproject.toml e10/test_sep*.py e1/tests/test_twins.py
```

Authorized input holders only: use a fresh destination, verified E0 receipts and a private root containing `origins.json` plus `verified.json` with paths and completion marker digests for `nt` and `pt` × `d0`, `d1`, `phase`, `turn`. No raw retrieval. The original NT controls keep their E3 job names in their manifests.

```sh
umask 077
$py -B -m e10.sep_turn_report "$VERIFIED_ROOT" "$RECEIPTS" "$TMP/readout"
```

The six output tables are `preference.csv` (288 comparisons), `radial.csv` (13,056 arm-level rates), `shaping.csv` (192 NT − PT comparisons), `crossover.csv` (24 regional decisions), `audit.csv` (eight clock and trace summaries) and `inventories.csv` (16 species summaries). Decisions use unrounded measurements. Neither `retained` nor `lost` is true if the controls lack the crossover.
