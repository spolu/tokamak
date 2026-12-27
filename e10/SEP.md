# E10-SEP · Methods and reproduction

[Results](../results/E10/sep/README.md) · [Scale and connection plan](../results/E10/sep/PLAN.md) · [Native-face plan](../results/E10/sep/CONNECTION.md) · [Even–odd plan](../results/E10/sep/PARITY.md) · [Scope of solver controls](../results/E10/sep/CONTROL.md)

## Panel

Same 116 matched pairs and clocks as the [replication](REPLICATION.md). Primary here: all 116, not 116 fresh pairs. `new104` excludes the 12 original full-field pilot pairs. The panels overlap. The original replication used those 104 as its primary panel. No sealed tests. The 232 simulations share a safety-factor profile, resolution, periodic sector and input prescription.

Use the last 200 nominal 2 µs slots common to every available sign and power at fixed κ and |δ|, final revision only. `early` and `late` each cover 100 slots. `spectral` uses the full common window with a spectral y derivative and zero Nyquist derivative. Compare negative minus positive triangularity (NT − PT). Give each pair equal weight. The [single pilot trace check](../results/E10/sep/TRACE.md) is separate; its archived snapshots span both solver revisions.

## Signed scale diagnostics

[sep.py](sep.py) authenticates the existing derived cuts and underlying geometry, cross-checks the independent E0 sites and compares each shape’s total, modes 1–2 and modes 3–5 against the [published profiles](../results/E10/replication/profiles.csv). Use the same [integral and drift](SURFACE.md). Sum one-sided real cospectra of ion density and contravariant radial E×B velocity, weighted by $3L_y J\,\Delta z$. Keep all 12 nonconstant modes, all signed terms and all cells on the specified support. No positivity adjustments. A shell crossing rate is not a DG face flux, net particle loss or total energy flow.

**Local length.** In field-aligned coordinates the y,z surface element is $J|\nabla x|$. Dividing by the parallel tangent length $|b_z|$ gives the length per unit y of the projection of the y tangent perpendicular to the field. Thus for mode k,

$$L=L_y J\sqrt{g^{xx}}/|b_z|,\qquad \lambda_k=L/k.$$

Use the exported axisymmetric metric factors, averaged along y only within two float32 spacings. L varies from 116 to 486 mm across the panel. This is a local tangent projection: the actual displacement in the stored field is along y **at fixed z**. It does not account for variation of phase along z or x. Do not equate it with an eddy diameter, a total perpendicular wavelength or an unrestricted toroidal mode. A check at Miller cell centers uses $L=(2\pi/3)R h/\sqrt{h^2+(R\,\partial_z\Phi)^2}$ with $h^2=R_z^2+Z_z^2$. The center result differs from the ratio of exported cell means by up to 7.1%. Inverting an averaged contravariant matrix does not recover the averaged covariant matrix; subtracting large nearly parallel terms is particularly unreliable.

**Two-point test.** At fixed time, x and z, center n and v in y. Average the covariance of n with v shifted by ±20 mm in projected units. Equivalently weight the signed contribution of each mode by $\cos(2\pi\,20\,\mathrm{mm}/\lambda_k)$. A wave four times this separation gives zero. Shorter waves can change sign repeatedly. Independently evaluate both shifts with the real periodic cardinal interpolant, including the Nyquist cosine. The largest discrepancy in lagged or unshifted angular contributions across both halves is below 3×10⁻¹³ in units of 10²⁰ ions/s. The zero-lag test is a normalization check.

**Smooth alternative.** Apply a Gaussian filter of gain $2^{-(s/\lambda_k)^2/2}$ to both n and v. Subtract the remaining covariance from the smoothed covariance. The resulting signed weight is $2\exp[-\ln(2)(s/\lambda_k)^2]-1$. Equal weight at 80 mm, sweep 40–160 mm in 2 mm steps. This is a family of contrasts, not evidence for a unique scale. For each k,z split the difference exactly: $\Delta(wG)=\mathrm{mid}(w)\Delta G+\mathrm{mid}(G)\Delta w$. The first term uses common labels, the second is relabeling; both retain the actual observed rates. Do not add these to the earlier velocity or geometry decompositions.

**Spatial support.** In [sep_report.py](sep_report.py), `D` is the old Δ(1–2) − Δ(3–5). `ends` = z=0,15, `neighbors` = 1,14, `interior` = 2…13 and `central8` = 4…11. The first three sum to D; the fourth overlaps. Never renormalize angular contributions. `far_closed` and `far_open` use x=1…9 and 14…34 instead of 1…11 and 12…34. `step` = x12 minus x11, not a time difference. `largest_right_x` marks the right cell of the largest increase between adjacent means. `largest_at_LCFS` counts pairs where that step is positive and at least as large as every other step. `broad`, `bracket`, `exact` and `both_signs` use the [replication criteria](REPLICATION.md#what-counts-as-replication). Both halves and the full window must pass the broad test. Require the location bracket at x=10 and 13 on all three and the spectral derivative. The stricter sweep intersections in the report include all four checks.

## Connection, phases and transport

[sep_trace.py](sep_trace.py) independently integrates the Cartesian map and projects the original archived face polynomials. See [derivation and residuals](../results/E10/sep/TRACE.md). For center correlations, use fluctuation inner products pooled over t,y divided by the product of **unshifted** norms. Compare five fixed donor translations. For closed and open regions average correlations across radii **before** ranking within a run. In `faces.csv` the prespecified tests use `deck` = +1.5q, `turn` = +3q, both opposite signs and zero. `callback` and `double_callback` replay the numerical angular integral as additional checks. `maximum_relative` is the worst snapshot error for each region, not a cell maximum.

[sep_parity.py](sep_parity.py) uses a separate FFT of n, potential and drift. Compare every interior rate against the first reduction’s independent DFT. For each k=3,4,5 and complex amplitude u(t,z) define coherence as the power fraction in the projection constant along z=2…13 at fixed field-line label y:

$$C_k=\frac{\sum_t|\sum_z u(t,z)|^2}{12\sum_{t,z}|u(t,z)|^2}.$$

No translation or boundary value enters C. Rates use the actual centered finite differences; the z derivative at the first and last included positions reads the immediate neighbors outside this set, not the end cells. Rate and coherence are separate tests. The parity control uses 11 open radii, **not all 23** used in the original crossover.

Use all integers m within the sampled range of 3kq for each k, on x=1…11 and x=12…22 separately. Let $x_m$ minimize $|3kq(x)-m|$ over sampled cell centers. At each nonterminal m, subtract the value of the straight line joining the two neighboring samples at $x_{m-1}$ and $x_{m+1}$, evaluated at $x_m$. Multiply this residual by $(-1)^m$. Positive values mean an even peak or an odd dip relative to that local trend. Average first across centers of each k (7 closed and 9 open centers in total), then equally across k. There is no fit to the field values, selection of peaks, interpolation of fields or time averaging across revisions. The primary comparison averages NT and PT in each pair. The `both` count requires a positive closed score **and** a larger score on closed than open cells for the same pair. `passes` requires these conditions for the two means and jointly in a majority of pairs. Report the two signs and NT − PT separately. The radial grid does not resolve exact rational surfaces, and each mode has only a few overlapping comparisons.

## Output dictionary

Under [results/E10/sep](../results/E10/sep/):

- `series.csv` has 116 pairs × four windows × 34 radii. `k1`…`k12` are signed NT − PT rate contributions. `lag` and `smooth` use projected distances, `*_coord` uses L=Ly, `*_miller` the center map, `*_rates` and `*_labels` the midpoint split. `profiles.csv`, `scores.csv` and `groups.csv` rebuild from `series.csv`. `angles.csv` reports mean angular contributions in the common window. `sweep.csv` reports all 61 cutoffs for each panel and window. `audit.csv` includes differences from the rounded replication CSVs.
- `connections.csv` contains the mean correlations and rank counts, `geometry.csv` the coordinate comparison, `faces.csv` the single-run trace checks. Region `closed` on faces includes x=0, unlike the center and transport checks. The code only reads native potential files for the admitted pilot.
- `nodes.csv` lists parity comparisons; `parity-radii.csv` reports complete mean profiles for each arm, average and difference; `parity-pairs.csv` reports signed per-mode scores for each pair, window and observable. `parity.csv` has all group, arm, mode and sensitivity summaries. `without_x1` discards only the closed stencil touching the first sampled radius. `average` is the mean of the two signs, `delta` their difference. Do not interpret these tables as independent samples of different connection rules.

## Reproduction

Public, from repository root with the E1 environment:

```sh
set -eu
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
py=e1/.venv/bin/python
src=results/E10/sep
dst=$(mktemp -d)
$py -B -m e10.sep_report "$src" "$dst"
for k in scores groups profiles; do cmp "$src/$k.csv" "$dst/$k.csv"; done
$py -B -m pytest -q -c e1/pyproject.toml --tb=short e9 e10
(cd e1 && uv run --offline --locked --no-sync --with matplotlib==3.11.2 python -B ../results/E10/sep/plot.py --out "$dst")
```

Authorized offline replay only. Supply a **new** private destination, [verified receipt map and compact inputs](REPLICATION.md#authorized-full-data-reproduction), the local pilot core root, and the original independently verified E0 native manifest digest. Do not run acquisition, use kinetic checkpoints or publish private files.

```sh
umask 077
$py -Bu -m e10.sep "$PANEL" "$COMPACT" "$PRIVATE/cuts"
$py -Bu -m e10.sep_report --from-cuts "$PRIVATE/cuts" "$PRIVATE/report"
$py -Bu -m e10.sep_trace "$PANEL" "$COMPACT" "$NATIVE_STAGE" "$CORE_ROOT" "$PRIVATE/trace" --pin "$NATIVE_PIN"
$py -Bu -m e10.sep_parity "$PANEL" "$COMPACT" "$PRIVATE/cuts" "$PRIVATE/parity"
for f in "$PRIVATE"/report/*.csv "$PRIVATE"/trace/*.csv "$PRIVATE"/parity/*.csv; do cmp "$f" "$src/${f##*/}"; done
```
