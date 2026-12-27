# How to reproduce the temporal-head study

[Results](README.md) · [Initial plan](PLAN.md) · [Cross-power follow-up](TRANSFER.md) · [Checkpoint and base model](../README.md)

## What the interventions change

The checkpoint, geometry, controls and observed frames stay fixed. For the last query in temporal head h at each patch, let `D = Σⱼ αⱼ Vⱼ − V₀`, with lag 0 the current token. D has 32 components. We reconstruct the rotary attention from queries and keys in FP64, check it against the actual weighted output and use the actual pre-projection output minus `V₀` for the readouts. We report mean attention over patches and origins. Attention describes which *tokens* contribute, not which raw frames are necessary: earlier layers have already mixed frames.

The full-head edit substitutes `V₀` before the output projection, retaining the current token’s value. It changes neither earlier queries nor other heads at that layer. The service being tested is the head’s direct access to history in the last query. We score the intact and edited network on the same nine fields and all 13,824 cells at +2 µs. Subtracting the newest value from the weighted sum is different from zeroing the head or deleting an input frame.

## Readout labels

Use the native [Gkeyll moment kernels](https://github.com/ammarhakim/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/ker/gyrokinetic_mom/gyrokinetic_mom_3x2v_ser_p1.c#L61-L129). For each species write n = M0, m = M1, P = M2∥, T = M2⊥. These are native velocity moments, not temperatures. The raw third moments are the integrals of v∥³ and v∥v⊥² against the distribution. Large raw values may just reflect bulk flow. For positive density, put u = m/n and center the velocity v∥ about u. Multiplying both resulting moments by n² gives the polynomials

```
C3∥ = n² M3∥ − 3 n m P + 2 m³
C3⊥ = n² M3⊥ − n m T
```

Evaluate the polynomials on **cell averages**. They are defined even where a physical temperature is not. Nonpositive density in the selected frames: 1,851 pilot and 829 validation species-cells, retained without interpreting them as physical heat flux. This weighting emphasizes dense regions. These are neither radial heat fluxes nor native DG projections of central moments. The sensor grid and moment convention may hide information present in the full distribution.

For arithmetic use reference density 10¹⁹ m⁻³ and speeds 10⁶ m/s for electrons, 10⁴ m/s for ions. Divide order j by `n_ref v_ref^j` after restoring the 10³⁰ factor in M3. For observed changes use the existing checkpoint standardization. The times are `t − (t−1)`, `t − (t−4)` and `(t+1) − t` in steps of 2 µs. Only labels and forecast errors use t+1. Neither M3 nor its derivatives enter FAFT or the predictors of the auxiliary readouts.

## Linear tests

At each origin subtract the mean over the 12 binormal **patches**, separately at every radial and parallel patch and within-patch offset. This removes equilibrium profiles and keeps the two binormal offsets distinct. A linear map shared over all 1,728 patches predicts the eight cell values of each label. The fits use the eight pilot simulations, both signs at κ = 1.7 and |δ| = 0.60, with four powers. The 19 histories per pilot yield 262,656 rows, not independent samples. Fit by normal equations with a 0.01 penalty on coefficients after dividing each input by its pilot RMS, minimizing mean squared error plus penalty. No intercept is needed after binormal centering.

| View | Features per patch | Width |
|---|---|---:|
| X | Latest nine local channels plus `nmP, m³, nmT, n²m, mP, mT, nm` per species and cell | 184 |
| H | X and all seven older nine-channel local patches | 688 |
| S | X plus the 34 value vectors when the same FAFT receives only the latest observation | 1,272 |
| HS | H plus those single-frame values | 1,776 |
| D | 34 intact last-query history contributions, before their output projections | 1,088 |

S controls for nonlinear transformations and information elsewhere in the latest frame. H only sees local raw history. HS is a strong linear comparison, **not** a sufficient statistic for the entire spatiotemporal input. For every base fit a second readout with D, and a third with D shifted by half the periodic domain (six patches, 12 cells) in both fit and evaluation. This preserves scale and dimension. A shift need not destroy information in low spatial modes. The individual screen instead adds just one 32-component D to X. The change labels from the past are already linear combinations of H; ridge shrinkage, not missing input information, can leave a small error there.

The 1 MW panel uses the four full local validation exports verified against their original manifests and the exact nine-field evaluation tails. On the other 12 runs the [transfer test](TRANSFER.md) uses three histories and the same pilot readouts. These simulations contributed to earlier FAFT validation studies; this is not the sealed test split. Neither groups of neighboring cells nor adjacent histories count as independent validation runs.

## Directional interventions

For the [pilot choice](PLAN.md), hold out both signs at one power, predict each primary label with X and X plus one head, rotate powers, rank the 136 combinations by median paired reduction over eight pilots. Refit the chosen label on all pilots. The [density study](TRANSFER.md) uses a separate head chosen from the four 1 MW readouts, without searching the other powers.

With row-vector observations, fit `Y ≈ X A + D B` and `D ≈ X E` with the same penalty. To target what the head adds to X, edit only `r = D − X E` after binormal centering. There is no unknown label in r. Let the trained head output projection be `W = U R` (thin QR, 544 × 32). In orthonormal residual-stream coordinates, `z = r Rᵀ` and `r B = z R⁻ᵀ B`. If Q spans the columns of `R⁻ᵀ B`, subtract `z Q Qᵀ` in these coordinates, mapping back before the real projection. This is the minimum residual-stream norm change that removes this conditional contribution. It returns the **fixed linear readout** to its X-only prediction by the ridge normal equations; it need not erase every representation of the label elsewhere in FAFT.

Controls replace the last Q by a random orthonormal basis orthogonal to Q in the same 32-dimensional space (eight draws, seed 815). This leaves the fixed linear prediction unchanged and matches the displacement norm at each patch, not the norm after addition to the residual stream. These are artificial interventions. A change to one label’s readout can also change other signals and nonlinear calculations.

## Reading the files

All quantities in CSV are fractions, not percentages. Pool squared errors over histories and cells within each run, take ratios there, then medians over runs. `min` and `max` are extrema, not confidence limits. `above` counts strictly positive effects in the named direction.

- [heads.csv](heads.csv): `median` = joint FAFT MSE **increase** `(edited/intact) − 1`; individual field columns are median increases relative to that field’s own MSE. `lag_0us` is the current token. 34 rows.
- [decoding.csv](decoding.csv): `median` = readout MSE **reduction** `1 − (base+D)/base`. `skill` is `1 − SSE/Σy²` on centered labels. `lower_kappa` and `higher_kappa` are means over two signs each. `shift_gain` uses shifted D. `beats_shift` counts runs with lower MSE for aligned than shifted. 35 targets × four bases.
- [readouts.csv](readouts.csv): one head added to X, 34 × 35. The pilot columns only apply to the four primary targets. [transfer.csv](transfer.csv): next-change readouts on three histories per case. Baseline HS for all 34, X for a single candidate. `1MW` and `other` are disjoint.
- [directions.csv](directions.csv): FAFT MSE **increase** after conditional removal. `rotated` takes the median of eight controls within each case, then the median across cases. `paired_excess` is the median of paired differences. `above_all` counts cases where removal was worse than all eight controls. `energy_fraction` is the median squared edit norm divided by that head’s centered squared projected D norm. `whole_head` removes the entire D, including its binormal mean. `all` overlaps the two power panels.
- [summary.json](summary.json): selection, coverage, replay and numerical checks.

## Reproduction

Run from the repository root with the E1 environment and the same authenticated private layout as the [parent study](../README.md#reproduction), plus `ROOT/eddies/inputs` containing the four original full 1 MW exports. `WEIGHTS` denotes the same [C8 checkpoint](../PLAN.md). `D` must be a **fresh private subdirectory of the parent study’s private output**, which holds `validation/done.json` and the matching measurements. No network or provider access. Intermediate files contain restricted state; keep them private. `cpu` can replace `mps`.

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
py=e1/.venv/bin/python
mkdir "$D"
for group in pilot labeled heads; do
  "$py" -B -m e10.c8_heads "$ROOT" "$WEIGHTS" "$D/$group" --group "$group" --device mps
done
"$py" -B -m e10.c8_kinetic "$ROOT" "$D"
"$py" -B -m e10.c8_subspace "$ROOT" "$WEIGHTS" "$D" "$D/erasure" --device mps
"$py" -B -m e10.c8_subspace "$ROOT" "$WEIGHTS" "$D" "$D/density" --device mps --density
"$py" -B -m e10.c8_head_report "$D" "$D/aggregates"
```

Public-only checks, including figure regeneration from the published CSVs:

```sh
PYTHONPATH=e1:. OMP_NUM_THREADS=2 e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml e10/test_c8*.py
(cd e1 && uv run --locked --with matplotlib==3.11.2 python -B ../results/E10/c8/heads/plot.py)
```
