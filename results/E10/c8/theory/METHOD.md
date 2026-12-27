# E10-C8-T · Measurement and reproduction

[Report](README.md) · [Plan](PLAN.md) · [Secondary comparisons](FLR.md) · [Source observations](../diamagnetic/METHOD.md)

## Data and score

Reopen the original E10-C8-D evidence and reverify the selected checkpoint, pilot transforms, marker chain, native tails and pinned D observation manifests. No network evaluation or new simulator output needed. Validation uses 16 × 19 origins (positions 12,22,…,192 of the final 200 frames, +2 µs). The eight training pilots keep the D pilot positions 9,…,189 and are used for [I](../identification/PLAN.md), not to fit T. No sealed cases.

- **Density** is the analytic signal of (nₑ+nᵢ)/2 in units of 10¹⁹ m⁻³, averaged over 2×2 x,z blocks before transforming all 24 y cells. **Pair** is the original complex signal from B2.H11. **Potential** is the analytic signal of patch-averaged φ. These last two have 12 y positions. Score the same physical modes k=1…5 on both grids; neither DC nor Nyquist enters. Both signs of k are included separately. These are development observations of the true trajectory, not neural rollouts.
- Use D's signed velocities converted to displacement d in 12-point patches per 2 µs. At each x,z patch and signed k define C as future Fourier coefficient times conjugate of current coefficient, using the unitary DFT. Loss = |C| − Re[C exp(i 2π k d/12)]. Predictors use only current fields. Pool loss within each simulation before computing skill = 1 − loss(candidate)/loss(reference). Summary values are medians, minima and maxima of paired ratios; wins are strictly positive. Cases share geometry and powers; no cell-level uncertainty claims.
- The [D spatial score](../diamagnetic/README.md) shifts a composite signal before comparing point phases. This calculation compares individual Fourier phases. Ratios from the two diagnostics need not agree.

## Velocities

Use native centered radial differences (one-sided at the ends), mean over y and the same metric factor, charges and perpendicular moment definition as D. Use the original solver constants. Form S, N and H at native x,z, with N using T at the stencil center. Never differentiate across a periodic radial boundary. The last closed native cell at x=11 uses x=12 in its derivative.

Use k_perp² = (2πk/Ly)² g^yy at kx=kz=0. Average the geometry coefficient g^yy/B² over y for local b and g^yy for the fixed weight. The deck proxy uses εpol = 2×10¹⁹ (mᵢ + mₑ)/(1.129 T)² and b₀ = k_perp² εpol Tₑ/(e² nₑ). The warm-ion projection uses [the gradient product](FLR.md), avoiding division by a gradient at its zeros. Apply every factor before 2×2 x,z averaging. No normalization or calibration on these validation outcomes.

Thermal denominators are required positive on the whole closed region. The x=12 ion temperature in the boundary stencil was positive throughout. The open region has 215 nonpositive y-mean ion pressures and zero nonpositive y-mean electron pressures. It enters all non-dispersive comparisons, with original signs, not the closed thermal tests. No clipping or selective masks. Split closed patch-times by the average of native Tᵢ/Tₑ over the patch: 4,854/14,592 above one, 9,738 at or below. One simulation never enters the hotter-ion stratum. [Full support](support.csv).

## Table conventions

- [Scores](scores.csv): mode 0 means pooled modes 1–5, not a physical zero mode. E denotes mean E×B. Except stationary, every rule includes E. HM is local polarization, fixed is deck polarization, FLR is warm ions, FLR_Ti includes the ion gradient. N and H include the full corresponding term. Ti_gt_Te and Ti_le_Te are density strata. All ratios in CSV files are fractions, not percents.
- [Cases](cases.csv): pooled closed phase skill relative to stationary for each run and signal.
- [Projections](projections.csv): for a correction A relative to E, print ΣwAS / ΣwS², not a phase fit. Weight w=1 or w=k²Σ|C| over the two frequency signs of density. Weighted means of b, fixed b, ion b and temperature ratio use w, not wS². Project and average within run, then take medians. These descriptive weights can use the endpoint; no velocity predictor uses that endpoint.
- [Independent test](verification.json): a second calculation rebuilt 304 profiles from the native means using explicit differences, unscaled Bessel functions and the deck constants. A direct 24-point sine/cosine projection plus explicit phase differences reproduced all 16 × 10 × 5 closed-density losses within 8.55×10⁻¹⁵ relative. Maximum absolute displacement discrepancy 8.89×10⁻¹⁵ patches. The checker promotes float32 geometry **before** arithmetic; the first check exposed a precision mismatch when it did not.

## Reproduction

From the repository root with the [E1 environment](../../../../e1/README.md). ROOT is the private parent of inspect-c8. D must be a fresh sibling of the authenticated diamagnetic folder, not the original measurement directory. Keep all intermediate arrays outside Git. Collect each group once, then reuse it for I. Only the aggregate files in the last output folder are public.

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
py=e1/.venv/bin/python
for g in pilot heads; do
  "$py" -B -m e10.c8_dispersion "$ROOT" "$D" --group "$g"
done
"$py" -B -m e10.c8_dispersion_report "$ROOT" "$D" "$D/theory"
"$py" -B -m e10.c8_dispersion_check "$ROOT" "$D" "$D/theory"
```

Public checks:

```sh
PYTHONPATH=e1:. e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml e10/test_c8_dispersion.py
(cd e1 && uv run --locked --with matplotlib==3.11.2 python -B ../results/E10/c8/theory/plot.py)
```

[Formulas](../../../../e10/c8_dispersion.py) · [Report code](../../../../e10/c8_dispersion_report.py) · [Independent check](../../../../e10/c8_dispersion_check.py) · [Figure](plot.py)
