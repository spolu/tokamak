# E10-C8-P · Measurements and reproduction

[Results](README.md) · [Initial plan](PLAN.md) · [Bulk-flow extension](MEAN.md) · [No-overlap extension](OVERLAP.md)

## Windows and coordinates

Use the [same endpoint](../PLAN.md), transforms and authenticated inputs as the [value investigation](../values/METHOD.md). Reuse its original fluctuation basis and orientation, verified by manifest digest, without estimating a basis on validation data. Each token covers 2 × 2 × 2 cells. Let V be the 32 values in block 2, head 11 before temporal mixing. Use the trained 544 × 32 output projection W and its thin QR factor R, so distances in RV are exactly the projected distances. With q₁,q₂ the two leading real pilot directions, form

```
Z = (q₁ + i q₂)ᵀ R (V − mean_y V)
```

The mean runs over 12 binormal patches, separately per radial and parallel patch. The phase is the angle in this two-dimensional coordinate plane. It is not a measured potential or density phase. Reflection of either axis changes the sign convention but not the primary loss. Also test equalizing the two pilot coordinate RMSs. Controls on common density and φ use cell-to-patch averages, subtract the y mean and form a complex analytic signal via the spatial Hilbert transform. Its Fourier multiplier is zero for the mean and negative frequencies, two for positive frequencies 1–5 and one for the Nyquist mode. These controls have different spectra from Z.

The origin t is a zero-based index in the final 200 real frames. Use pilot positions 9, 19, …, 189, and validation positions 12, 22, …, 192, 19 per simulation. Encode at t−1, t and t+1 independently as the newest token of each eight-frame history. The third encoding is an observed diagnostic target, never a predictor or a replacement. Each segment uses t−8 through t+1; the 19 segments do not overlap one another within the primary panel. The separate network edits at origins 24, 74, 124 and 174 use t−7 through t+1. Panels can share observations. The same 16 validation simulations informed earlier studies. No sealed tests.

## Drift and numerical comparisons

Compute physical gradients of the *observed* potential in volts on the 36 × 24 × 16 native grid. Use centered differences in the interior, periodic y and one-sided x and z ends. Let b be the covariant magnetic unit-vector components, J the geometry Jacobian and B the magnetic-field magnitude. The primary transverse estimate is

```
(vˣ, vʸ) = b_z/(J B) (−∂y φ, ∂x φ).
```

The full diagnostic uses the three contravariant components `(b × ∂φ)/(J B)` including z derivatives. Velocities are averaged over each patch, multiplied by 2 µs and divided by the corresponding patch spacing to give displacement d. At destination patch p the transported field is `Ẑ(p) = Zₜ(p − d(p))`. Use linear interpolation in radius and, for the full check, the parallel coordinate; beyond the grid use linear extrapolation with the nearest two samples. Do not wrap x or z. Interpolate periodically along y with the complex Fourier series; split the Nyquist coefficient evenly between ±6. Compare to linear interpolation along y and a Fourier phase shift alone. This is a frozen-velocity backtrace, not integration of exact particle paths.

The mean control takes the arithmetic y average of the two displacement components at each radial and parallel patch. The fluctuation control subtracts that average. The shifted control rolls velocity, not Z, by six y patches. The stale velocity uses t−4. The previous-increment control repeats the angle change from t−1 to t at the same patch with current amplitude. Select a single multiplier from the [specified grid](PLAN.md) by minimizing mean per-run normalized primary loss across eight pilots; never optimize it on validation. The [bulk check](MEAN.md) uses only the binormal component of the mean. Hold the profile at validation index 12 for all 18 later origins, or use one mean from every sampled pilot history. The frozen control predates every network edit.

On 304 validation transitions (525,312 patch-transitions) the primary backtrace used radial extrapolation at 29,158 destinations (5.55%). The full cross-product check used x or z extrapolation at 90,299 (17.19%). All remained in the comparison. The binormal-only and direct mode checks require no radial extrapolation. [Displacement and support](support.csv)

## Scores

For `u(z) = z/|z|`, the actual rotation is `a = u(Z₊ conj(Zₜ))` and the predicted rotation is `b = u(Ẑ conj(Zₜ))`. The circular loss is

```
L = Σ |Z₊| |Zₜ| |a−b|² / 2.
```

The last factor is `1 − cos(phase error)`, so no phase unwrapping is needed. Equivalently, the numerator rewards agreement where both amplitudes are large. A zero product has zero weight; the fallback unit is 1. No zero products or undefined predicted rotations occurred on validation. Score `1 − L/L_stationary` with `b = 1` for the stationary case. Equal-patch sensitivity drops the amplitude weights. The full-field score uses squared complex errors relative to copying Zₜ. The derivative diagnostic compares `Im(conj(Zₜ) Z₊)` with `−Im(conj(Zₜ) d·∇Zₜ)` in patch coordinates. It reports cosine and least-squares gain of the actual change on the template, without modifying the physical prediction.

For the [mode test](modes.csv), Fourier transform Z along y. Rotate coefficient k by `exp(−2π i k dʸ/12)` using the y-mean displacement. Pool the circular losses for both signs of k. Exclude only the zero and Nyquist modes from this phase-only comparison. Do not convert a wrapped angle to an unambiguous angular velocity. `loss_share` is a mode’s stationary loss relative to modes 1–5 combined.

For each signal and region pool losses over space and histories **within each simulation**, take ratios there and then report medians across the simulations. Ranges are minima and maxima, not uncertainty intervals. Regions are all 18 radial patches, the first six (closed) or the remaining 12 (SOL). All CSV scores and changes are fractions. The [control table](controls.csv) compares measured transverse drift against the named alternative directly: positive `physical_gain` indicates that the measured prediction has lower loss. `current_gain` in [profiles.csv](profiles.csv) compares the current y-mean binormal profile to the named velocity at the same multiplier.

## Network interventions

Use the true eight-token state at each edit origin. Its two latest value tokens are Z₀ and Z₁, **lag 0 current, lag 1 preceding**. This time Z₁ is an earlier token inside the same history, not the last token of a fresh eight-frame encoding. Write `Zⱼ = Aⱼ uⱼ`. The exact symmetric split is

```
Z₁ − Z₀ = (A₁ + A₀)(u₁ − u₀)/2 + (A₁ − A₀)(u₁ + u₀)/2.
```

The terms are orthogonal as real two-vectors at each patch. Multiply them by the actual lag-one attention weight before accumulating squared norms. The reported rotation fraction refers to this decomposition only. The interventions are distinct: set the prior value to `A₁ u₀` (no rotation), `A₀ u₁` (no amplitude change), or `Z₀` (neither). For a predicted forward phase increment b from the preceding token and preceding potential, set the prior value to `A₁ u₀ conj(b)`. This edit uses only available history, not the solver label. Repeating the previous rotation uses the two earlier tokens. These replacements retain amplitude and/or the measured current phase as specified: they test the rotation, not an unrestricted forecast of the pair.

Lift the complex change back through the pilot axes and inverse R. Change only the weighted lag-one contribution in the selected head’s newest query. Keep the original attention, additive binormal means, other directions and other network paths. Cached execution uses the [same causal replay](../stencil/METHOD.md) and agrees with direct re-execution within 2.62 × 10⁻⁷ standardized RMS. In [edits.csv](edits.csv), `mse_change` compares against the solver at t+1, relative to intact FAFT. `recovery` is `1 − Σ||edited−intact||² / Σ||no_rotation−intact||²` for each output field or jointly. `head` is the analogous recovery at the projected head. These ratios need not agree.

## Reproduction

Use the authenticated [E1 local layout](../README.md#reproduction), the same private checkpoint and the archived `values/pilot` evidence from [E10-C8-V](../values/METHOD.md#reproduction). D must be a fresh private sibling of `values`. The commands neither provision machines nor fetch data. The internal files contain restricted state; publish only aggregates. CPU can replace MPS for the frozen network, with possible numerical differences.

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
py=e1/.venv/bin/python
mkdir "$D"
for group in pilot heads; do
  "$py" -B -m e10.c8_phase "$ROOT" "$WEIGHTS" "$D" --group "$group" --device mps
  "$py" -B -m e10.c8_phase_law "$ROOT" "$D" --group "$group"
done
for step in edit mean check; do
  "$py" -B -m "e10.c8_phase_$step" "$ROOT" "$WEIGHTS" "$D" --device mps
done
"$py" -B -m e10.c8_phase_report "$D" "$D/aggregate"
"$py" -B -m e10.c8_phase_check "$ROOT" "$WEIGHTS" "$D" --report "$D/aggregate"
```

The [independent check](../../../../e10/c8_phase_check.py) recomputes velocities with a separate native stencil and patch sum, evaluates the real Dirichlet interpolation formula and uses differences of angles instead of unit-vector chords. It reproduces 4,560 loss sums within 3.11 × 10⁻¹⁵ relative error. It also recomputes both endpoint coordinates from single, non-overlapping frames using the unchanged basis. [Verification](verification.json) · [Disjoint control](disjoint.csv)

Public-only checks:

```sh
PYTHONPATH=e1:. OMP_NUM_THREADS=2 e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml e10/test_c8_phase.py
(cd e1 && uv run --locked --with matplotlib==3.11.2 python -B ../results/E10/c8/phase/plot.py)
```

[Feature extraction](../../../../e10/c8_phase.py) · [Transport](../../../../e10/c8_phase_law.py) · [Interventions](../../../../e10/c8_phase_edit.py) · [Mean profiles](../../../../e10/c8_phase_mean.py) · [Reduction](../../../../e10/c8_phase_report.py)
