# Reproducing the B2.H11 substitutions

[Results](README.md) · [Initial plan](PLAN.md) · [Spatial follow-up](GATES.md) · [Feedback extension](TWO.md)

## Identity and support

Use the [same verified checkpoint](../PLAN.md), eight real frames, train220 transforms, solver clocks and frozen validation tail proofs as the [previous study](../heads/METHOD.md). One temporal head only: one-based block 2, head 11, columns 320…351 before the time output projection. All fit coefficients and spatial maps use eight training pilots, positions 9, 19, …, 189 in their final 200 frames (152 histories). A position is the zero-based index of the last observation.

- Primary: validation16 × positions 34, 84, 134, 184. [Plan before fitting](https://github.com/spolu/tokamak/commit/1234c18c3306b1356d897b9b0426bb0e8913c0c9).
- Spatial: validation16 × positions 18, 68, 118, 168. [Plan after seeing the pilot coefficients and first 11 primary histories](https://github.com/spolu/tokamak/commit/552606d50ab84a1ddd6ebd2d100bff73706076b0). Coefficients measured on validation are descriptive only.
- Feedback: validation16 × position 99 × four steps. Intact, no direct history, one and seven fixed coefficients in the initial plan. [Adaptive extension](https://github.com/spolu/tokamak/commit/89bbd26b87168b4b164a601452640b48447b5f4d) after inspecting the primary substitutions. All comparisons use the same initial states. These histories are not independent simulations. No new training of FAFT or solver runs. No accesses to the held-out tests.

## Targets and scores

Let `d_j = V(t−j) − V(t)` for `j=1…7`. V is a 32-component learned value at a 2×2×2 patch, not a velocity. Let W be the 544 × 32 slice of the output projection. Relative to using only the newest value, the intact contribution in the residual stream is `m = W D`, where `D = Σ α_j d_j`. We use the actual attention output minus the newest value; we separately reconstruct the rotary attention weights in double precision. There is no output bias in this difference. We compute norms with the thin QR factor R of W, which preserves the projected dot products.

For arbitrary output x (projected contribution, density or nine fields), define

```
recovery = 1 − Σ ||x_variant − x_intact||² / Σ ||x_self − x_intact||²
mse_change = Σ ||x_variant − x_Gkeyll||² / Σ ||x_intact − x_Gkeyll||² − 1
```

`self` replaces this head’s weighted result with its current value only. For the projected contribution that means zero D. All forecasts use standardized fields on every grid cell, no centering or masking. Pool errors before ratios over origins within a run at the same lead. Report medians and extrema across runs, not confidence intervals. Correction recovery can be negative, and a high recovery does not guarantee a small `mse_change` if the intact network had very low error. The initial criterion for a close fixed substitute was ≥90% median recovery on all three measures and ≤5% median density MSE increase. `runs_meeting_cut` applies those limits per run. It is not a blind selection criterion.

## Formulas in the tables

- `self`, `half`, `mean`: zero D, `0.5 d₁`, or the pilot mean weights applied to all seven differences.
- `lag1`, `lag2`, `lag7`: regress m on `W d_j` using one shared scalar per lag, no intercept. V already includes prior temporal mixing. `isolated1`, `isolated7` recompute only the differences after substituting current values at every query of block 1. This gives per-frame features; the original V(t) remains in the intact path.
- `term1`: `α₁ d₁`. `two_tokens`: `α₁ / (α₀ + α₁) d₁`. `local_gain`: `(1−α₀) d₁`. `local_gain_fixed_mix` keeps the true total past weight and divides it over the seven lags according to their conditional pilot proportions. `fixed_gain_local_mix` does the reverse. `shifted` uses weights six patches away in periodic y on unchanged V's.
- `lag1_drift` adds transverse advection of the current V to the lag-one regressor. The estimated x and y displacements are averaged within a patch before differencing V on the patch grid. `lag1_wrong` substitutes the same-axis control.
- `patch`, `delta1`, `delta7`, `advection`: local affine maps into 32 components using the current nine-channel patch, its last increment, seven successive increments or current advection of eight moments, respectively. `_drift` and `_wrong` add both latest and preceding advective terms or controls, while keeping temporal increments. Fit pilot-only, predictor RMS scaling about the mean, ridge penalty 0.01 and unpenalized intercept. A common invertible output-coordinate transform cancels from the normal equations. These are not single-coefficient laws.

The scalar [density expressions](density.csv) instead approximate `n_intact(t+1) − n_self(t+1)` after the entire network. `increment`, `two`, `seven` use one, two or seven successive `n(t) − n(t−1)` increments, newest first. `drift` uses current A(n); `defect` uses the latest increment minus previous A(n). Other rows combine increments with current then previous advection or wrong-direction controls. No intercept. Standardizing n scales all terms and the target equally. No future Gkeyll field enters these fits.

```
A(f) = Δt b_z / (J B) [(∂y φ)(∂x f) − (∂x φ)(∂y f)]
wrong(f) = Δt b_z / (J B) [(∂x φ)(∂x f) + (∂y φ)(∂y f)]
```

Here Δt = 2 µs and φ is in volts. Use physical gradients centered in the interior, periodic in y and one-sided at both radial ends. The wrong-direction control has as many inputs as the corresponding drift model. These approximations omit parallel terms, compressibility and other contributions to the actual GK evolution.

## Spatial and feedback checks

For [radial.csv](radial.csv) let `u = W d₁`. The optimal coefficient is `Σ u·m / Σ |u|²`, pooling all patches in the indicated region and panel, not the median of coefficients. Its decomposition is `weighted + older`, where `weighted = Σ α₁ |u|² / Σ |u|²` and `older = Σ u·(m − α₁ u) / Σ |u|²`. `recovery` in this table alone describes the in-panel scalar projection. `difference_energy_share` and `message_energy_share` are fractions of the total squared norms of u and m. Radial patch j covers cells 2j and 2j+1. Closed patches are 0…5, SOL patches 6…17.

For [gates.csv](gates.csv), `global`, `regions`, `radial`, `map` use respectively 1, 2, 18 and 144 pilot least-squares coefficients. `reversed` mirrors the radial coefficients. `rounded` and `copy` use 0.9 and 1. `positions`, `static` and `latest` compute a two-token weight as if each observed frame were identical. They use respectively zero standardized dynamics and static inputs; zero dynamics and real static inputs; or the actual latest frame and static inputs. Because identical V vectors stay identical under any attention weights, a one-frame pass and the relative rotation give the same coefficient. Apply each resulting coefficient to the **real, full-context** lag-one difference. These controls are not claims about physical startup states.

Newest-query changes leave all earlier causal tokens unchanged. The replay caches the prefix through block 2’s temporal residual and older temporal inputs at later blocks; it recomputes all affected operations. The largest RMS discrepancy against direct re-execution was 2.67 × 10⁻⁷ standardized units. Feedback does **not** use the cache. It substitutes at every query, retaining V at the first token, and omits unavailable lag terms on short prefixes. Each variant then feeds back its own predictions. We checked the two-token formula independently using an explicit band mask and FP64 scaled dot-product attention on actual queries, keys and values. The maximum absolute attention-output difference was below 1.8 × 10⁻¹⁵ in FP64. Substituting that implementation in all 64 feedback predictions reproduced the 576 field MSEs within 3.4 × 10⁻⁶ relative.

## Files and commands

[replacements.csv](replacements.csv) has newest-query summaries; [fields.csv](fields.csv) splits the metrics by field. [feedback.csv](feedback.csv) and [two.csv](two.csv) use the all-query protocol. `all` denotes a joint MSE before ratios. `mean_mse` is an arithmetic mean over simulations, unlike the median relative changes. All CSV ratios are fractions, not percents; `_lo` and `_hi` denote extrema. [summary.json](summary.json) contains scalar coefficients, checks and mean weights. Squared norms of individual lag terms are not additive because the terms are correlated.

Use the [parent private layout](../README.md#reproduction), the previous [head evidence](../heads/METHOD.md#reproduction) under `P/heads/heads`, and a fresh `P/stencil`. No external reads, workers or remote execution. The code checks the full checkpoint identity and input hashes. Use `cpu` instead of `mps` off Apple Silicon; small floating-point differences are expected.

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
py=e1/.venv/bin/python
D="$P/stencil"
mkdir "$D"
for group in pilot replacement feedback; do
  "$py" -B -m e10.c8_study "$ROOT" "$WEIGHTS" "$D" --device mps --group "$group"
done
"$py" -B -m e10.c8_stencil_report "$D" "$D/aggregate"
for module in c8_gates c8_two; do
  "$py" -B -m "e10.$module" "$ROOT" "$WEIGHTS" "$D" --device mps
  "$py" -B -m "e10.$module" "$ROOT" "$WEIGHTS" "$D" --report "$D/aggregate"
done
```

Public-only checks:

```sh
PYTHONPATH=e1:. OMP_NUM_THREADS=2 e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml e10/test_c8_stencil.py
(cd e1 && uv run --locked --with matplotlib==3.11.2 python -B ../results/E10/c8/stencil/plot.py)
```

[Model and replay](../../../../e10/c8_stencil.py) · [Formulas](../../../../e10/c8_formulas.py) · [Primary experiment](../../../../e10/c8_study.py) · [Reduction](../../../../e10/c8_stencil_report.py) · [Gates](../../../../e10/c8_gates.py) · [Two-token test](../../../../e10/c8_two.py) · [Checks](../../../../e10/test_c8_stencil.py)
