# E10-C8-V · Measurement and reproduction

[Results](README.md) · [Primary plan](PLAN.md) · [Pilot-driven extension](SPATIAL.md) · [Two-token rule](../stencil/README.md)

## What counts as a value?

We froze the [C8 B8 startup-reweighted checkpoint](../PLAN.md). For each 2 × 2 × 2 patch the 11th head of block 2 produces a 32-component value V before mixing time. This is the value slice of the temporal QKV projection, columns 320…351 within V. It has already seen the encoder, static conditioning, all of block 1 and spatial processing in block 2.

The head's 544 × 32 output projection W determines how changes reach the network. With thin QR `W = U R`, use `Y = R V` as the 32 coordinates. Dot products and lengths of Y equal those of `W V`. Thus we do not mistake a large but suppressed coordinate of V for a large delivered signal. Output bias cancels in differences. The principal axes describe this representation of this checkpoint, not a canonical set of physical variables.

Use lag index j = 0 for the latest token. Separate three signals:

- **Fluctuation:** `C Y₀`, where C removes the mean over the 12 binormal patches independently at each radial and parallel patch. Applied to physical features, C retains each within-patch offset separately. This discards location-dependent offsets and binormal means.
- **Change:** `Y₀ − Y₁`, uncentered. This measures the difference between adjacent encoded tokens in one forward pass, not two separate eight-frame predictions.
- **History contribution:** `M = Σ αⱼ (Yⱼ − Y₀)` with the intact attention weights. This is the change in the projected head output relative to retrieving the current value alone. It uses all eight tokens.

## Support and fitting

Each history has eight true observations. Use 152 pilot histories (eight training simulations × 19 positions 9, 19, …, 189 in the last 200 real frames), 64 primary validation histories (16 simulations × 28, 78, 128, 178), and a separate 64 for the spatial extension (39, 89, 139, 189). All positions are zero-based last observations. The same two validation geometry groups have informed model development. New windows are not new independent simulations. Include every cell with no clipping or low-density masking. Only forecast scoring uses the next Gkeyll frame.

Per patch X contains eight cell values of each proposed physical feature. Fit the same linear map at every position using pilot-only second moments, scaling predictors by their RMS on those pilots. Ridge penalty 0.01 against mean squared error. Fit fluctuation and change maps separately, with no intercept. Solve in both directions. Explained power means `1 − Σ residual² / Σ target²` on validation, aggregated over patches, histories and the coordinates of the target within a simulation. This score can be negative. No variance subtraction beyond C for the fluctuation score; the change score is uncentered.

From the 32 × 32 pilot second moments of each signal, take eigenvectors in decreasing eigenvalue order. For each axis choose the physical feature and within-patch Haar contrast with highest absolute pilot cosine, excluding the wrong-orientation controls. Fix the axis sign for positive pilot alignment. Test that same pairing on validation. The eight contrasts are the patch mean and sign changes in x, y, z or their products, normalized to unit length. The change cosines are uncentered. Nearby eigenvalues can make individual axes unstable. These pairings are descriptions, not a one-to-one assignment of physical fields to components.

## Physical dictionary

Reference density 10¹⁹ m⁻³, reference speeds 10⁶ m/s for electrons and 10⁴ m/s for ions. Divide each native moment of order k by `n_ref v_ref^k`. Rigid changes of units disappear after predictor scaling. With n = M0, m = M1, P = M2∥ and T = M2⊥ in the corresponding units:

- `raw`: `(nᵢ+nₑ)/2`, `nᵢ−nₑ`, m, P, T for both species, and φ. `common`, `charge`, `phi`, `flow` and `second` take the indicated subsets. These are native moments, not velocity and temperature ratios.
- `gradients`: radial and binormal derivatives of common density; electric components `−∂xφ`, `−∂yφ`; transverse E×B components `(−∂yφ, ∂xφ) b_z/(JB)`; a polarization proxy `−ε div⊥ grad⊥ φ / (e n_ref)` using the x,y contravariant metric and Jacobian; and `∂z M1` for each species. This last quantity is a field-aligned coordinate derivative, not a complete parallel compression term. Use centered gradients with periodic y and one-sided x,z edges, including for the polarization divergence. No radial wrap or inferred sheath values.
- `electric`: φ, density difference, electric components, both velocities and the polarization proxy. `raw_grad`: raw, gradients and two anisotropy proxies `n(P − T/2) − m²`. The polynomials avoid division and do not imply physical temperatures where density is invalid.
- `drift`: `−2 µs v_E · ∇f` for each native moment f. `wrong`: same-size control using the sum of same-axis gradient products instead of the antisymmetric cross term. `raw_drift` and `raw_wrong` append each to raw. `all` combines `raw_grad` and `drift` (28 fields × eight offsets). No kinetic targets, power or shape scalars are supplied to these auxiliary maps.

## Interventions and denominators

**Only the weighted value output of the newest B2.H11 query changes.** Other queries, keys, values outside this head, and the residual path entering the edit stay intact. Subsequent computation runs normally. Earlier causal inputs are cached as in the [stencil experiment](../stencil/METHOD.md).

- For the fluctuation map replace `Σ αⱼ C Yⱼ` by `Σ αⱼ F(C Xⱼ)`, retaining each token’s actual binormal mean. The reference ablation retains the means alone. For the change map replace the **entire** M by `Σ αⱼ F(Xⱼ − X₀)`. The reference ablation retrieves the current token alone. The linear map F can run after weighted summation without changing the result. `offset` moves the physical predictors six patches in y, with the same fitted map and original weights. Rank controls retain exact neural signals in the first k pilot directions, not a physical approximation.
- Recovery in [substitutions.csv](substitutions.csv) and [fields.csv](fields.csv) is `1 − Σ||candidate − intact||² / Σ||reference ablation − intact||²`. Measure it at the projected head and after the full network. Compare the same forecasts with the next solver frame: `mse_change = SSE(candidate)/SSE(intact) − 1`. Forecast outputs use the original standardized fields. `close` requires at least 90% median recovery at the head, density and joint forecast, plus at most a 5% median density error increase. Readout skill and substitution recovery have different denominators.
- For [interventions.csv](interventions.csv), shift the chosen channels by 12 native y cells in all eight observed frames, recompute through the value projection, and insert only those V's into the **original** weighted sum. Shifting density sum leaves the difference intact and vice versa, in physical density units. Shifts preserve the selected pattern's amplitude but input displacement norms differ across groups. They can disrupt physical consistency. `movement_to_error` is the RMS forecast displacement divided by intact forecast RMSE. The other RMS columns divide projected value or weighted-value movement by movement under shifting all nine fields.

## Exact path accounting and spatial controls

Let x be the residual before the B2 time layer norm. Split it additively into dynamic encoder (no bias), static and bias, block 1 spatial/time/MLP increments, and block 2 spatial increment. The final linear operation is `Y = s A x + constant`, with `s = 1 / sqrt(var(x) + ε)` and A the composition of channel centering, learned layer-norm gain, the value projection and R. For fluctuations use `C(s A x) = mean(s) A C(x) + C((s − mean(s)) A x)` at each radial and parallel patch. For changes use `Δ(s A x) = mean(s) A Δx + Δs A mean(x)` where the means are over the two endpoints. The separate scale term retains effects of the shared normalization. Signed share is `Σ term · total / Σ ||total||²`. Shares add to one **within each simulation**, unlike their medians or the separate squared norms. The split depends on the specified scale convention.

The [extension](SPATIAL.md) applies the two-endpoint identity to every lag-minus-current pair, then weights by the intact attention. Each spatial branch before its linear up projection is the down-projected shortcut plus radial, binormal Fourier and parallel increments. We project each separately and check the sum. A `remove_` edit subtracts that one contribution at the head; it does not disable that operation elsewhere. The Fourier decomposition acts on M around the **12-patch** periodic axis with all 32 coordinates, preserving real conjugate pairs. `low` retains modes 1–2, `mean_low` retains 0–2, `high` retains 3–6. Compare the pilot rank-two projection against eight random orthonormal pairs in projected coordinates (seed 815). This is a same-rank control, not an equal-energy intervention.

## Circular-filter follow-up

After seeing the primary and path results, [we fixed another comparison](SPECTRAL.md) on 16 × four histories at 11, 61, 111, 161. Let the subscript k denote the unitary discrete Fourier transform around the 12 periodic y patches. Estimate `Ŷ(k) = X(k) B(k)` with a separate complex ridge map per frequency, shared across radial and parallel positions. Real inputs imply conjugate negative frequencies and real zero and Nyquist maps. Use the same penalty on real-space convolution coefficients as on the equivalent expanded linear design. Set the fluctuation estimate at k = 0 to zero. No absent observations or circular shifts in time, x or z. The synthetic direct design test checks normalization and lag order.

In [ring.csv](ring.csv), `local` uses just the current patch and `ring` uses every y patch at the same x,z patch coordinates. Density is common density. Density and potential have two y samples apiece after averaging over x and z **within** the patch. `pair` uses these four numbers. `raw` and `all` retain all eight offsets. The fluctuation and change columns measure explained signal power, with `pc12` restricted to the two leading pilot axes. Only change fits are inserted into FAFT's full history term. The forecast columns have the same definition as the earlier change interventions. The `self` row supplies the zero-estimate baseline.

For [phase.csv](phase.csv) compute each run’s complex normalized cross-power of PC2 with PC1, `Σ z₂ conj(z₁) / sqrt(Σ|z₁|² Σ|z₂|²)`, per spatial frequency. Report the median magnitude, real and imaginary parts separately, plus the argument of the mean complex coefficient. The power column is the fraction of total two-axis power at that frequency including the conjugate mode where applicable. A high coherence near ±90° supports spatial quadrature on that band, not temporal phase propagation. The real Nyquist component cannot encode a sine partner.

## Reproduction

Use the [authenticated E1 layout](../README.md#reproduction), the same private checkpoint and a fresh private destination. No infrastructure or remote access. The model check, pilot scales, validation clock/geometry and tail checks use the same [code as the parent study](../../../../e10/c8.py). The E1 environment supports `cpu` instead of `mps`; numerical roundoff can differ.

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
py=e1/.venv/bin/python
mkdir "$D"
"$py" -B -m e10.c8_value_fit "$ROOT" "$WEIGHTS" "$D/pilot" --device mps
for module in c8_value_replay c8_value_space; do
  "$py" -B -m "e10.$module" "$ROOT" "$WEIGHTS" "$D" --device mps
done
"$py" -B -m e10.c8_value_report "$D" "$D/aggregate"
"$py" -B -m e10.c8_value_spectral "$ROOT" "$WEIGHTS" "$D" --device mps
"$py" -B -m e10.c8_value_modes "$D" "$D/aggregate"
```

Public-only checks:

```sh
PYTHONPATH=e1:. OMP_NUM_THREADS=2 e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml e10/test_c8_values.py
(cd e1 && uv run --locked --with matplotlib==3.11.2 python -B ../results/E10/c8/values/plot.py)
```

All exported ratios are fractions, not percents. `_lo` and `_hi` are minima and maxima, not confidence intervals. Except for pilot-only fields, pool within a run first, then report medians, extrema and counts across runs. [Features and decomposition](../../../../e10/c8_values.py) · [Pilot calibration](../../../../e10/c8_value_fit.py) · [Interventions](../../../../e10/c8_value_replay.py) · [Spatial checks](../../../../e10/c8_value_space.py) · [Reduction](../../../../e10/c8_value_report.py) · [Convolutions](../../../../e10/c8_value_spectral.py) · [Phase](../../../../e10/c8_value_modes.py).
