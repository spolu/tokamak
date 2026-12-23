# E10 · Reproduce the alignment study

[Results](../results/E10/alignment/README.md) · [Frozen choices](../results/E10/alignment/PLAN.md) · [E9 source setup](../e9/README.md#authorized-local-inputs-only)

## Public checks

From the repository root, using the [E1 environment](../e1/README.md):

```bash
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=3
e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml --tb=short e9 e10
e1/.venv/bin/ruff check --config e1/pyproject.toml e9 e10 results/E10/alignment/plot.py results/E9/outward/plot.py
(cd e1 && uv run --offline --locked --no-sync --with matplotlib==3.11.2 python -B ../results/E10/alignment/plot.py)
```

## Authorized local inputs only

The E9 cache, E0 receipts, E3 forecast panel and original `faft-zero-xl-400k` are private. No remote reads. Use a fresh private destination. Never publish per-history measurements, predictions, checkpoints or derivatives. Checks enforce a pinned source panel and verified native cuts. Use `--device cpu` if MPS is unavailable; floating-point results can differ by backend.

```bash
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=1
py=e1/.venv/bin/python
src=e1/.private
d=.cache/e10-align-replay
$py -Bu -m e10.alignment "$src" .cache/e9-ion/data "$d"
$py -Bu -m e10.align_predict "$d" "$d/fit"
$py -Bu -m e10.align_control "$src" "$d" "$d/tables"
$py -Bu -m e10.align_check "$src" "$d" "$d/tables"
$py -Bu -m e10.align_age "$src" "$d" "$d/tables"
export OMP_NUM_THREADS=3
$py -Bu -m e10.align_xl "$src" "$d" pilot --device mps
$py -Bu -m e10.align_xl "$src" "$d" validation --device mps
$py -Bu -m e10.align_path "$src" "$d" --device mps
$py -Bu -m e10.align_atlas "$d" "$d/tables"
```

The order above reproduces the tables. In the investigation the primary direct-data fits preceded the network probes. The age, matched spectral magnitudes, warm comparison and low-band splits are post-hoc diagnostics. The public report directory contains only aggregate outputs.

## Identities and checks

[alignment.py](alignment.py) receives the 200 final frames of E0 cuts for 48 runs, x = 12 and z = 8. For one snapshot use normalized Jacobian weights w with half weight at binormal endpoints. Write X = rFFT(√w δn/σn), Y = rFFT(√w δv/σv) with orthonormal FFT and δ denoting deviation from the weighted y mean. Multiply positive modes by m = 2 except Nyquist; m = 1 for DC and Nyquist. Then

$$c_k+i q_k=m_k X_k^*Y_k,\qquad \rho=\sum c_k,\qquad S=\sum m_k|X_k||Y_k|,\qquad a=\rho/S.$$

S is spectral magnitude overlap, a is a magnitude-weighted mean cosine. Both depend on the chosen basis. For a band L, its contribution to G is $H\sum_{k\in L}c_k$. Its size is $H\sum_{k\in L}m_k|X_k||Y_k|$ and its alignment is the ratio of contribution to size. `accounting.csv` averages each snapshot quantity over time. `low`, `mid`, `high`, `ends` denote 1–2, 3–5, 6–11 and {0,12} respectively. Unit for G, H and their band terms: 10²⁰ m⁻² s⁻¹. `*_error` = MAE / mean absolute G within each run. These modes describe the simulated sector; neither their wavelength nor their index identifies a global instability.

For any product Z = A B, the exact difference between two states is ΔZ = ΔA (B₁+B₂)/2 + ΔB (A₁+A₂)/2. For temporal variation use a snapshot and the two time means as the states. Assign each term its time covariance with Z divided by var(Z); the constant offset from the product of means has zero covariance. Likewise, a band’s share of ρ variation is cov(c_band,ρ)/var(ρ). Values can be negative. Average shares across runs, not cells. For shape differences between two time averages, add the change in the within-run time covariance cov(A,B) explicitly. `shaping.csv` uses H and ρ; `bands.csv` uses low-band size and alignment.

[align_check.py](align_check.py) independently verifies weighted moments with `numpy.cov` and modes with explicit complex exponentials, including the final E3 autonomous trajectories. `warm-bands.csv` spans all 100 warm frames. Compare to `bands.csv` rows with `panel=validation,period=last`, not `full`. [align_age.py](align_age.py) intersects the nominal 2 µs time slots of each shape pair after requiring absolute slot error below 0.05 µs and contiguous times. `last120` uses the last 60 common frames. No imputed matches or dropped runs.

**Physical cross-check.** The binormal derivative term in radial E×B drift uses −bz/(JB). The periodic control applies the centered-difference multiplier i sin(2πk/24)/Δy to the potential before multiplying by this geometric factor. `periodic` uses uniform weights, `periodic_w` uses native weights, `native_y` also restores the one-sided endpoint stencil. Only the complete E0 reference includes the other, z-derivative term. The control confirms sign and normalization in coordinate space. The density–potential cross-spectrum used as a predictor separately normalizes both uniform-y fields by their RMS before the transform.

## Forecasts

[align_predict.py](align_predict.py) uses the [paired E9 readouts](../e9/paired.py). Four snapshots through t = 49…174 inclusive. Joint y/time targets cover t+1…t+h for h = 1, 5, 10, 25 frames, using a single mean per target block. The product estimate multiplies the three *predictions*, never the observed factors. `persist` copies the preceding equal-length block; `mean100` uses the most recent 50 frames; `pilot` uses the eight training runs only. All target and feature scales are training-only.

Every full view includes the same 4×56 input slots (unused standardized entries are zero). Spectral predictor profiles include four band powers each of n, v and potential, plus four band overlaps. Signed adds four c sums. Phase adds three q sums; the endpoint sum is identically zero. Voltage adds four real and three imaginary density–potential cross-spectral sums to Spectra. No gap, shear or radial gradients in the reduced cross-panel test. The gap gradient and profile gradient slots use centered differences before standardization; the constant spacing cancels out. Power and signed triangularity are repeated in time unless ablated. No elongation variation exists in the eight pilot fits.

Ridge uses the same per-column penalty for every view (0.05 × 1,008 × number of active flattened Base columns). The small transformer uses two causal blocks, four heads and 32 hidden channels with a 16-scalar output; identical seeded draws, physical batch four, 512 AdamW updates each. `validation` = full 16-run evaluation. `validation_short` = same 16 runs with reduced inputs; `other_train` = 24 further cases using those same reduced fits. `*-scores.csv` and `*-contrasts.csv` use the [E9 definitions](../e9/README.md#scorecards). Centered gain removes each run’s mean error per seed. `*-runs.csv` retains one aggregate MSE and centered MSE per run for G and ρ, not predictions. [align_control.py](align_control.py) verifies the original Spectra and Voltage ridge paths before giving all non-DC uniform cross-spectral magnitudes to a matched ridge control. `magnitude.csv` compares every entry to that augmented baseline. `Fresh` and `Stale` differ by an 80 µs delay of signed cross-spectra only.

## FAFT response atlas

[align_xl.py](align_xl.py) uses the [E10 XL histories](xl.py), four per run, with t the newest observed frame. Differentiate ρ and H for the +2 µs forecast in physical units. Apply the chain rule dG = H dρ + ρ dH. Scale one Fourier map along the difference from initialization, with 16 fixed signed output-channel permutations as norm controls. Gate each temporal head’s newest non-self write. Select the head with highest RMS ρ derivative on pilots only. Recompute validation outputs once per self-only head cut in that block, plus prior block 2 head 9. `edits` rows are the 17 block heads then the prior head; columns are ρ, H, G. Public indices are one-based for heads and zero-based for Fourier bins.

For each physical positive mode 1–11 and observed time, contract gradients at x = 12 with the inverse transform of i times that mode (phase per radian) or the mode itself (fractional amplitude). Exclude real DC and Nyquist. Rotate potential alone, eight moments together, or all nine, coherently in z. These preserve per-mode power to first order, not the native endpoint weighting, quasineutrality or a physical trajectory. `phase_rms_by_lag` is oldest to newest. Check derivatives with ±0.02-radian edits of the newest potential mode 1 and ±0.02 selected-head gains. [align_path.py](align_path.py) differentiates with the forecast velocity path stopped; subtract this derivative from the intact one to recover the velocity contribution. [align_atlas.py](align_atlas.py) projects each term onto the total derivative and divides by total squared norm. These gate sensitivities depend on parameterization and are not time-variance shares in Gkeyll.
