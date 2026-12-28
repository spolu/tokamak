# E10-C8-X0 · Kinetic construction and verification

[Results](README.md) · [Frozen specification](PLAN.md) · [Kinetic algebra](../../../../e10/c8_x0.py) · [File construction](../../../../e10/c8_x0_build.py) · [Independent audit](../../../../e10/c8_x0_audit.py)

## Provenance

Use validation checkpoints `00225` and `00253` at frame 505, same original unmodified distributions and clock pins as [E10-SEP-B](../../sep/phase/START.md). The binary inputs are full float64 Gkeyll v1 files with MPI box headers and 36 × 24 × 16 × 12 × 8 cells, 48 coefficients each. They cannot be replaced with E0 cell-mean exports. The two species and two signs of triangularity require four unique base files. The [archive and frame conventions](../../../../e1/freerun/twins.py) verify metadata, basis, support, times, revision and complete non-overlapping MPI boxes.

Each original base file was read from its previously verified private object version. Only the tar headers and four independently hash-pinned auxiliary members per shape were needed from the original archives: Jacobian, corner magnetic field and both mapped velocity grids. No bulk tar copy. Check conditional ranges, sizes and complete object/member digests against the verified native manifests before decoding. The initial storage preflight rejected the local certificate chain before any payload; a trusted CA bundle corrected it without disabling TLS verification. The local checker reads `bmag_corn` separately from the verified geometry file; the earlier drift loader returns `bmag`, not the required corner field. Native buffers are aligned before the C calls.

## Polynomial allowance

Write the phase-space DG expansion as a polynomial of degree ≤1 in each of x, y, z, μ, and degree ≤2 in parallel velocity. For every fixed velocity the minimum on the other four coordinates is at one of their 16 corners. At a corner take the lower of the values at v=−1,+1 and the stationary value if the quadratic is convex with an interior vertex. The minimum over all corners is therefore the exact minimum of this polynomial on the reference cell in real arithmetic. This is not a positivity theorem for the continuum distribution or subsequent evolution.

Two independent evaluators:

1. Transform the 48 coefficients analytically to the three polynomial coefficients for v at every corner.
2. Evaluate the original [hybrid basis](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/core/ker/basis/basis_eval_gkhyb.c) at v=−1,0,+1 and recover the quadratic by interpolation. [C wrapper](../../../../e10/c8_x0_native.c).

Require agreement within 10⁻¹² times the local coefficient L1 norm. For minimum m (smaller evaluator result) use a pointwise allowance of 0.8 max(0, m − 10⁻¹² ‖f‖₁). A nonpositive margin authorizes **no change**. Neither original nor final diagnostics exclude these cells. All 5D cell polynomials are rechecked after loading. `negative_before` and `negative_after` count minima <0, whereas `nonpositive_mean` counts f₀≤0. `max_allowance_used` is the maximum absolute pointwise change divided by the original positive minimum, not divided by 80% of that minimum.

## How to change perpendicular pressure

Use solver units, charges and masses. The full distribution already contains the phase-space Jacobian. The [moment kernel](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/ker/gyrokinetic_mom/gyrokinetic_mom_3x2v_ser_p1.c) and [E0 reintegration](../../../../e0/physics.py) include the mapped grid, velocity-space integration, weak product with `bmag_corn` and weak division by the configuration Jacobian J. Perpendicular pressure is mₛ M2⊥/2. This factor of two is unrelated to the ½ phase hypothesis.

In each configuration cell, v and μ cell index, f₀ multiplies 1/√32, f₅ multiplies √(3/32) times local μ in [−1,1]. For allowance h:

- **Slope:** change f₅ by up to √(32/3) h. It has no integral over μ.
- **Exchange:** change f₀ by up to aⱼ=√32 hⱼ, with the changes summing to zero over the eight μ cells at *each* parallel-velocity cell and spatial cell. The v mapping is independent of μ; this leaves all pure parallel moments invariant in exact arithmetic. The μ centers increase monotonically. Maximize the first μ moment of the change inside this symmetric box: subtract aⱼ below the capacity-weighted median, add aⱼ above it, and balance at the median. This saturates the bound obtained by subtracting the median from each μ center and summing aⱼ times its distance from that median. Rescale symmetrically for the actual targets. This construction is not an equilibrium-preserving kinetic closure.

For either direction, the change in the raw μ moment has only its configuration-constant coefficient, proportional to the sum of changes times the corresponding mapped μ coefficient. Apply the weak product and division to a unit coefficient to get the eight-component pressure response R. Its physical cell mean is R₀/√8. Conversion to energy uses the full DG inner product with J, not a product of cell averages. The conversion from pressure-mean change to mean change in Jp is

$$W=\frac{\sum_{j=0}^7 R_j J_j}{\sqrt{8} R_0}.$$

## Gradient and energy constraints

Let A(x,y,z) be available positive pressure-mean capacity and D either 1 or A divided by its y mean (where nonzero). With P the original y-mean pressure and w,u the [fixed radial and parallel tapers](PLAN.md), define

$$C(z)=\frac{\sum_{x,y} W D w P}{\sum_{x,y} W D w},\qquad \Delta p=\pm a\, D u w(P-C).$$

Thus Σ W Δp vanishes for each parallel cell. Because mean-y D=1, the centered derivative of the y-mean change in the untapered interior equals ±a times the original derivative. A zero-capacity location can receive no change. Compute the maximum safe a as the minimum A/|Δp at unit amplitude| over nonzero requests. The [capacity table](capacity.csv) uses fractions. Choose the largest shared amplitude from the frozen ladder, with ties preferring uniform and then slope. Apply the same signed perturbation shape to each opposite pair, not one edit to another.

No new source, potential, grid or boundary files. A compact overlay holds the native source digest, sorted C-order x,y,z,v,μ indices, coefficient index, replacement float64 values and rebuilt file digest. Each overlay is first applied to the original bytes, then read back and applied again. The decoder compares the MPI header and recovers all coefficients. Restoring the original addressed values must recover the entire original binary **byte for byte**. Both signs share the same source. The other species is an identical reference to its original digest.

## Gates and interpretation

- [Audit](audit.csv): `gradient_error` is the L2 norm of the mismatch divided by the norm of the requested change on x=4…7, z=2…13. `profile_error` is relative to the full requested additive pressure field. The `native_` variants repeat the checks through the C kernels. `outside_gradient` divides the norm of the change on the other 32 radii across **all** z by the norm of the requested interior change. The two shoulders are part of the intervention. `fluctuation_fraction` is ‖Δp−mean_y Δp‖/‖Δp‖. `relative_f` uses all 48 original coefficients in the denominator. Number and energy use DG quadrature with the unmodified J. [Radial table](radial.csv) gives means over z=2…13 and a separate RMS over all z, after centering the derivative stencil in x.
- Verify original native M0, M1, M2∥ and M2⊥ against simultaneous archived DG moments and against the second implementation. The C wrapper also computes M3∥ and M3⊥. Release requires relative errors ≤10⁻¹¹ for conserved moments and inventories, ≤10⁻⁸ for the realized pressure-gradient change, no new negative minima, unchanged non-target bytes and exact support. Failure is not a missing or excluded case.
- `raw_charge` is the L2 norm of qₛ ΔM0 before Jacobian division, normalized by the original raw electron-plus-ion charge norm, not by either species individually. The [field source](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gk_field.c) accumulates densities and the [field solver](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gk_field_2x3x.c) then smooths, solves and enforces the connection. The kernel result checks the input, **not** GPU reduction order or recomputed φ. Do not skip the native initialization gate.
- [Predictions](predictions.csv): for the signed pair, Δv = Sₛ(+) − Sₛ(−) evaluated with the unmodified density and actual pressure difference. `target_delta_m_s` in the audit is instead a **single arm** relative to the unmodified origin. Use the original first timestamp interval Δt and compute −2π k γ Δv Δt/Ly, where γ is ½ for the electron hypothesis and −0.6854928432 for the ion hypothesis. Average velocities over native x,z pairs before computing phase. The other species and fixed-offset rules predict zero direct change under fixed E. The mean is unweighted, the RMS uses the geometric mean of the two A-repeat density rotation amplitudes as in [I](../identification/METHOD.md). The same amplitude weights score the measured repeat-to-repeat rotation difference over 12 target patches. The ratios are descriptive, not standard errors.

## Reproduction

Public tests and plot with the [E1 environment](../../../../e1/README.md):

```sh
PYTHONPATH=e1:. e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml e10/test_c8_x0.py
(cd e1 && uv run --locked --with matplotlib==3.11.2 python -B ../results/E10/c8/x0/plot.py)
```

Full replay requires the private, verified base records and [boundary evidence](../boundary/README.md), the original D calibration, and the solver source at `6362e2a19fa52eb7fc095023a14a2939504ecacc`. ROOT is the E1 private root. D must be a **fresh** sibling of the private diamagnetic folder, with only `inputs/{nt,pt}/{elc,ion,elc_mapc2p_vel,ion_mapc2p_vel,bmag_corn,jacobgeo}.gkyl` pre-staged by the data custodian. Check the original archive member hashes. The private logical bundle `e10/c8-x0-01/complete.json` points to the immutable bases and the verified overlay set. No source download or remote write in these commands.

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
py=e1/.venv/bin/python
bash e10/c8_x0_native.sh "$SOLVER" "$D/build"
"$py" -B -m e10.c8_x0 "$ROOT" "$D" "$D/capacity"
"$py" -B -m e10.c8_x0_build "$ROOT" "$D" "$D/seeds"
"$py" -B -m e10.c8_x0_audit "$ROOT" "$D" "$D/checked"
```

Only publish aggregate diagnostics. The [macOS build](../../../../e10/c8_x0_native.sh) verifies both kernel source hashes and compiles the CPU evaluator only. No solver entry point or advance loop is used. Keep distributions, maps, overlays, receipt chains and detailed fields private.
