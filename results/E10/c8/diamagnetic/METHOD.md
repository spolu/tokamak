# E10-C8-D · Measurements and reproduction

[Results](README.md) · [Initial plan](PLAN.md) · [Half-electron rule](HALF.md) · [Additional offsets](OFFSETS.md)

## Fixed support and operators

This diagnostic uses the frozen [E10-C8-P observations and interventions](../phase/METHOD.md) and their original [B2.H11 value basis](../values/METHOD.md). Z is the complex pair of leading projected value fluctuations in the 32-channel temporal head. The older study measured an eight-token diagnostic separately at consecutive observed times. Here we transport Z over the periodic y coordinate at fixed radial x and parallel z patch locations. Do not equate its phase with a particle velocity.

Use the previous 152 pilot origins and 304 validation origins, 19 per simulation. The pilots have κ = 1.7 and |δ| = 0.60, both triangularity signs and four powers. The 16 validation simulations cover κ = 1.2 with |δ| = 0.15 and κ = 1.8 with |δ| = 0.60, both signs and the same four powers. Use the same t for +2 and +4 µs. At +4, the diagnostic target is the newest observed token of an eight-frame window ending two frames later, not two model predictions. The two velocities in that interval are both set to the observed t velocity. Overlapping diagnostic windows are not independent cases. No outcome-based exclusions or feedback from future states.

Start at the native 36 × 24 × 16 cell means. With solver mass m, signed charge q, Jacobian J, field strength B, covariant component b_z, and overbar denoting the arithmetic average over the periodic y coordinate, define

```
F = b_z/(J B)
E = mean_y(F ∂x φ)
p⊥s = (m_s/2) M2⊥s
S_s = mean_y(F) ∂x mean_y(p⊥s) / [q_s mean_y(n_s)]
```

The factor ½ in the **pressure definition** comes from two perpendicular velocity degrees of freedom ([native convention](../../../../e0/physics.py)). It is distinct from the **fitted** multiplier of the electron drift. For singly charged species, qₑ = −e and qᵢ = +e. S is the scalar perpendicular-pressure, mean-profile approximation to the y component of `b × ∇p / (q n B)`. It omits parallel-coordinate derivative terms and does not model equilibrium force balance, anisotropic curvature corrections or diamagnetic cancellation in the continuity equation. No fitted sign flips before regression.

Take centered two-point differences in x with one-sided ends, no radial wrapping. Form the ratios at native x,z, average over the two x and two z cells of each patch, then multiply by Δt/(2 Δy) to express velocities as displacement in binormal patches per 2 µs. Storage uses the 12-patch spacing for every candidate. In the 24-point check multiply by two again. E agrees with the previous mean-flow calculation on every origin. The [fourth-order check](../../../../e10/c8_drift.py) differentiates a five-point polynomial at every native radius including the ends. The coarsening check averages each adjacent radial pair before differentiation, including potential, geometry factor and mean moments, and uses twice the native spacing. The named formulas keep the original coefficients.

Point densities and pressures can be nonpositive. Average the original fields, including those points, **before dividing**. Fail if a mean-density denominator is nonpositive. On validation, 3,047 point densities and 19,876 point perpendicular pressures were nonpositive, with zero nonpositive y-mean densities; smallest y-mean density 6.69 × 10¹⁵ m⁻³. Of the 215 nonpositive y-mean perpendicular pressures, all were ions in the SOL. Signed values were retained. No clipping, masking or positive-floor correction. [Counts by region and species](summary.json) are for the 304 primary origins, in electron, ion order.

## Calibration and scoring

A candidate displacement is `d = γ E + α Sₑ + β Sᵢ` in patch units. Coefficients were fit on training pilots only. This study uses the y-mean velocity for E throughout; **1.25 E** is the speed from the previous experiment applied to that same mean. The newly fitted E-only speed need not be 1.25: the old [speed scan](../phase/PLAN.md) used the full local transverse drift, a different score and a discrete grid.

For pilot calibration Fourier transform Z along y. For mode k let `Cₖ = Z₊(k) conj(Zₜ(k))` and `ωₖ = 2π k/12`. The exact modal loss at displacement d is `|Cₖ| − Re[Cₖ exp(i ωₖ d)]`. Sum over positions, times and **both signs** of k = 1…5. Exclude DC and the real Nyquist component from this calibration and the modal check only. Divide each simulation’s sum by its stationary loss and average the eight ratios. Fit by bounded L-BFGS-B using analytic gradients and the Cartesian product of three starts per free coefficient. For γ use bounds [0,2] and starts 0.5, 1, 1.5; for signed terms [−2,2] and −1, 0, 1; for nonnegative terms [0,2] and 0, 0.5, 1. Report the lowest attained loss, not a proof of global optimality. All nine starts agreed within 10⁻⁸ loss on the primary two-species solution. Leave-one-power-out checks refit on the other six pilots. No validation result enters a fit.

- [Coefficients](coefficients.csv): `omit_MW=none` is the eight-pilot fit. Otherwise both signs at the named power are held out; `eval_skill` then refers to those two pilots. `unit_e`, `unit_i` add the full signed species term. `gain` fits one γ and `regional` two, for closed patches 0–5 and SOL patches 6–17. `electron`, `ion`, `pressure`, `positive` keep γ = 1. `joint` frees all three. The [secondary rule](https://github.com/spolu/tokamak/commit/ab8b312825d85a2c14bdb36286ce82338f2e565f) sets α = ½, β = 0, γ = 1. Unlike the explicitly fit models it has no optimizer row.
- **Primary spatial score:** predict the target complex field by shifting the observed field with a periodic Fourier interpolant. Split Nyquist symmetrically. No radial interpolation. Score `Σ |Zₜ| |Z₊| [1 − cos(arg Z₊ − arg Ẑ)]`. The code uses equivalent unit-vector chord lengths, with no phase unwrapping. Include all cells. Compare with the stationary forecast in [phase.csv](phase.csv); [modes.csv](modes.csv) is the independent frequency-by-frequency view.
- `training` and `stale` in the primary tables hold E fixed to current and use each of the **two fitted species** with the corresponding average pilot profiles or the same simulation’s profiles from four frames earlier. By contrast [offsets.csv](offsets.csv) tests the **half-electron rule** at those profile ages. Actual and synthetic common density are `(nₑ+nᵢ)/2`; the density and potential controls use spatial analytic signals, not the network.
- **Interventions:** keep the [original phase edit](../phase/METHOD.md#network-interventions) with 64 histories. From the preceding token and preceding observed velocity, estimate its forward rotation b. Substitute the current unit phase times `conj(b)` at lag one, preserving measured preceding amplitude, attention weights, means and other components. All other paths remain intact. Forecast the next observation. [edits.csv](edits.csv) reports MSE increase vs intact FAFT and recovery of squared distance to intact relative to removing the rotation. `head` is the recovery at the projected head. These are one-step neural interventions, not a full simulator replacement.
- [paired.csv](paired.csv) reports `1 − loss(rule)/loss(reference)` and the count strictly better. In the MSE rows loss is the actual next-frame MSE, **not** its excess over intact. For each run pool errors over the matched histories before dividing, then take medians and ranges over simulations. All CSV ratios are fractions, `_lo` and `_hi` extrema, not confidence intervals. Separate medians do not multiply or divide. The [original test](https://github.com/spolu/tokamak/commit/d72804492c7fd9b5c62dfe842e6e865df2e26d21) requires positive paired median reductions and more than eight wins for `pressure` against each of `gain` and `legacy`, on both +2 µs phase and edited density MSE.

## Numerical and spatial alternatives

[resolution.csv](resolution.csv) compares 12 and 24 y positions with the same x,z averaging. For `pure12` and `pure24`, translate the real native 24-point density separately at each x,z using **only** the measured native E drift. Apply one or two steps of displacement in one operation, keeping both velocity and shape fixed. Then average the transported field into patches and form its analytic signal. This null retains subpatch velocity variation and high-mode loss. It does not simulate time integration, physical decorrelation or solver truncation. An additional exact mode-3 translation on the resolved grid checks the sign and Nyquist convention. [stencils.csv](stencils.csv) holds the target fixed and changes how the origin gradients are calculated.

The [offset study](OFFSETS.md) compares 18 later validation origins after reserving the first to fix the frozen per-run electron drift. It uses all 64 network edits, all at later times. The three pressure-free models add a constant displacement per simulation-independent spatial group to the measured E drift. Fit the group offsets by maximizing the pilot modal alignment, scanning one 12-patch interval at spacing 1/60 of a patch and refining grid-local peaks. Offset tables report `skill` relative to no rotation for the named **row**, but `gain` and `wins` compare **the current half-electron rule against that row**. The spatial offsets have 144 fitted parameters versus one rounded physical coefficient. In [radial.csv](radial.csv), `projection` is the least-squares projection of E + ½ Sₑ onto E, not an independently fitted phase multiplier. Signed cosines use all positions in a region before the median. [Alignment](alignment.csv) does not identify a causal species.

## Verification and reproduction

An independent implementation reassembled profiles from summed native moments, a separate electric-field stencil and the opposite order of averaging and conversion. It checked the 304 sets of origin profiles within 5.33 × 10⁻¹⁵ patch units and reproduced 9,120 loss sums with real interpolation weights and differences of angles within 1.80 × 10⁻¹⁴ relative. An independent one-dimensional search with unfolded positive and negative modes reproduced α = 0.49830454 within 10⁻⁹. Cached interventions agreed with direct replay to 2.60 × 10⁻⁷ standardized RMS. [Checks](verification.json) · [Decision](summary.json).

Use the [E1 environment](../../../../e1/README.md) and the original private E10-C8-P evidence, including the pinned pilot, validation and intervention manifests, plus [value basis](../values/METHOD.md) and [model checkpoint](../PLAN.md). `D` is a fresh sibling of the private `phase` and `values` directories. No provider calls. The numerical summaries do not require new simulation data. Keep all intermediate arrays private.

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
py=e1/.venv/bin/python
mkdir "$D"
for group in pilot heads; do
  "$py" -B -m e10.c8_drift "$ROOT" "$WEIGHTS" "$D" --group "$group" --device mps
done
"$py" -B -m e10.c8_drift_fit "$ROOT" "$D"
"$py" -B -m e10.c8_drift_score "$ROOT" "$WEIGHTS" "$D"
"$py" -B -m e10.c8_drift_score "$ROOT" "$WEIGHTS" "$D" --edit --device mps
"$py" -B -m e10.c8_drift_offset "$ROOT" "$WEIGHTS" "$D" --device mps
"$py" -B -m e10.c8_drift_report "$D" "$D/aggregate"
"$py" -B -m e10.c8_drift_check "$ROOT" "$D" "$D/aggregate"
```

Public-only checks:

```sh
PYTHONPATH=e1:. OMP_NUM_THREADS=2 e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml e10/test_c8_drift.py
(cd e1 && uv run --locked --with matplotlib==3.11.2 python -B ../results/E10/c8/diamagnetic/plot.py)
```

[Profiles](../../../../e10/c8_drift.py) · [Fit](../../../../e10/c8_drift_fit.py) · [Scoring](../../../../e10/c8_drift_score.py) · [Offsets](../../../../e10/c8_drift_offset.py) · [Tables](../../../../e10/c8_drift_report.py) · [Independent check](../../../../e10/c8_drift_check.py).
