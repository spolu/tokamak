# E10 · Reproduce the drift comparison

[Result](README.md) · [Mechanism](MECHANISM.md) · [Source](../../../../e1/gyrofluid/drift) · [Frozen tests](PLAN.md)

## Public checks

Use the E1 environment with Python 3.12, C++17 and Matplotlib 3.11.2. From the repository root in Bash:

```sh
export PYTHONPATH="$PWD/e1:$PWD"
p=results/E10/gyrofluid/drift
python -m pytest -q -p no:cacheprovider e1/tests/test_{drift,flux,node,twist,buffer,inner}*.py
figures=$(mktemp -d)
python "$p/plot.py" "$p" "$figures"
for name in growth response stencil; do cmp "$p/$name.png" "$figures/$name.png"; done
```

[Figures](plot.py) use aggregate CSVs only. Byte-identical rendering requires the same versions and fonts. The solver and aggregate analysis are public. Raw moment packets, field arrays, trial logs, populated profiles and operational manifests remain private.

## Timing and provenance

- Plan `e7568dcd47d7f7c26422f651b0c8132c21f8a447`. Executed revision `925f33c0e45496744f350fb594a15ed8b667e55f`. The [eight zero-step checks](START.md) preceded integration.
- Program SHA256 `c6e51a8c8681da2a31f13f3ef267e4e76814510a8f52b44f5fd3a8cc7668695e` over concatenated program file digests in path order, excluding input and geometry. Worker binary `776b90a3164053997a800b08cc005bc0e00254179ba61b523187ac56532ca510`.
- [Scoring supplement](SCORING.md) fixed before dispatch, SHA256 `09031af88128082f137a09025cf70c78ad4f25bcd81fa812017201c2c84f82d2`. [Secondary stencil tests](FIELD.md) specified during integration before reading endpoint measurements, `5cc5e342ff26d09c68232ee747656babfff841ddec0a4e56aa840c5409c48b02`. [Charge split](CHARGE.md) added **after** inspecting these tests, `c4e5c6bab3e853059c6191fb2b481d1c03c159a5dc0355dfceb4639d5a080909`. Neither supplement changed the primary decision rules.
- [Input authentication](../../../../e1/gyrofluid/drift/panel.py) follows the [prior flux archives](../flux/REPRODUCE.md) back to the original measured radial-slope start. Only the same three files went to the solver: initial packet, geometry and original schedule. Native 8.001235935→10.001198973 µs. No intervening kinetic samples.
- [Worker](../../../../e1/gyrofluid/drift/run.py) with GCC 13 and FFTW, [flags](../../../../e1/gyrofluid/atlas/run.py). One CPU panel, eight lanes. [Edits](../../../../e1/gyrofluid/drift/mean.hpp) affect both species’ central advection, not the explicit jump speed or field solve. [DG assembly](../../../../e1/gyrofluid/spatial/dg.hpp) uses edited y volume and face fluxes and edits the second radial face before either lift or kinetic energy debit. Calculations use the moving state. A change to the numerical solution can still change its later dissipation.

## Authenticated evidence

For authorized local copies only. Use the report revision and the same environment, with assertions on. Set `PRIVATE` to the verified input root, `PRIOR`, `INNER`, `BUFFER`, `NODE`, `FLUX` and `JOB` to the original positive, inner, buffered, shared-node, face and current verified job directories. Each contains the original plans, input and output archives, authenticated receipts and extracted outputs. Use a fresh `WORK` outside the repository. No evolution occurs here.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -m 700 "$WORK"
python -m gyrofluid.drift.reduce "$PRIVATE" "$PRIOR" "$INNER" "$BUFFER" "$NODE" "$FLUX" "$JOB" "$WORK/main"
python -m gyrofluid.drift.field "$PRIVATE" "$JOB" "$WORK/main" "$WORK/field"
for table in "$p"/*.csv; do
  file=${table##*/}
  if test -f "$WORK/main/$file"; then
    cmp "$table" "$WORK/main/$file"
  else
    cmp "$table" "$WORK/field/$file"
  fi
done
```

[Primary reduction](../../../../e1/gyrofluid/drift/reduce.py) verifies the panel, original inputs, both N comparisons, reference clocks, field solves, state layout, full and active screens, work and stage ledgers. [Phase rules](../../../../e1/gyrofluid/drift/phase.py) keep numeric values separate from eligibility. [Static analysis](../../../../e1/gyrofluid/drift/field.py) uses the primary N scores and both native snapshots. [Charge analysis](../../../../e1/gyrofluid/drift/charge.py) uses a separate radial chain after averaging the charge load over periodic y. This is possible because the geometry is independent of y and the end shift preserves that mean.

### Table guide

- [Runs](runs.csv), [traces](trace.csv), [inner](intervention.csv) and [outer](parent.csv) actions, [checks](balance.csv). `scheme` is the [arm](PLAN.md), `sub` the number of SSPRK3 steps. No declined, stopped or timed-out trials. `1` means yes and `0` no; blanks mean unavailable or inapplicable.
- [Scores](scores.csv), [decisions](decisions.csv) and [responses](responses.csv). `x0_share` uses the full grid’s k11 power; `x0_pair_share` uses x0 and x1 only. `c` and `d` are common and opposite electron density vectors, not velocities. `old` compares to the archived N at the same timestep. `primary` is the three-part cell, common-error and pair-error test. `positive` checks only which cell wins. `radial` and `wave` are the two inherited gates.
- [All modes](spectrum.csv), [wave summaries](waves.csv) and [profile errors](errors.csv). Amplitudes use one-sided RMS in units of 2 × 10¹⁹ m⁻³. No time, location or phase adjustment. All 34 interior radii supported at each save. Single-time midplane covariances are not transport averages.
- [Density contributions](terms.csv) follow the [51-column ledger](../flux/REPRODUCE.md). For R/T the second-face `drive` includes its multiplier; `y,zonal` always uses the edited velocity. [Channels](channels.csv) project the integrals onto kinetic increments in c and d. `fluid_c` uses the final modeled c. `common_bias` fixes the final modeled d; include `seed_bias` once. Rows 0–49 add to 50. Rows 51–54 subdivide row 25; **do not add them again**. [History](history.csv) reconstructs the modeled wave from ten equal subdivisions and the initial state. Only the endpoints have kinetic observations.
- The additional restricted `flow.f64` array is little-endian binary64 with shape (11, 2, 16, 24, 4), ordered bin, x, z, y, term. Slice 0 is the first derivative in normalized time, then ten accepted changes. Order: shared even, shared odd, differential even, differential odd. Each bin uses RHS weights 1/6, 1/6, 2/3 and the normalized step length. [Checks and projections](../../../../e1/gyrofluid/drift/transport.py) compare the four parts with the separate surface lift and the [analytical Fourier symbol](../../../../e1/gyrofluid/drift/operator.py).
- [Mean velocities](velocity.csv) from the potential, before intervention, in sound-speed units. [Static stencil](stencil.csv) uses the original N operator on all states. `swap_velocity` means native mean velocity acting on modeled density. `swap_density` reverses their roles. [Slopes](slopes.csv) compare the y coefficient with the cell mean; `odd_re,odd_im` are the complex projection of that coefficient onto the mean wave divided by mean-wave power. [Swaps](swaps.csv) distinguish even and odd density replacements; rates per µs.
- [Charge](charge.csv) compares evolved charge, native charge in the fluid solve, and the native potential on the common chart. [Sources](sources.csv) contains overlapping groups. `inner` = x0–1, `outer` = x2–35. `remove_rel` is the error after replacing the named charge subset, `keep_rel` retains only that subset’s charge error plus the fixed operator discrepancy. `projection` is signed and divided by total error power. Sum only disjoint source rows and add `fixed_projection` once. None of the static substitutions are forecasts.

## Checks

- 16/16 attempts completed, all 24,000 steps accepted, 72,000 stage evaluations. The full and active physical screens passed. Zero inner repairs in 27,648,000 joint-species stage cells. Outer limiter first acted at 8.075/8.076 µs, no pressure exchange. Minimum saved Gauss temperature above 3.07 eV.
- Independent real-space field reconstruction at all 32 saves. Both N gains within 1.8 × 10⁻¹² relative of archived N. Whole, common and opposite cosines against archived N equal one to roundoff. Across arms, changing timestep moved gain by ≤0.237% of fine, *q* by ≤0.000905, and gave full k11 cosines ≥0.9999946.
- Heating within 3.2 × 10⁻¹⁴ MW of 1 MW per species. Particle residual ≤8.08 × 10⁻¹⁴. Maximum raw energy discrepancy 9.40 × 10⁻⁶; maximum absolute nonreciprocal field work 1.02 × 10⁻⁵. Subtracting the independently integrated nonreciprocal work left ≤2.24 × 10⁻⁶. Per-stage work identity error below 7.30 × 10⁻¹⁵, scaled by one plus the absolute terms. This does not establish local kinetic accuracy.
- Complex k11 budget residual below 8.58 × 10⁻¹¹ relative in both cells. Mean-rate split vs direct lift below 3.68 × 10⁻¹⁴ scaled. Independent direct trigonometric sums checked 4,752 values including 816 channel records. Maximum *q* difference 1.57 × 10⁻¹⁵, gain difference 2.28 × 10⁻¹³ and projection difference 4.53 × 10⁻¹⁴.
- A separate surface calculation checked 3,424 static, split and history values. Maximum absolute difference 3.87 × 10⁻⁹ in the odd/even norm ratio. The radial chain and sums of all source pieces matched full-field velocities within 4.84 × 10⁻¹⁶ in sound-speed units. Independent full-plane projections and polynomial swaps checked another 2,820 values within 6.67 × 10⁻¹².
- The first post hoc source split failed its sum check: a slice selected a parallel cell instead of a polynomial coefficient. Fixed that analysis index, added a regression test, and checked all 348 source rows against separate full-plane solves. No solver, primary score or previously computed swap table changed.
- Repeated private reductions and fresh public-source reproduction matched all 20 public CSVs and the private profile table byte for byte. All three PNGs reproduced identically. 389 regression tests passed, including 111 focused tests. The initial sparse checkout lacked the tracked E2 manifest; restoring the tracked fixtures resolved the ten corresponding preflight failures without changing the tests.
