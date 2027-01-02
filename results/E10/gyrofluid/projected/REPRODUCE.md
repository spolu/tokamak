# E10 · Reproduce the projected connection test

[Result](README.md) · [Plan](PLAN.md) · [Origin checks](START.md) · [Scoring](SCORING.md) · [Shape accounting](SHAPE.md) · [Code](../../../../e1/gyrofluid/projected)

## Public checks

Use the E1 environment with Python 3.12, C++17 and Matplotlib 3.11.2. Run from this revision’s root in Bash. No cloud access or native plasma data needed for these checks.

```sh
export PYTHONPATH="$PWD/e1:$PWD"
p=results/E10/gyrofluid/projected
python -m pytest -q -p no:cacheprovider e1/tests/test_{projected,slope,drift,flux,node,twist,buffer,inner}*.py
figures=$(mktemp -d)
python "$p/plot.py" "$p" "$figures"
for png in "$p"/*.png; do cmp "$png" "$figures/${png##*/}"; done
```

[Figures](plot.py) read aggregate CSVs only. Matching bytes require matching fonts and versions. Raw packets, model states, stage ledgers, profiles, operational receipts and logs stay private.

## Provenance

- [Plan](PLAN.md) `f98cd235d4afacc295f522004beba6f6cd3b7e1b`. [Executed revision](https://github.com/spolu/tokamak/tree/92f6253e1d812a797c9d54ce686905beff8c485f/e1/gyrofluid/projected) `92f6253e1d812a797c9d54ce686905beff8c485f`. [Scoring](SCORING.md) fixed before dispatch, SHA256 `dcb85666c74f07d01744bd76ffac4fac9b667491bf88d269bfb2376c616bb3af`. [Secondary shape allocation](SHAPE.md) specified during integration before inspecting endpoint values, `a7af02b9ee61701346a441c881c24013a1685405179ded0c5dea10575010d3af`.
- GCC 13, FFTW, eight CPU lanes, [flags](../../../../e1/gyrofluid/atlas/run.py). Local Clang and Linux GCC preflights passed. Program SHA256 `6addf7e589418ba51b9b8cd1d51d749ef34dfc4e0381cff4618b6e3efc3dbed0` over concatenated program file digests sorted by path, excluding input and geometry. Binary SHA256 `a2abd4a7080eb367a928fc26c7c518b1b1072d66e55c3046ca158cd7493e388c`.
- [Inputs](../../../../e1/gyrofluid/projected/panel.py) follow the [slope](../slope/REPRODUCE.md) and [twist](../twist/REPRODUCE.md) controls. Use the original measured radial-slope contrast and original cold and signed packets. The radial contrast preserves charge and nonzero binormal modes but changes some zonal coefficients. It is not the rejected full native restart. Do not mix the replay clocks with those of the long archive. The [run list](../../../../e1/gyrofluid/projected/run.py) and [executable](../../../../e1/gyrofluid/projected/evolve.cpp) distinguish the single measured interval from the two compact probe intervals.
- Only the electrostatic end map differs between N and P. The pre-connection solver projects ion minus electron density onto Q1 tests, inverts the parallel mass matrix and solves perpendicular planes. The [new callback](../../../../e1/gyrofluid/spatial/poisson.hpp) overwrites the four lower corner values in each receiving cell **before** interpolating to Gauss sites. The [P stencil](../../../../e1/gyrofluid/projected/overlap.hpp) applies to both the instantaneous field and the field derivative, not to the plasma connection. All [earlier slope edits](../slope/PLAN.md) are disabled.

## Authenticated evidence

For authorized local copies only. Use this report revision with assertions enabled. Set `PRIVATE` to the verified input root. Set `PRIOR`, `INNER`, `BUFFER`, `NODE`, `FLUX`, `DRIFT`, `SLOPE`, `TWIST` and `JOB` to the original positive, inner, buffered, shared-node, face, drift, slope, twist and current job directories. Each contains the original plans, input and output archives, authenticated receipts and extracted outputs. Use a fresh `WORK` outside the repository. This does not run the solver.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -m 700 "$WORK"
python -m gyrofluid.projected.reduce "$PRIVATE" "$PRIOR" "$INNER" "$BUFFER" "$NODE" "$FLUX" "$DRIFT" "$SLOPE" "$TWIST" "$JOB" "$WORK/main"
python -m gyrofluid.projected.early "$PRIVATE" "$JOB" "$WORK/main" "$WORK/extra"
for file in "$p"/*.csv; do
  name=${file##*/}
  if test -f "$WORK/main/$name"; then cmp "$file" "$WORK/main/$name"
  else cmp "$file" "$WORK/extra/$name"; fi
done
```

The [reducer](../../../../e1/gyrofluid/projected/reduce.py) authenticates the roster, source digest, inputs, output bytes and clocks; it verifies every saved field from the corresponding charge by physical-space plane solves and modal projection. The original signed controls use the archived N map, not the historical cell-centered C map. For each probe at each amplitude, compare the response of the two signs to **its own** initial odd wave. `factor` is the denominator of the seed size, not a velocity factor.

## Binary layout

The four measured lanes retain the original [slope ledger](../slope/REPRODUCE.md). They add two complex128 little-endian arrays:

- `polynomial.f64`, dimensions (11, 2, 16, 8, 60): time bin, radial cell, parallel cell, tensor coefficient, term. Native order 1, x, y, z, xy, xz, yz, xyz. Columns 0–58 add to 59, a direct RHS sample. Column 58 is zero. These are complex k11 density coefficients, not velocity moments.
- `coupling.f64`, dimensions (11, 16, 2, 8, 2, 8): bin, parallel cell, output channel and coefficient, input channel and coefficient. Channel 0 common, 1 opposite. Sum over the input indices to recover the mean binormal advection columns 25 + 49, not an additional transport term.

Both arrays store the initial normalized derivative in bin 0. Bins 1–10 store accepted increments with SSPRK3 RHS weights 1/6, 1/6, 2/3 and the physical interval in solver time already included. The [reference](../../../../e1/gyrofluid/projected/reference.py) checks all modes, the original ledger, response matrix and unaccepted tail. The compact cold and sign runs retain post-origin charge and potential and quarter-interval electron means instead of full endpoint states. No k11 budget from a signed probe enters the measured comparison.

## Table guide

- [Runs](runs.csv), [inner](intervention.csv) and [outer](parent.csv) actions, [measured saves](trace.csv) and [probe saves](probe_trace.csv), [field checks](probe_checks.csv), [stage checks](balance.csv), [integrated closure](closure.csv). `arm` identifies the start; `scheme` identifies the field rule. `sub` counts steps **per interval**. Blank means not applicable or unresolved, never an imputed zero. [Profile errors](errors.csv) cover 34 interior radii on all eight measured saves. Those single-clock covariances are not turbulent transport averages.
- [Scores](scores.csv), [modes](modes.csv), [waves](waves.csv), [full spectra](spectrum.csv), [contrasts](contrasts.csv), [decisions](decisions.csv). See [definitions](SCORING.md) and [code](../../../../e1/gyrofluid/projected/score.py). [Probe gains](probes.csv), [quarter snapshots](quarters.csv) and [guard](guard.csv) concern the artificial k4 odd response, not spontaneous onset. [Probe code](../../../../e1/gyrofluid/projected/probe.py).
- [History](history.csv), [endpoint geometry](radial.csv), [radial traces](faces.csv), [facing fractions](shape.csv), [allocations](allocations.csv) and [bin detail](bins.csv). The [ratio identity](SHAPE.md) is a signed accounting convention, not a division into causal shares.
- [Terms](terms.csv), [groups](processes.csv), [input columns](coupling.csv), [cross links](links.csv), [differences](changes.csv). [Budget code](../../../../e1/gyrofluid/projected/budget.py) projects onto the kinetic increment, model endpoint or N endpoint error. P−N uses the difference of the integrated actions; its `final` direction is P’s endpoint. `size` uses the kinetic increment norm. `total` is a check, never another contribution.
- [Field magnitudes and overlaps](fields.csv), [charge](charge.csv), [linear error split](split.csv). The [field analysis](../../../../e1/gyrofluid/projected/field.py) reports k11 except for the y-averaged velocity, normalized by sound speed. Potentials in volts, density in units of 2 × 10¹⁹ m⁻³, rates per µs. `native_charge` uses the full field solve and observed charge; `native_upper` replaces only the receiving end of the observed potential. Neither enters an integration. Ignore ratios of unresolved numerical residuals, notably N’s potential jumps.
- **Post hoc** [initial electric substitutions](instant.csv), [early terms](early.csv), [progress](progress.csv), [exchange](exchange.csv), [joint budget](joint.csv), [crosses](crosses.csv), [first-face lifts](lift.csv), [instantaneous penalty](penalty.csv), [speed terms](speed.csv), [dissipation](dissipation.csv). [Second reduction](../../../../e1/gyrofluid/projected/early.py) requires all four measured endpoints eligible. [Early convention](BINS.md) · [Exchange](EXCHANGE.md) · [Sign](SIGN.md) · [Speed split](PENALTY.md). Tick 0 of the early tables is per µs; later ticks are increments relative to each bin’s start. The joint table’s `cross`, `other_mean`, `penalty_x01`, `penalty_x12` and `drive_xy` subdivide or combine other rows. Do not double count. In the speed table `uniform_electric` tests only the mean-jump term at fixed state. In the dissipation table all modes use the same total denominator.

## Verification

- 20 terminal successes, 50,000 accepted SSPRK3 steps and 150,000 stage evaluations. No pending measured stages, refusals, timeouts, retries or missing clocks. All 56 saves passed both cumulative screens. No inner repairs in 57,600,000 joint-species stage cells. Minimum saved Gauss temperature above 3.07 eV. Outer limiting began at 8.075–8.076 µs in the measured interval. No pressure exchange.
- Heating within 1.2 × 10⁻¹³ MW of 1 MW **per species**. Maximum particle residual 1.81 × 10⁻¹³. Maximum absolute raw energy discrepancy 9.40 × 10⁻⁶, nonreciprocal field work 1.02 × 10⁻⁵, compensated discrepancy 2.24 × 10⁻⁶, in initial-energy units. Scaled stage work discrepancy below 5.55 × 10⁻¹⁵. Small compensated error does not imply reciprocity or accurate local thermodynamics.
- Maximum relative closure discrepancy below 4.31 × 10⁻¹² for every measured ring and required coefficient group. Maximum absolute origin error 4.45 × 10⁻¹⁴ for the original rates and 1.20 × 10⁻¹⁴ for the response matrix. Both N controls replicated archived whole, slope and joint gains within 3.61 × 10⁻¹² relative. Timestep gain discrepancy below .021%; whole-wave cosines above .9999998, joint above .9999994. Both maps passed the k4 sensitivities at frame 2, gain discrepancies below .0013%, cosines above .99999999, odd-mode shares above .9999999997 and even/odd RMS below .000048. All three archived k4 gains replicated.
- Independent trigonometric sums: 2,316 comparisons over four measured endpoints, twelve signed responses and 480 term records. Largest absolute gain difference 2.35 × 10⁻⁹ and projection difference 7.38 × 10⁻¹⁴. Further checks: 2,264 shape and coupling comparisons, 408 field and rate comparisons and 9,424 post hoc comparisons including independent Fourier convolution. The direct and modal gradients gave a 6.06 × 10⁻⁷ cosine difference on N’s tiny initial drive (1.81 × 10⁻¹¹/µs); the underlying vectors agreed within 3.2 × 10⁻¹⁶/µs RMS. We checked the cancellation before normalization. No decision uses that cosine.
- Two independent executions of each reduction and a fresh public-source execution reproduced 33 primary and 10 secondary tables byte for byte. We withhold the raw profile table and publish 42 aggregate tables. All four PNGs reproduced. 449 extended tests and 171 focused tests passed. No raw fields or cloud metadata in Git.
- Authenticated off-host archive before removal. Independent receipts confirmed retirement of both instances, IP addresses, dedicated volumes, security groups and temporary guardian access. No running work.
