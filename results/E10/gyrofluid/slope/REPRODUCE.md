# E10 · Reproduce the density-slope analysis

[Result](README.md) · [Mechanism](MECHANISM.md) · [Connection](CONNECTION.md) · [Source](../../../../e1/gyrofluid/slope)

## Public checks

Use the E1 environment, Python 3.12, C++17 and Matplotlib 3.11.2. Run from this revision’s root in Bash. No cloud access or kinetic data needed for these checks.

```sh
export PYTHONPATH="$PWD/e1:$PWD"
p=results/E10/gyrofluid/slope
python -m pytest -q -p no:cacheprovider e1/tests/test_{slope,drift,flux,node,twist,buffer,inner}*.py
figures=$(mktemp -d)
python "$p/plot.py" "$p" "$figures"
for name in radial panel rates connection; do cmp "$p/$name.png" "$figures/$name.png"; done
```

[Figures](plot.py) use aggregate CSVs only. Exact bytes require matching fonts and versions. Raw diagnostic packets, model states, stage ledgers, individual profiles, operational receipts and logs stay private.

## Timing and provenance

- [Plan](PLAN.md) commit `20f113c573baca83be98627da5e614570083c688`. [Origin checks](START.md) and executed code `a60257c509a0bf01c7fd81a0572df9c5e9a15970`. GCC 13, FFTW, eight CPU lanes, [flags](../../../../e1/gyrofluid/atlas/run.py). Local Clang and Linux GCC preflights passed. Program SHA256 `4de911df20e0d2f0480cf014feb40817346a9e5238c98f20fe9ef26f340e31ed` over concatenated program file digests sorted by path, excluding input and geometry. Binary SHA256 `f0d47104b6648d66d2aa9c13e7d9445f72b0277cac2d3898c61b96178023832b`.
- [Scoring](SCORING.md) fixed before dispatch, SHA256 `9ee029352de2b6b2862d4d29d876cb58adeaa709f5e2dbcbe5ccbf400c667638`. [Jump diagnostic](JUMP.md) specified during integration before reading new endpoint measurements, `10a4ead238abbe86d166713b5ebd6fbd198235d15e7ae7452d5f697625621f35`. [Component and connection questions](ORIGIN.md) and [trace checks](TRACE.md) followed inspection and are **post hoc**, not additional gates.
- [Original input authentication](../../../../e1/gyrofluid/slope/panel.py) follows earlier [drift evidence](../drift/REPRODUCE.md) back to the measured radial-slope start. Only three solver inputs: initial packet, geometry and original clock schedule. From frame 4 to 5 use the verified upstream replay clocks, not rounded times or the separate long archive. The matched contrast preserves the nonzero y modes and charge; it is not the previously rejected full native restart.
- [Run list](../../../../e1/gyrofluid/slope/run.py): `NADIOVXYZ`, each at 2,000 then 1,000 steps. No extra integrations. Same four moments per species, shared-node potential at every stage, connection, power, losses, pressure treatment and original characteristic-speed formula. The [DG callback](../../../../e1/gyrofluid/spatial/dg.hpp) runs after local rates and before charge-rate inversion. [Odd transfer](../../../../e1/gyrofluid/slope/odd.hpp) changes the two electron density rates by opposite amounts and adds the sampled work compensation to their energy rates. This preserves particles, not nodal charge. The potential responds to the new charge in subsequent stages.

## Authenticated evidence

For authorized local copies only. Use this report revision with assertions on. Set `PRIVATE` to the verified input root. Set `PRIOR`, `INNER`, `BUFFER`, `NODE`, `FLUX`, `DRIFT` and `JOB` to the original positive, inner, buffered, shared-node, face, drift and current job directories. Each contains the original plans, input and output archives, authenticated receipts and extracted outputs. Use a fresh `WORK` outside the repository. These commands do not run the solver.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -m 700 "$WORK"
python -m gyrofluid.slope.reduce "$PRIVATE" "$PRIOR" "$INNER" "$BUFFER" "$NODE" "$FLUX" "$DRIFT" "$JOB" "$WORK/main"
python -m gyrofluid.slope.jump "$PRIVATE" "$JOB" "$WORK/main" "$WORK/jump"
python -m gyrofluid.slope.resolve "$PRIVATE" "$JOB" "$WORK/main" "$WORK/resolve"
for file in "$p"/*.csv; do
  name=${file##*/}
  if test -f "$WORK/main/$name"; then cmp "$file" "$WORK/main/$name"
  elif test -f "$WORK/jump/$name"; then cmp "$file" "$WORK/jump/$name"
  else cmp "$file" "$WORK/resolve/$name"; fi
done
```

The [primary analysis](../../../../e1/gyrofluid/slope/reduce.py) verifies the exact roster, program, three inputs, all output bytes, archived controls, clocks, original and final fields, state layouts, cumulative screens and ledgers. Always run it first. [Jump analysis](../../../../e1/gyrofluid/slope/jump.py) and [trace analysis](../../../../e1/gyrofluid/slope/resolve.py) use the verified primary scores and recheck the archive. The latter requires all paired runs. Both private reductions and the fresh public-source reduction reproduced all 27 tables byte for byte. We publish 26 and withhold the profiles.

## Reading the evidence

- [Runs](runs.csv), [traces](trace.csv), [inner](intervention.csv) and [outer](parent.csv) actions, [checks](balance.csv). `scheme` is the [arm](PLAN.md); `sub` counts steps over the same physical interval. `1` means yes and `0` no; blank means unavailable or inapplicable. [Whole waves](waves.csv), [spectra](spectrum.csv), [profile errors](errors.csv). All six metrics covered 34 interior radial locations at every save. Single-clock covariances are not turbulent transport averages.
- [Scores](scores.csv), [decisions](decisions.csv), [components](components.csv), [responses](response.csv). `mean` is the whole k11 wave of the cell means, `slope` the paired y, xy, yz and xyz vector, `y` its pure y component. Density in units of 2 × 10¹⁹ m⁻³. `mean_x0_share` uses the full grid; `mean_q` is the cosine between common and opposite means. `old` compares with the archived N at the same timestep. `primary` is the three-part recovery test; `material` and `dominant` concern movement, not improvement. See [score code](../../../../e1/gyrofluid/slope/score.py).
- [Terms](terms.csv), [groups](processes.csv), [history](history.csv). Restricted `slope.f64`: little-endian binary64, shape (11, 2, 16, 5, 60, 2) ordered time bin, x, z, test, term, real/imaginary. Test 0 is the cell mean; 1–4 are half-differences at fixed x,z Gauss-node labels 0,1,4,5 paired with 2,3,6,7. Slice 0 is the first derivative in solver time. Slices 1–10 are integrated increments with accepted RHS weights 1/6, 1/6, 2/3. No intermediate kinetic observations. [Term indices](../../../../e1/gyrofluid/slope/ledger.py): 0–47 follow the [flux layout](../flux/REPRODUCE.md), with binormal faces separate from y volume (48–55). Then loss, source, added transfer, independent total. **0–58 add to 59**. Reserved correction terms stay zero. `origin_rms_us` converts to per µs. [Projection code](../../../../e1/gyrofluid/slope/effects.py) uses the final model minus native error or the native increment as specified; add `seed_error_re` once to close the error projection.
- [Stencil](stencil.csv), [jumps](jumps.csv), [crosses](crosses.csv), [identities](identity.csv). `average=0` keeps all four x,z lines, `1` averages over those nodes. The first `common_rel` is the common **mean** advection-rate error, not the common slope rate. [Replacements](replacements.csv) concern the **slope** rate. [Radial](radial.csv), [faces](faces.csv), [channels](channels.csv) and [projected](projected.csv) distinguish cellwise polynomials from the numerical flux. `total` in the last table is a check, not an extra contribution.
- [Mapping](mapping.csv) and [seams](seams.csv) use [independent overlap quadrature](../../../../e1/gyrofluid/slope/connection.py). `packet` holds the measured field elsewhere, `charge` solves the entire field from measured charge first. `lower_rel` compares the nonzonal lower trace across all y modes; `lower_k11_rel` isolates k11. `raw_max` includes all y faces, `wrap_max` only the periodic join. Potential in V, velocity in sound-speed units, drive in normalized density × velocity; `drive_rms_us` measures the resulting odd rate per µs.

## Audit

- 18/18 terminal successes; 27,000 accepted SSPRK3 steps and 81,000 stage evaluations. No pending stages, refusal, retry or timeout. All 36 saves passed full and active screens. Minimum saved Gauss temperature above 3.07 eV. No x0 intervention in 31,104,000 joint-species stage cells. Outer limiting began at 8.075–8.076 µs; no pressure exchange. Later coupling to the outer region is possible.
- Heating within 3.2 × 10⁻¹⁴ MW of 1 MW **per species**. Maximum relative particle residual 8.91 × 10⁻¹⁴, raw energy discrepancy 9.40 × 10⁻⁶, nonreciprocal field work 1.02 × 10⁻⁵, compensated discrepancy 2.24 × 10⁻⁶. The last three are in initial-energy units. Small compensated error does not make the field solver reciprocal. Scaled stage work and fixed-state mean-rate discrepancies below 6.81 × 10⁻¹⁵ and 1.11 × 10⁻¹⁶, respectively.
- All 58 original k11 terms at the origin agreed with a separate physical-space assembly to 6.67 × 10⁻¹⁴ absolute in solver units. Maximum relative closure discrepancy 7.45 × 10⁻¹³ for each ring’s mean and 3.71 × 10⁻¹² for slopes. Both replication controls matched all three archived gains within 1.8 × 10⁻¹² relative and cosines to roundoff. Timestep gain discrepancy ≤0.0224%; coarse/fine signed cosines above .9999997 for slopes and .9999998 for whole k11.
- Independent direct trigonometric sums: 5,148 comparisons over 18 endpoints and 1,080 term records. Largest gain difference 7.57 × 10⁻¹², projection difference 4.00 × 10⁻¹⁵. Separate checks: 4,068 component, response and history values; 1,382 jump and substitution values; 2,144 radial and channel values. A second overlap integral clipped the receiving cell to donor polygons and integrated triangles. Its 300 comparisons of projection and physical lifts agreed within 6.83 × 10⁻¹² absolute. 146 focused and 424 extended tests passed, including synthetic integer and fractional translations, reversed shear, zonal conservation, periodic continuity and missing controls.
- Both cloud roles retired after authenticated off-host storage. Independent checks confirmed removal of the instances, addresses, dedicated volumes, security groups and temporary guardian access. No running experiment.
