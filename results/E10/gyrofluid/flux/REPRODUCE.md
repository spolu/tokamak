# E10 · Reproduce the first NT interval

[Plan](PLAN.md) · [Starting state](START.md) · [Scoring](SCORING.md) · [Secondary checks](PAIR.md) · [Source](../../../../e1/gyrofluid/flux)

## Public artifacts

Use the repository's E1 environment with Python 3.12, C++17 and
Matplotlib 3.11.2. From the repository root:

```sh
export PYTHONPATH="$PWD/e1:$PWD"
p=results/E10/gyrofluid/flux
python -m pytest -q e1/tests/test_flux*.py e1/tests/test_node*.py \
  e1/tests/test_twist*.py e1/tests/test_inner*.py e1/tests/test_buffer*.py
figures=$(mktemp -d)
python "$p/plot.py" "$p" "$figures"
for name in contrast balance pair; do cmp "$p/$name.png" "$figures/$name.png"; done
```

[Plotting](plot.py) requires only the public tables. Identical PNGs require
the same font and rendering environment.

- [All runs](runs.csv), [traces](trace.csv), [inner](intervention.csv) and
  [outer](parent.csv) actions: cumulative full and hybrid screens, accepted
  clocks, energy including nonreciprocal field work, heating and number.
  No refused proposal or inner repair occurred; their optional tables are absent.
- [Scores](scores.csv), [decisions](decisions.csv) and [interactions](interactions.csv):
  one row per endpoint, per arm, and per contrast/step size, respectively.
  `sub` is steps in the interval. `scheme` is the [arm](PLAN.md).
  `old` means archived N at the same timestep. `x0_share` and `x1_share`
  divide by full-domain k11 power. `cosine` is signed. Phase is kinetic
  relative to model in degrees. No phase, time or position fit.
  A blank means unavailable or inapplicable. `1` is yes and `0` is no.
- [Waves](waves.csv) and [all 12 modes](spectrum.csv) include both clocks.
  Amplitudes are RMS in units of 2 × 10¹⁹ m⁻³. The [midplane errors](errors.csv)
  use 34 interior radii and each simulation's own potential, with signs at
  x12. These two snapshots are not a transport window.
- [Terms](terms.csv): initial log-amplitude and phase rates per µs, then
  real and imaginary projections of the integrated density change onto
  the final fluid wave and onto the kinetic **increment**. [Origin](origin.csv)
  checks all changed face terms in real space. [Effects](effects.csv)
  reports share changes and the decrease in paired squared error vs N.
- [Progress](progress.csv), [two-cell split](pair.csv) and [channel
  projections](channels.csv) use **only x0 and x1**. The first table uses
  ten equal subdivisions reconstructed from the accepted increments.
  The second separates endpoint and increment, with and without the fluid
  Jacobian. `kinetic_c_model_d` holds the modeled opposite part and inserts
  the kinetic common part. The third compares four time partitions, both
  endpoint accounting conventions and channel projections. Its fluid
  direction is the **increment**, unlike the final-state direction in
  the primary term table. Add seed values once, on the total row only.

## Implementation and records

Plan `0b3dc1ba2c66595286412062ec2c2b36f1a76d86`, executed solver
`13393b04ec162a3def85e3e0525ae0b4d89c247b`. Program digest
`9a5ecb1eba1521b211c74df060c9f0c324da99e4c101a8b3b7f6c55e3790a373`,
worker binary `471b8a21df9892a5caf168eebf673add398f70857f2b73f1ba0a8bc2d4ac6067`.
The [scoring supplement](SCORING.md) was fixed during setup before
integration, SHA256 `5f23bab9e1c63d500ef392f6d64cae52f98600fcac6db4a7065f885d3a2e7af6`.
The two-cell decomposition and endpoint swaps followed the primary results.

The [worker](../../../../e1/gyrofluid/flux/run.py) compiled one C++17
binary with GCC 13 and FFTW, [flags](../../../../e1/gyrofluid/atlas/run.py),
then ran up to eight CPU lanes. The [driver](../../../../e1/gyrofluid/flux/evolve.cpp)
uses the original 13-clock file but takes only the first interval.
The [kernel](../../../../e1/gyrofluid/spatial/dg.hpp) applies one conservative
transfer and its paired electric work. At each stage the [observer](../../../../e1/gyrofluid/flux/budget.hpp)
independently reconstructs the electron density flux using the full DG lifts.
It divides at each receiving node by its own Jacobian before averaging.
The x and z volume terms therefore need not vanish. The y volume terms
cancel. The source is uniform in y; the inner magnetic loss is not.

Private `budget.f64` has shape (11, 2, 16, 24, 51), little-endian binary64.
Slice 0 is the instantaneous derivative in normalized time. Slices 1–10
are accepted changes, including the timestep and SSPRK3 RHS weights.
Columns 0–47 are six groups in order: x volume, first face, second face,
y faces, z volume and z faces. Each contains fluctuating drift times
mean density, mean drift times density, fluctuation product, streaming,
magnetic, penalty, added drive and other product corrections. Average
over y at fixed nodal index. Columns 48–50 are loss, source and the
separately sampled full RHS. Never add the last column to the terms.
See [column definitions](../../../../e1/gyrofluid/flux/budget.py).

## Authenticated private reduction

For authorized copies only. Use the report revision with assertions on
and a fresh work directory outside the repository. `PRIVATE` contains the
verified E0 pilot exports and original startup replay. `PRIOR`, `INNER`,
`BUFFER`, `NODE` and `JOB` identify the verified positive, inner,
buffer, shared-node and current job archives, with their original plans,
receipts and extracted members. See [prior provenance](../node/REPRODUCE.md).
These commands do not run the solver.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -m 700 "$WORK"
python -m gyrofluid.flux.reduce "$PRIVATE" "$PRIOR" "$INNER" "$BUFFER" "$NODE" "$JOB" "$WORK/main"
python -m gyrofluid.flux.pair "$PRIVATE" "$JOB" "$WORK/main" "$WORK/pair"
for table in "$p"/*.csv; do
  file=${table##*/}
  if test -f "$WORK/main/$file"; then
    cmp "$table" "$WORK/main/$file"
  else
    cmp "$table" "$WORK/pair/$file"
  fi
done
```

Keep full states, spatial arrays, profiles, native packets, job manifests
and witness logs private. [Reduction](../../../../e1/gyrofluid/flux/reduce.py)
authenticates the original inputs and every output. It verifies all
32 full-state snapshots against independent potential solves from charge,
checks the two archived N controls, the complete trace and vertex counts,
all accepted stage ledgers, file layouts and clocks. The [face checker](../../../../e1/gyrofluid/flux/origin.py)
uses modal derivatives and a separate real-space surface construction.
[Pair analysis](../../../../e1/gyrofluid/flux/pair.py) requires all 16
eligible trajectories and matches the primary pair error before splitting.

## Verification results

- All 24,000 steps accepted. Zero retries, time caps or declined updates.
  Both N controls replicated archived gain to within 3.4 × 10⁻¹² relative,
  with signed cosine one to roundoff. Across arms, changing timestep moved
  gain by at most 0.022% of fine and gave k11 cosines above 0.9999998.
- All full and active screens passed. Zero x0 interventions in 27,648,000
  joint-species stage cells. The outer correction began at 8.075 / 8.076 µs;
  no pressure exchange. Minimum saved Gauss temperature exceeded 3.07 eV.
- Heating within 3.2 × 10⁻¹⁴ MW of 1 MW per species. Maximum relative
  particle residual 8.66 × 10⁻¹⁴. Maximum raw energy discrepancy 9.42 × 10⁻⁶;
  maximum absolute nonreciprocal work 1.02 × 10⁻⁵. Subtracting the
  separately accumulated work left at most 2.24 × 10⁻⁶. These global
  checks do not prove local phase accuracy or a reciprocal field solve.
- Maximum initial surface-term discrepancy 2.09 × 10⁻¹⁴ in normalized
  units across 480 checks. Relative norm error in the integrated k11
  balance below 9.3 × 10⁻¹³ at both cells in every run.
- Independent direct sine/cosine sums checked 7,024 endpoint and budget
  values including 1,632 term records. Largest gain difference 1.48 × 10⁻¹²;
  largest projection difference 6.40 × 10⁻¹⁴. Separate real-space and
  channel checks compared 7,216 values within 1.03 × 10⁻¹².
- Repeated reductions and fresh public-source reproduction matched all
  16 public CSVs and the private profile table byte for byte. All three
  figures reproduced identically. 366 tests passed across the gyrofluid
  and shared diagnostic suites.
