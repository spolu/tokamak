# Reproduce the spatial panel

Code and summaries are public. Private training inputs and binary
outputs are not. Requires authorized copies of the E0 pilots and
authenticated nine-field native replay diagnostics with full P1
coefficients (not the standard cell means). Two inspected training
pilots, no sealed data. Never use an end state to initialize an earlier
step. Revisions:

* [Plan](https://github.com/spolu/tokamak/commit/d0dd349359287b897ae93763a484648f52f5d9ec)
  and [admission amendment](https://github.com/spolu/tokamak/commit/232903046d5e516d8a85a9b7e19d62c596c036d2).
* [Executed solver](https://github.com/spolu/tokamak/commit/e9f46759cd1d9b18b9199d82e384ff76de8b8631).
  Python 3.12, GCC 13, C++17 and FFTW3. The worker compiled one
  executable for each y grid. The portable local reference uses the
  direct transform. Different transform roundoff can seed different
  cold modes at noise amplitude.
* The supplementary snapshot analyses follow the solver release;
  [the edge rule](EDGE-PLAN.md) is exploratory. Its design was recorded
  locally before evaluating the rule, **not** pushed in advance.

Use the repository's e1 environment from the repository root with
both the root and e1 on the Python path. In a separate scratch
directory write the dictionary returned by
`gyrofluid.spatial.panel.prepare(private_root)` to its indicated
relative paths. Only static geometry, initial states, grid/order
choices and actual interval lengths go to the evolution process.
`gyrofluid.spatial.run` expects the source tree relative to the
launch directory and an empty output directory in OUT. It checks
packet dimensions, weak balances and work before scheduling the
40 admitted rows. An integration stop produces exit 3 and a stage
dump; the panel returns 1 if any solver stopped. Never silently
select only the admitted rows as a success denominator.

For an authorized verified output bundle, set ROOT to the private
input/evidence root, JOB to the verified job folder, PACKETS to the
directory of the admitted input .bin files and BIN to an empty
scratch directory. Use fresh output directories for each command.

```bash
export PYTHONPATH="$PWD/e1:$PWD"
p=e1/gyrofluid/spatial
python -m gyrofluid.spatial.score "$ROOT" "$JOB" "$BIN/reduced"
python -m gyrofluid.spatial.pairs "$BIN/reduced" "$BIN/pairs"
python -m gyrofluid.spatial.diagnose "$ROOT" "$BIN/native"
for y in 24 48; do
  for x in check_poisson tendency thermal; do
    c++ -DGF_TEST -DGF_DRIVE_Y="$y" -std=c++17 -O3 \
      "$p/$x.cpp" -o "$BIN/$x$y"
  done
done
python -m gyrofluid.spatial.tendency "$ROOT" "$PACKETS" "$BIN" "$BIN/init"
python -m gyrofluid.spatial.thermal "$ROOT" "$PACKETS" "$BIN" "$BIN/thermal"
python -m gyrofluid.spatial.drive "$ROOT" "$BIN" "$BIN/init" "$BIN/drive"
python -m gyrofluid.spatial.radial "$ROOT" "$BIN" "$BIN/radial"
python -m gyrofluid.spatial.edge "$ROOT" "$BIN" "$BIN/edge"
python -m pytest -q e1/tests/test_spatial*.py
```

Two independent reductions of the verified bundle produced byte-identical
summary tables. A direct trigonometric projection reproduced 357 worker
amplitudes at origins and completed endpoints. Independent checks of all
34 failed stages reproduced the first invalid index. The test selection
covered 153 tests including the earlier gyrofluid and hierarchy controls.

[edge_plot.py](edge_plot.py) and [prefix_plot.py](prefix_plot.py)
read the adjacent aggregate CSVs only; run with Matplotlib 3.11.
The published CSVs contain no native field arrays. Scalar counts
refer to the whole grid unless identified as local diagnostics.

## Column conventions

* `frame` is the input tag; add one for the native target.
  `native`, `contrast`, `cold` are distinct initial conditions.
  `steps` is the requested number, `step` the saved step index or
  the current iteration at a failed stage. Times are not rounded
  to a nominal 2 µs for any calculation.
* `valid_prefix_us` means the last **saved** positive node/mean
  sample, not the last RK stage or a physical certificate. Stage 1
  checks the accepted state, 2 the first Euler stage, 3 the next
  convex combination, 0 an output. `before_us` is the iteration's
  start time. A stage is not a continuous-time crossing.
* `bad_face` and `bad_corner` count bad one-sided quadrature points
  and corners once across species. `bad_faces` in the input tables
  counts affected one-sided faces. `gram_hits` counts failing
  species-node evaluations during RK stages; `bad_gram` in traces
  counts saved failures. Only meaningful for six moments. The first
  offending Gram node is flattened in species,x,z,y,Gauss order.
* Particle residuals use the corresponding initial species number.
  Energies, work and errors in traces use the combined initial
  kinetic plus field energy as denominator, except for `kinetic` and
  `field` (absolute normalized integrals) and `heat_e`, `heat_i`
  (cumulative realized core heating in joules). `energy_error`
  includes nonreciprocity. `integrator_error` removes only its
  predicted contribution. Report maxima of absolute residuals.
* `modes.csv` includes the tracked 7 and 11, and 22 where available.
  `prefix.csv` selects the planned growth modes and cold symmetry
  controls. `ne_y`, `phi_y` are the normalized y-odd coefficients,
  not cell averages. The last saved gain is descriptive; `gains.csv`
  requires a true endpoint. Never divide by cold roundoff.
