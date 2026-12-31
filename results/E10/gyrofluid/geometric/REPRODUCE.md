# E10 · Reproduce the subcell geometry comparison

[Plan](PLAN.md) · [equations and preflight](METHOD.md) · [results](README.md)
· [prior comparison](../limiter/REPRODUCE.md)

The [frozen solver](https://github.com/spolu/tokamak/tree/c96029bc88cd8442b992bd31fb7c6f11993cb89d/e1/gyrofluid/geometric)
uses the same 27 moment packets and 112-job list as the previous
limiter study. We verified all 28 files against the previous submitted
manifest. Two separate static files add geometry, not initial or target
fields. For the 29 input dispositions, including two rejected origins,
see [admission.csv](admission.csv). Velocity orders and step choices
expand this to [120 attempts](runs.csv).

## With authorized diagnostic packets

Use the repository's E1 Python environment and C++17 with FFTW3.
The private inputs are not included. ROOT must have local verified
E0 training pilots and the authenticated base and y48 native replay
diagnostic packets, runtime and independent receipts described in the
[spatial study](../spatial/REPRODUCE.md). No held-out outputs needed.
The diagnostic packets are not kinetic restart distributions.

* `gyrofluid.geometric.panel.prepare(ROOT)` returns a mapping of relative
  paths to bytes for the worker. Supply as-is in an empty scratch
  folder. Filenames under `input/` carry the case, Ny, start frame and
  arm. The [roster](../../../../e1/gyrofluid/limiter/run.py) binds each
  work-split variant to the same underlying packet. Each static file
  contains little-endian float64 arrays of shapes (36,16,20),
  (36,16,8,20), (36,17,3), in C order. The first is a duplicate of
  the base chart used for a strict identity check. The second holds
  transport at Gauss nodes (bits x,y,z from least significant). The
  last holds xx,xy,yy for each polarization plane. Only static
  averages enter [the reconstruction](../../../../e1/gyrofluid/geometric/chart.py).
* Use the release revision with `e1/` on PYTHONPATH. Set OUT to
  the absolute path of an empty directory outside the submitted
  inputs. Run `python -Bu -m gyrofluid.geometric.run` from the worker
  folder. The worker compiles the solver and all input checks at
  both Ny values. A solver 3 is a recorded physical stop; the worker
  returns 1 if any case stops. This is not equivalent to a missing
  receipt or a compiler failure.
* For local preflight build `geometric/check_field.cpp` and
  `geometric/thermal.cpp` with `-std=c++17 -O3 -DGF_TEST` and
  `-DGF_DRIVE_Y=24` or `48` (portable DFT; optionally add
  `-DFFTW -lfftw3`). Name binaries check_field24, check_field48,
  thermal24 and thermal48 in BIN. Run
  `python -m gyrofluid.geometric.initial ROOT PACKETS BIN OUT`.
  Here PACKETS contains input and geometry subdirectories.
  These are instantaneous checks; they never advance time.
* For the recorded release, JOB is the private queue directory
  with the submitted bundle, plan, off-host readback and extracted
  archive. Use the analysis revision for
  `python -m gyrofluid.geometric.score ROOT JOB REDUCED`. Checks bind
  the program digest, job set, source packet, static geometry,
  binary, outputs and clocks. Reassemble the field from the actual
  densities by [real-space quadrature](../../../../e1/gyrofluid/geometric/reference.py)
  at every origin and completed endpoint. Reconstruct the stopped
  stage directly from the raw conserved variables. Compare the
  electron/ion particle, kinetic and field totals with the nodal
  inventory.
* For the failure-ring diagnostic, also supply the archived **previous**
  limiter job as PREV and the corresponding limiter report as OLD.
  Run `python -m gyrofluid.geometric.footprint PREV OLD JOB REDUCED OUT`.
  The analysis uses the reported first failed location, no search
  over cells or phases. See the [supplementary plan](FOOTPRINT-PLAN.md).
  Rejected trials have no stage file. For the post hoc radial and
  parallel averaging check use
  `python -m gyrofluid.geometric.support ROOT PREV JOB OUT SUPPORT`,
  with OUT the preceding footprint directory. [support.csv](support.csv)
  also contains the [pressure-marginal feasibility check](MIXED-PLAN.md)
  and the [six-moment necessary bounds](THIRDS-PLAN.md).
  The old geometry uses a unit weight here because its J is identical
  within each plane and cancels in every diagnostic ratio or sign.
  Pair counts use unweighted Gauss averages, not volume integrals.

## With public files only

From the repository root with the E1 environment and `e1/` on
PYTHONPATH, use fresh output directories for each command:

```sh
P=results/E10/gyrofluid
G=$P/geometric
python -m gyrofluid.limiter.compare "$P/spatial" "$G" paired
python -m gyrofluid.limiter.progress "$G" progress
python -m gyrofluid.limiter.summary progress summary
python -m gyrofluid.geometric.pairs "$P/limiter" "$G" summary comparison
python "$G/initial_plot.py"
python "$G/survival_plot.py"
python "$G/pressure_plot.py"
```

Compare generated CSVs to files of the same name under G. Figures
use Matplotlib 3.11.2. Run `pytest e1/tests/test_geometric*.py`
for geometry and scoring tests. Synthetic charge tests require a C++17
compiler; the independent all-mode reference uses SciPy.

## Reading the tables

* [geometry](geometry.csv), [gradient](gradient.csv) and
  [thermal decomposition](initial.csv): preflight. Thermal CSV units
  are specified in [METHOD](METHOD.md).
* [inventory](inventory.csv): separate J-weighted totals at the same
  initial state. The old-weight field column holds the new potential
  fixed, **not** the old solve.
* [trace](trace.csv): saved flags and budgets. [Modes](modes.csv):
  one-sided nonzero binormal RMS, unweighted cell-mean nₑ and y-odd
  nₑ and φ. Scalar units n₀ and 100 V. [Phase](phase.csv) records
  relative norms and signed similarities where a state exists.
  [Fields](fields.csv) compares completed endpoints only.
* [Stops](stops.csv), [matched](matched.csv), [ranges](survival.csv)
  and [failed-stage rings](footprint.csv): last accepted clocks are
  **not** last recorded samples. Clocks are elapsed, not absolute.
* [Gains](gains.csv), [timestep gate](refine.csv), [timing](timing.csv),
  [work](work.csv), [older spatial comparison](spatial.csv) and
  [slope gate](slope.csv) use no substituted endpoints. Missing
  numeric values are empty, not zero.
* [Observations](observations.csv), [common clocks](common.csv),
  [prefix scores](prefix_scores.csv), [summary](prefix_summary.csv)
  and [matched early comparisons](early.csv) describe shorter clocks.

Private archives use the stable logical IDs
`e10/gyrofluid-geometric-01/panel/` and
`e10/gyrofluid-limiter-01/panel/`. No raw states, downloadable
capabilities or provider records are in this report.
