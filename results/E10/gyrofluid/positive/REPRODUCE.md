# E10 · Reproducing the pressure-limiter comparison

[Plan](PLAN.md) · [equations and thresholds](METHOD.md) ·
[compiler preflight](BUILD.md) · [location diagnostic](LOCATION-PLAN.md)
· [exploratory spectrum](SPECTRUM-NOTE.md)

The public tables contain aggregate, trial, and mode quantities only.
No private worker logs, stage arrays, kinetic diagnostic packets or
provider identifiers are needed for reaggregation. The source and
analysis environment are in `e1/`. Use the repository root as the
working directory. Use a fresh destination in each command.

## From the public tables

```sh
export PYTHONPATH=$PWD/e1:$PWD
r=results/E10/gyrofluid
p=$r/positive
d=$(mktemp -d)
python -m gyrofluid.limiter.compare "$r/spatial" "$p" "$d/pairs"
python -m gyrofluid.limiter.progress "$p" "$d/prefix"
python -m gyrofluid.limiter.summary "$d/prefix" "$d/summary"
python -m gyrofluid.geometric.pairs "$r/geometric" "$p" "$d/summary" "$d/match"
python -m gyrofluid.positive.overview "$p" "$d/pairs" "$d/overview"
for f in "$d"/*/*.csv; do cmp "$f" "$p/${f##*/}"; done
for plot in growth waves shifts; do python "$p/$plot.py" "$p" "$d"; done
python -m pytest -q e1/tests/test_positive*.py
```

- `runs.csv` includes **every disposition**. `saved_pass` is the
  previous saved-trace plus stage-Gram screen; `screen_pass` also
  requires no full corner failures in any accepted substage.
  `active_pass` uses hybrid-active traces instead, not a substitute.
  `fixed_P_pass`, `marginal_pass` and `untouched_pass` further
  exclude exchange, relaxation of the two JH marginals, and any
  intervention, respectively. Declined stages do not affect those
  counts; stops never pass.
- `refine.csv` and `paired_gains.csv` require both prescribed timesteps.
  The latter also distinguishes numerical completion, admissibility,
  factor bands and timestep agreement. Empty gains have no endpoint.
  `slope.csv`, `common.csv` and `prefix_scores.csv` use the same
  start, resolution and clock in each triple. `prior_stage_flag`
  includes a stage from iteration i only for samples at step > i.
- `stages.csv` records species 0 (electron) and 1 (ion) separately.
  Phases 1–3 are **output proposals**, not the baseline's input
  inspection stages. Indices start at zero; an event at step i
  occurred within the update *from* i. An absent first event is
  −1. Cell ID = (16 x + z) Ny + y. Only accepted=1 contributes to
  `activity.csv`. A declined record covers a partial iteration and
  may end partway through a species.
- `raw_corner`, `raw_active`, `proposal_bad`, `corner`, `active`
  and the four intervention tiers count species-cell proposals,
  not individual invalid nodes. Positive vertex states imply positive
  traces by convexity. Raw Gram violations, undefined Gram states
  and third-moment caps count **nodes**. `third` and `raw_gram`
  need not coincide because the second test uses corrected pressures.
  `inner` counts caps at x0–1, `core` at x0–10 including those two.
- `activity.csv` aggregates accepted events. `moved` is displaced
  kinetic energy, half the sum of absolute J-weighted nodal H
  changes, counted once. `abs_p` sums absolute local P changes;
  `abs_p_net` and `signed_p` track absolute and signed changes
  of integrated P in the exchange tier. All four use direct impulse
  weights and divide by initial kinetic plus field energy.
  `abs_m`, `abs30`, `abs11`, `raw30` and `raw11` use the
  same weights but stay in solver volume-integrated normalized units.
  The last two are signed. Because species velocity scales differ,
  see the separate stage rows for interpretation. `retained`
  covers contractions, not mixed shifts; `max_radius` concerns
  capped nodes (zero without a cap). All counts include repeated
  interventions at the same place.
- `examples.csv` summarizes the first cell for each triggered
  species/tier per run. It excludes the original values and the
  corrected arrays. `first.csv` uses only accepted steps. First
  contact time is the **start** of the update, not an interpolated
  failure time or the age of an emitted snapshot.
- `sectors.csv` and `spectrum.csv` cover only completed seeded endpoints.
  The former gives RMS, peak, inner power fraction, power overlap and
  signed spatial cosine for the full fluctuation; the latter includes
  all nonzero bins with Nyquist counted once. “start” is persistence.
- Post hoc: `shifts.csv` gives the cosine for each integer roll of
  the model or persistence relative to the kinetic endpoint after
  removing ring means. Positive shifts move values toward larger y
  index. `alignment.csv` gives unshifted and best cosines and two
  upper bounds. The first sums absolute complex inner products by k,
  allowing independent phases. The second sums products of mode
  norms, also discarding within-mode shape. Both use the same
  one-sided weights and divide by the product of total fluctuation
  norms. `target_phase.csv` gives the argument of the sum of
  conjugate(model) × reference over x,z and the corresponding
  normalized modulus, not a phase velocity.
- `contact.csv` compares the last shared sample before correction
  with the previous unmodified solver. If an endpoint exists,
  `regions.csv` splits density-mode energy among disjoint regions.
  Where there are stops, `deficits.csv` covers the raw proposal
  (one row per species); the selected cell's weighted thermal
  reserves apply only to the reported species. Cell-mean flags
  there use J, unlike the unweighted legacy screen.

## With separately authorized input and result access

Use the [previous release's packet layout](../geometric/REPRODUCE.md).
The public solver revision is `05f81f498f41abd784cfa30bd7253113c9301db2`.
Recreate the same 30 input and geometry files with
`gyrofluid.geometric.panel.prepare`, not by loading any failed stage.
Match the previous manifest, including every clock in `jobs.json`.
Supply the folder containing `input/` and `geometry/` as the working
directory, an empty private output directory as `OUT`, the pinned
`e1` source on `PYTHONPATH`, C++17, GNU C++ and FFTW3.
`python -m gyrofluid.positive.run` builds and checks both grids and
all 27 initial packets before any integration, then executes the
four-moment cohort followed by six. The check program deliberately
exercises a negative-density rejection on a scratch copy; only the
subsequent worker request logs represent actual trials.

Reproduce `static.csv` with `python -m gyrofluid.positive.static`
and arguments: private input root, prior geometric receipt directory,
published geometric tables, directory containing the new check24/48,
and a fresh output directory. This uses one previously failed cell
per integration, not the new trajectories.

For the trajectory reducer, use `python -m gyrofluid.positive.score`
with private input root, authenticated positive result directory and
a fresh output directory. It verifies the deployment digest, returned
archive, individual receipts, clocks and packet identities, computes
the independent real-space potential and inventories, checks saved
and intervening screens, and validates first-cell witnesses. Then
`gyrofluid.positive.location.measure` takes the private root,
authenticated output tree, previous geometric report, new reduction
and a fresh destination. Run `gyrofluid.positive.alignment.measure`
with private root, authenticated output tree, reduction directory,
location directory and another fresh destination. Recreate plots
using Matplotlib 3.11.2. Do not copy raw diagnostic packets, binaries,
logs or staging directories into Git.

Credit: Antoine C. D. Hoffmann and the Gkeyll TCV team.
[Dataset](https://doi.org/10.5281/zenodo.20146930) ·
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
