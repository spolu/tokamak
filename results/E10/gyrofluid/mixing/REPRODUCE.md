# Reproduce the first-interface test

[Plan](PLAN.md) · [Preflight and characteristic argument](START.md) · [Rate conventions](POWER.md) · [Direct subspace](VISIBLE.md) · [Continuous source](LOAD.md).

Only the inspected training case `00194`. No kinetic, PT, atlas, neural or new moment run. This is a fixed diagnostic experiment, not a phase-space benchmark, speedup measurement or boundary recommendation.

## Provenance

- Plan `a893bad028978439e9009366d02274b3e7abf6c5`, executed source `13ada8586a169cadd31fa019fe8ee5f2265134f0`. The [source](../../../../e1/gyrofluid/mixing/) also contains the later reduction. The controls come from [projection](../projected/REPRODUCE.md).
- Original `00194` NT Ny24 geometry, prescribed powers, measured radial-slope start and signed k4 packets. The radial start uses the earlier admissible contrast, not an invalid native polynomial. `panel.archive` checks the prior receipts, exact inputs and clocks. Nothing from a later simulation frame enters the solver. Only source, schedules, start packets and geometry go to the CPU worker.
- `run.PANEL` fixes all 40 requests. The [entry point](../../../../e1/gyrofluid/mixing/evolve.cpp) chooses the field map and flux. `DG::species` prepares the first-face flux after all local speed estimates. `DG::interior` applies it to the shared electron transfer before either lift and the work calculation. X replaces component zero only; M uses the same maximum for components 0–3. The second radial face, other directions and ion fluxes retain the original penalty. The density ledger uses the applied flux, not a subsequent tendency correction. `reference.py` recomputes the original speed at all four sites, face products, lifts and instantaneous powers independently of C++.
- [Base full and compact outputs](../projected/REPRODUCE.md). Each measured trajectory also keeps three private little-endian arrays. Bin 0 is the first raw derivative in solver units; bins 1–10 are time integrals of accepted SSPRK3 stages. No declined RHS enters them.

| File | Layout |
|---|---|
| `mix.f64` | complex128 [11,16,4,5]: bin, z, tangential Gauss pair, product; k11 flux before the two lifts |
| `action.f64` | float64 [11,5,4]: bin, product, k11 / zonal / all / nonzero signed squared-density actions |
| `powers.f64` | float64 [11,181]: three groups of 60 ledger terms for J-weighted k11 power, common x power and opposite xy power; then the signed A→B cross term |

Product order: local, mean speed × full jump, varying speed × mean jump, maximum speed × full jump, actual. `MIX` records stage and accepted counts, site evaluations, opposed and weaker local damping tests, maximum dissipation and zonal residuals and maximum local-to-ceiling ratio. A pointwise comparison uses D times the numerical flux, never division by a small jump. `JUMP_CALLS` counts compact evaluations. `SLOPE` and `COUPLING` retain the original meanings. Test the final-stage work against the same solved charge rate, including nonreciprocity. No temperature, charge or flux clipping.

## Read-only reduction

From the repository root, use the locked E1 environment with verified private inputs and job archives mounted. These `JOB` paths refer to original output directories with input and result manifests, both archives and their extracted receipts. No new evolution:

```sh
export PYTHONPATH=e1:.
python -B -m gyrofluid.mixing.reduce "$PRIVATE" "$POSITIVE_JOB" "$INNER_JOB" \
  "$BUFFER_JOB" "$NODE_JOB" "$FLUX_JOB" "$DRIFT_JOB" "$SLOPE_JOB" "$TWIST_JOB" \
  "$PROJECTED_JOB" "$MIXING_JOB" "$NEW_PRIVATE_DIRECTORY"
python -B -m gyrofluid.mixing.even "$PRIVATE" "$MIXING_JOB" "$NEW_PRIVATE_DIRECTORY" "$NEW_EXTRA_DIRECTORY"
python -B -m pytest -q e1/tests/test_mixing*.py
```

Regenerate aggregate figures without any private inputs, using Matplotlib 3.11.2 and a fresh destination:

```sh
d=results/E10/gyrofluid/mixing
python "$d/plot.py" "$d" new-figures
```

## Reading the tables

- [Roster](runs.csv), [outer corrections](parent.csv), [inner interventions](intervention.csv), [traces](trace.csv), [compact traces](probe_trace.csv), [balance](balance.csv), [closure](closure.csv), [probe checks](probe_checks.csv). `wall_s` is per lane, overlapping others. Physical flags accumulate. No unmatched prefix estimates a terminal gain.
- [All modes](modes.csv), [scores](scores.csv), [paired contrasts](contrasts.csv), [decisions](decisions.csv), [wave spectra](waves.csv), [all harmonics](spectrum.csv), [radial error](errors.csv). The case-level radial profile data stay private. The k4 [signed responses](probes.csv) and [guard](guard.csv) are separate from physical growth. The field maps use the same rule for potential and charge rate at every stage.
- [Radial concentration](radial.csv), [face metrics](faces.csv), [history](history.csv), [shape](shape.csv), [finite allocations](allocations.csv) and [bins](bins.csv). The last two allocate a ratio and depend on time grouping. [Terms](terms.csv), [groups](processes.csv), [coupling](coupling.csv), [links](links.csv): signed projections on the observed kinetic increment, model endpoint or P error; overlapping groups are not independent shares. [Exchange](exchange.csv) and [swaps](crosses.csv) apply the same mean-drift stencil on the specified states, not to an observed kinetic derivative.
- [Instantaneous rates](instant.csv), [site bounds](bounds.csv), [lifts](lifts.csv), [stage integrals](transfer.csv), [power](power.csv), [changes](changes.csv), [path splits](paths.csv). Tick 0 in `power`, `transfer` and `changes` is **the complete interval**; ticks 1–10 partition it. In `history`, bin 0 is the start. Only `actual` enters the model. The same-state alternatives overlap and must not be added. In `power`, the first and second jumps are separate. The cross transfer in `changes` is already part of mean advection.
- [Projection fractions](subspace.csv), [cancellation residuals](null.csv), [electron source at radial node 1](load.csv). `direct_input` and `remaining_input` split `mean_y`. `real` and `imag` are projections on the observed change for that row's trajectory or difference. These are not percentages of the field energy.
- Post hoc: [shear](shear.csv) resolves the direct input by velocity then density coefficient. [Even component](even.csv) and [seed scaling](scaling.csv) retain both clocks. See [derivation](SHEAR.md) and [symmetry test](EVEN.md).

Reference: Antoine C. D. Hoffmann and the Gkeyll team, [TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) and [paper](https://doi.org/10.1088/1741-4326/ae4eff).
