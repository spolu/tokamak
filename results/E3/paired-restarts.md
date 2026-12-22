# E3-2b · Paired Gkeyll restarts

**Complete · 22 December 2026 · 2 states × 4 branches × 32 µs.** [Error decomposition, clock audit and costs](restart-errors.md) · [All 14 matched forecasts and solver pairs](restart-errors.csv). The original 16-state, 200 µs proposal below was a feasibility check, not the execution plan. The campaign ceiling remains €1,000.

**[Gkeyll vs Gkeyll over 32 µs](restart-correlations.md)** · [κ = 1.2](restart-correlations.png) · [κ = 1.8](restart-correlations-high.png) · [CSV](restart-correlations.csv). All eight trajectories completed and independently verified on 22 December.

## Authorized experiment

Use the two negative-triangularity validation states at 0.5 MW, one in each held-out geometry group. The κ = 1.2, δ = −0.15 origin coincides with E3-2. The κ = 1.8, δ = −0.60 origin moves one frame earlier. Reuse 14 archived neural trajectories at the first state and generate 14 aligned predictions at the second. Neither state was chosen by forecast quality.

| Branches | Initial electron and ion distributions | Purpose |
|---|---|---|
| D0, D1 | Identical original full DG coefficients | Independent solver executions on different GPUs. Measure numerical repeatability and compare each with B′. |
| E+, E− | Original plus or minus the E0 mode-4 wave, ε = 10⁻¹⁰ | Compare each with both unchanged controls and with its opposite. These are not four independent draws. |

Use one single-rank process per GPU. Keep the four branches within a state on the same GPU model with the same executable. One continuous evolution to the next 16 archived timestamps. Preserve the suggested adaptive step across outputs. Record actual steps, target caps, retries and origin discrepancies. Verify every frame off the worker before allowing the next interval. Report all starts and failures. Separate binormal means from fluctuations in addition to the unmasked nine-field score. Compare on matched support, not to the unrelated windows in the original restart pilot.

**First attempt (20–21 December):** Two four-GPU H100 SXM workers staged both states and all aligned references. Neither published any solver frames. The first worker passed an absolute filename to a publisher expecting a path relative to its output directory. Frame zero failed before the solver received permission to advance. The [path fix](https://github.com/spolu/tokamak/commit/71e3e41aea0bec2625114abf26660efc2758d186) preserves the caller’s path convention.

**Authorized retry (21 December):** One fresh 13-hour window shared by all GPU workers, including GPU setup and shutdown. Stop earlier on completion. The plan uses eight single-GPU L40S nodes (€1.46988/h each, €152.87 maximum GPU compute before tax and ancillary costs), reusing the verified solver inputs and neural predictions. Device zero on each host does not change the branch label. This is a cap, not a completion forecast. A partial interval does not count as a completed lead. No 200 µs fidelity claim or model selection follows from these short runs.

[Driver](../../e1/freerun/continuation.py) · [Native states](../../e1/freerun/twins.py) · [Time loop](../../e1/freerun/twins_loop.c) · [Neural alignment](../../e1/freerun/twin_reference.py)

## Original feasibility assessment

All 16 validation runs support a shared forecast origin. The proposed 200 µs solver panel projected to **2,618 GPU-hours and €3,692 for GPU compute alone** at the measured RTX pilot rate.

[Plan](PLAN.md) · [Preflight code](../../e1/freerun/paired.py) · [Aggregate checks and estimates](paired-restarts.json) · [Previous restarts](../E0-noise-floor/README.md)

## What the control answers

[The original A/B comparison](free-runs.md) measures variation between consecutive windows of one Gkeyll trajectory. The new comparison asks how far Gkeyll itself moves away from the archived future when restarted at the **same physical time**. An origin is a specific run and starting time. E3-2 used one time in each of 16 validation simulations. Applying 14 checkpoints to each gives 224 predictions from 16 origins. One solver pair per origin is a proposed control, not a requirement. An ensemble of 14 Gkeyll continuations at each origin would also produce 224 trajectories, but would measure within-origin spread rather than just one perturbation response.

| Label | Future from the aligned origin | Compare |
|---|---|---|
| B′ | Original archived Gkeyll continuation | Common target; no new solver work |
| C′ | Neural forecast initialized from the four archived 3D frames ending at the origin | C′ vs B′: forecast error |
| D | Restart from the original full 5D electron and ion distributions | D vs B′: restart reproducibility |
| E | Same initialization as D plus the [E0 tiny perturbation](../E0-noise-floor/README.md#paired-design) | E vs D: sensitivity to the perturbation and numerical execution |

Only D reloads the unchanged kinetic snapshot. C′ sees the same observed past, **not** the full kinetic state. E changes the parallel-velocity slope of both species (hybrid mode 4, ε = 10⁻¹⁰), so it is not an identical-state replicate. Record the initial discrepancies before the first update, including the potential recomputed by the solver. A single D/E pair does not isolate a Lyapunov exponent, noise floor or kinetic closure error. Never subtract its MSE from the forecast loss.

## Origin checks

Use the most recent full kinetic checkpoint **at or before** the E3-2 origin. Do not initialize later than the target or interpolate velocity distributions. Checked all 16 sets of marker-pinned core, extended and kinetic indices plus archive catalogues against the verified E3-2 baseline and index. Both species agree exactly with the selected 3D frame and timestamp. All shifted pairs retain 100 preceding and 100 subsequent consecutive frames on solver revision `6362e2a19fa5`.

| Shift earlier (3D frames) | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Validation runs | 1 | 3 | 6 | 4 | 2 |

Maximum shift: **7.998 µs**. Reuse 14 E3-2 forecasts at the unchanged origin. A full matched panel needs 210 new neural trajectories for the other 15 origins. Shifting existing predictions would give those models the wrong history. Do not overwrite or reselect the original [E3-2 panel](free-runs.md).

**Metadata is not restart material.** The 16 native archives total 4.627 TB. The selected distribution coefficients alone occupy 16.31 GB (two species, 48 float64 coefficients per 5D cell). The reduced `kinetic` export retains only cell averages. The next step requires extracting and verifying the original DG files, velocity maps, geometry, controls and native checks. Reassemble MPI blocks without changing the state. Preserve the source archives read-only. No original archive was downloaded for this assessment.

## Cost and decision

The [late E0 restart](../E0-noise-floor/clock.md) on training run `00193`, frame 550, used the same revision. The unchanged and perturbed branches took 710 and 712 accepted steps, **2,910.7 s and 2,980.8 s** respectively, for the next nominal 2 µs on an RTX PRO 4500 Blackwell. These are elapsed times including initialization, not pure kernel times. The estimate multiplies the pair time by origins and saved leads, using the Paris single-GPU rate of €1.41/h checked on 20 December.

| Shared origins | Horizon | Solver branches | GPU-hours | GPU compute |
|---:|---:|---:|---:|---:|
| 1 | 2 µs | 2 | 1.64 | €2.31 |
| 1 | 8 µs | 2 | 6.55 | €9.23 |
| 16 | 2 µs | 32 | 26.18 | €36.92 |
| 16 | 8 µs | 32 | 104.74 | €147.68 |
| 4 | 32 µs | 8 | 104.74 | €147.68 |
| 1 | 200 µs | 2 | 163.65 | €230.75 |
| **16** | **200 µs** | **32** | **2,618.44** | **€3,692.01** |

These are scenarios, not quotes or lease limits. The exports contain diagnostic output clocks, **not every adaptive solver update**. Exact validation step counts are unavailable from these indices. Costs can vary with shape, heating, retries and hardware. Extrapolation repeats initialization overhead, while excluding builds, staging, idle capacity, watchdogs, neural replay, storage, network and tax. Previous campaign leases total about €368.63 before tax and storage. Even treating the entire nominal €631.37 remainder as compute would require a 5.85× improvement in solver throughput per euro.

**Original pilot option (superseded):** take the sole exact E3-2 origin, so the pilot needs no new neural inference. Run D and E on the same device to +8 µs with a +2 µs integrity check. Verify the starting moments, clocks and peak memory, then measure sustained GPU-seconds per simulated µs before deciding on scale. The pilot would test restart sensitivity, not 200 µs transport fidelity. No reduced scope or spending increase is assumed.

For any approved runs, use the same executable, hardware and output targets for D and E. Record every accepted step and retry counts. Preserve each branch's adaptive state across outputs; limit steps at the exact archived timestamps and log those interventions. This changes the numerical path relative to an uninterrupted archive. Report the full standardized field error and separately the binormal mean and fluctuations. Keep restart warnings visible, especially for potential and electron M1. Use the [frozen physical scorecard](setup.md) only on complete matched 200 µs windows.

## Reproduction

From `e1/`, provide the authenticated marker cache, the E0 summary tree (`<id>/summary/`) and the verified E3-2 metadata folder. The command prints only aggregate metadata. It does not retrieve distributions, run Gkeyll or allocate resources.

```sh
PYTHONPATH=.. uv run --locked python -B -m freerun.paired RECEIPTS SUMMARIES REPLAY
```

Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use. Publication approval and co-authorship remain unconfirmed.
