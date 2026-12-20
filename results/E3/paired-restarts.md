# E3-2b · Paired Gkeyll restarts

**20 December 2026 · Metadata preflight passed. No new simulations.** All 16 validation runs support a shared forecast origin. The proposed 200 µs solver panel projects to **2,618 GPU-hours and €3,692 for GPU compute alone** at the measured RTX pilot rate. The entire campaign ceiling is €1,000.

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

**Recommended first measurement:** take the sole exact E3-2 origin, so the pilot needs no new neural inference. Run D and E on the same device to +8 µs with a +2 µs integrity check. Verify the starting moments, clocks and peak memory, then measure sustained GPU-seconds per simulated µs before deciding on scale. The pilot would test restart sensitivity, not 200 µs transport fidelity. No reduced scope or spending increase is assumed.

For any approved runs, use the same executable, hardware and output targets for D and E. Record every accepted step and retry counts. Preserve each branch's adaptive state across outputs; limit steps at the exact archived timestamps and log those interventions. This changes the numerical path relative to an uninterrupted archive. Report the full standardized field error and separately the binormal mean and fluctuations. Keep restart warnings visible, especially for potential and electron M1. Use the [frozen physical scorecard](setup.md) only on complete matched 200 µs windows.

## Reproduction

From `e1/`, provide the authenticated marker cache, the E0 summary tree (`<id>/summary/`) and the verified E3-2 metadata folder. The command prints only aggregate metadata. It does not retrieve distributions, run Gkeyll or allocate resources.

```sh
PYTHONPATH=.. uv run --locked python -B -m freerun.paired RECEIPTS SUMMARIES REPLAY
```

Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use. Publication approval and co-authorship remain unconfirmed.
