# E3-2 · Free runs

[Plan](PLAN.md) · [Frozen rules](setup.md) · [Replay code](../../e1/freerun/free_runs.py) · [Aggregate results](free-runs.json)

**224/224 trajectories reached 200 µs. No numerical stops.** Each of the 14 frozen checkpoints generated 100 consecutive frames on each of 16 validation runs. We verified all 22,400 frames off the worker. No resets, clipping, masking or retries of a trajectory. No retraining or test access.

This rules out immediate numerical blow-up on these windows. It does **not** establish physical stability. A finite trajectory can lose fluctuation power, produce invalid temperatures or reverse the transport. E3-3 measures those errors; E3-4 decides whether any model qualifies.

## How quickly does Gkeyll change?

**At the first saved lead (+2 µs), 125 of 128 moment/run comparisons already fell below 0.5 correlation.** The potential retained more of its initial pattern: median correlation 0.692 at +2 µs and 0.404 at +8 µs. Its median first crossing was +8 µs. Both geometry groups had the same median crossing for all nine fields.

![Gkeyll fluctuation correlation from the last observed frame, by validation geometry group](correlation.png)

[All 100 leads, pooled and by group](correlation.csv) · [Figure code](correlation.py)

| Gkeyll field | Median ρ at +2 µs | Runs below 0.5 at +2 µs | Median first crossing | Range |
|---|---:|---:|---:|---:|
| Electron M0 | 0.140 | 16/16 | 2 µs | 2 µs only |
| Ion M0 | 0.106 | 16/16 | 2 µs | 2 µs only |
| Electron M1 | −0.087 | 15/16 | 2 µs | 2–4 µs |
| Ion M1 | 0.216 | 15/16 | 2 µs | 2–4 µs |
| Electron M2par | −0.007 | 15/16 | 2 µs | 2–6 µs |
| Ion M2par | 0.018 | 16/16 | 2 µs | 2 µs only |
| Electron M2perp | −0.030 | 16/16 | 2 µs | 2 µs only |
| Ion M2perp | 0.069 | 16/16 | 2 µs | 2 µs only |
| Potential | 0.692 | 1/16 | 8 µs | 2–18 µs |

**This measures persistence of a spatial pattern, not a limit on forecast skill.** We compare the final Gkeyll frame of A with each subsequent Gkeyll frame of B. Remove each snapshot's own binormal mean at every radial and parallel cell, then compute the normalized inner product over the full grid at fixed coordinates. A moving or oscillating pattern can score poorly even when its motion is predictable. At 2 µs cadence we cannot resolve a faster crossing. Later recrossings do not change the first crossing.

Each validation run contributes one origin. We took quantiles of individual runs' first crossings, not crossings of the median curves. All 144 field/run pairs (128 moments and 16 potentials) crossed within 200 µs. They share 16 trajectories and are not independent samples. This differs from E0's overlapping lag pairs at three midplane radii.

## Gkeyll A/B checks

The 16 reconstructed A/B pairs reproduced the [published E0 `moment9` tables](../E0/validation.md) for all runs and each geometry group, including signed fluxes and uncertainty flags. Of 173 pooled metric/location entries, 172 had full paired support. The edge potential correlation length had only 8/16 resolved pairs. No partial median was substituted.

At least one run flagged possible drift in 160 entries and sampling limitations in 75. These counts overlap. They do not mean 160 entries drifted in every run. Compare C against B with these limitations in mind: adjacent A/B windows measure observed variability, not an irreducible error floor.

An independent Fourier-domain check on the four cached 1 MW runs removed the zero binormal mode and recomputed all 3,600 correlations. Maximum absolute difference: 2.22 × 10⁻¹⁶.

## Replay and storage

The [frozen protocol](setup.md) uses the final four observations of A to initialize C. Each step feeds back the nine predicted fields. We ran XL 1M and L 1M first, then the remaining twelve models. All 16 runs per checkpoint passed the numerical check: no nonfinite output and no field with standardized spatial RMS above 100. Physical validity is a separate check.

| Checkpoint | 200 µs runs | Replay seconds, all 16 |
|---|---:|---:|
| FAFT zero-shift XL 1M | 16/16 | 44.60 |
| FAFT zero-shift L 1M | 16/16 | 23.62 |
| FAFT zero-shift M 1M | 16/16 | 20.57 |
| FAFT zero-shift XL 400k | 16/16 | 45.88 |
| FAFT zero-shift L 400k | 16/16 | 24.17 |
| FAFT zero-shift M 400k | 16/16 | 20.36 |
| FAFT zero-shift M 200k | 16/16 | 20.23 |
| FAFT shifted 200k | 16/16 | 20.36 |
| Axial-T L 200k | 16/16 | 27.95 |
| Axial-T M 200k | 16/16 | 15.78 |
| Axial-T S 200k | 16/16 | 13.00 |
| Local-T 200k | 16/16 | 16.81 |
| AFNO-T 200k | 16/16 | 12.46 |
| FNO-T 200k | 16/16 | 13.23 |

**319.02 s of replay on one NVIDIA L40S.** FP32, one trajectory at a time. Includes input transforms, feedback and per-step host copies/checks. Excludes staging, checkpoint loading, persistence to disk and verification. Storage transfers could overlap replay. These are execution times, not an end-to-end speedup measurement.

Private Scaleway Object Storage: logical prefix `e3/free-02/panel/`. **228 objects, 11,150,230,902 bytes**: 224 trajectories, baseline, index, worker log and completion manifest. Each record binds the checkpoint and export digests to the run, origin, native clock and failure status. The worker reopened each file, checked alignment and values, then verified the SHA-256 after upload and full readback. A separate inventory audit matched sizes, versions, identities and all 224 outcomes before disk deletion.

**Audit note.** On the worker, the full-volume reconstruction matched E0. On the Mac, a second relative comparison flagged roundoff in 160 of 384 near-zero heat-flux identity residuals. The largest difference was 5.82 × 10⁻¹¹ W/m². A separate check rebuilt all 384 residuals exactly from the saved components and E0 thermal cuts. The largest residual was below 1.4 × 10⁻¹⁷ of the peak thermal product. All physical metrics, flags and published reference tables matched. No scoring threshold changed.

**Cost and release.** The first launch stopped after staging because of a shell variable interpolation error. It submitted no inference and wrote no outputs. A corrected launch used the remaining allowance. Estimated leases including both stop-only guardians: €0.0754 for staging only and €0.2363 for the successful run, **€0.3117 total** before tax and storage. All four hosts, dedicated disks, temporary IPs, security groups and watchdog credentials were removed and independently checked.

## Reproduce the aggregates

From `e1/`, use the verified private folder containing `baseline.json`, `index.json` and `complete.json`. No model fields are needed to reproduce this report.

```sh
PYTHONPATH=.. uv run --locked python -B -m results.E3.free_runs PRIVATE
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E3.correlation
```

Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use. Publication approval and co-authorship remain unconfirmed.
