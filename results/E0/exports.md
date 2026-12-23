# E0 · Export layout

[Plan](PLAN.md) · [Pilot checks](train8.md) · [Frozen roster](splits.json) · [Use and attribution](README.md)

The original archives stay private. [Reduced exports](EXTRACT.md) support anonymous HTTPS listing and downloads at `https://gkeyll-e0-exports-f85fc9a5dd59.s3.fr-par.scw.cloud/`. List [training runs](https://gkeyll-e0-exports-f85fc9a5dd59.s3.fr-par.scw.cloud/?list-type=2&prefix=v1%2Ftrain%2F&delimiter=%2F) or [validation runs](https://gkeyll-e0-exports-f85fc9a5dd59.s3.fr-par.scw.cloud/?list-type=2&prefix=v1%2Fvalidation%2F&delimiter=%2F) as XML. An upload may appear before it is complete.

## Discover a run

Use the five-digit ID from the frozen geometry split, not bucket listing order. The object prefix is `v1/train/<id>/` for training runs or `v1/validation/<id>/` for the 16 validation runs. The [training expansion](README.md) adds only previously unexported fit IDs; do not infer availability from an archive listing or the requested training size. Train8 is a subset of train32. No test run belongs in either prefix.

1. Request `_verified.json` first. A missing marker means **not ready**, even if arrays are listed.
2. Require schema 1, the requested ID, `role` (`fit` for train, `select` for validation) and the [pinned split digest](../../e0/manifest.py). The marker also records the extraction revision and raw SHA-256. The eight pilot revisions precede the validation admission change; their array recipe is unchanged.
3. For each required relative key listed under `objects`, request that exact object using its quoted ETag as `If-Match`. Check the returned byte count and SHA-256 against the marker before opening it. An ETag is only a version check. Never overwrite verified local files with unchecked bytes.
4. Match frame IDs, native seconds and revisions in the two 3D indices. Load NumPy files with `allow_pickle=False`, using read-only memory maps for large arrays. The marker certifies storage integrity; it does not certify training normalization, turbulence stationarity or scientific acceptance of every observable.

## Per-run keys

| Relative key | Contents |
| --- | --- |
| `core/index.json`, `core/fields.npy` | Controls, coordinates convention, units, frames and original nine diagnostics including potential. |
| `core/geometry.npz` | Grid edges, both magnetic fields, Jacobian, metric, coordinate map and other geometry. |
| `extended/index.json`, `extended/fields.npy` | Original moments, Hamiltonian and source diagnostics, signed transport. Use the field/component/unit labels. |
| `extended/series/*.npz` | Integrated diagnostics with unmodified times, values and separate latest-branch masks. |
| `kinetic/index.json`, `kinetic/distribution.npy`, `kinetic/velocity.npz` | Both species’ 5D cell means at native kinetic times and the mapped velocities. Not the original DG coefficients. |
| `report.json`, `catalog.json`, `reconstruction.json` | Input receipt, clocks, layout, export checksums, timings and full-coefficient reconstruction checks. |
| `reference.npz`, `stability.npz` | A/B cutouts and persistence sums; full-time midplane cutouts for stationarity checks. |
| `indexed.json`, `checked.json`, `audit.json` | Catalog and export review receipts. |

The five arrays/indices required to reconstruct a forecast sample and geometry are the first three rows above. Both 3D field files use `[time, channel, x, y, z]` float32. [Moment9](../../e0/moment9.py) reads eight native moment channels from `extended` and potential from `core`. No additional archive or ratio reconstruction is needed. Fit scales and thresholds on training data only. Pair each time series with its own run and never bridge missing frames.

## Validation 00255 · MPI restart

This archive contains **62 additional static files without the run ID**. They are not interchangeable with the run-labelled files: some unused fields differ substantially. Only run-labelled data enter the export. We independently decoded both sets. For the eight exported geometry fields, the maximum absolute difference relative to each field’s peak was below 4 × 10⁻¹². The velocity maps, velocity Jacobians and `bmag_corn` agreed exactly.

Frames 320–324 use four MPI ranks. Frames 325–326 again use two. The labelled files contain 105 complete two-range arrays with extra bytes consistent with in-place rewrites: 59 static and 46 time-dependent. The [catalogue check](../../e0/catalog.py) validates both MPI boxes, exact coverage, native precision and the old four-range extent. Each surplus is exactly two range descriptors’ worth of space (112 bytes in 3D, 176 in 5D). All 59 static tails match the corresponding four-rank file. For the time-dependent arrays we checked the same field’s layout and size at frame 320, not equality across times.

The catalogue records all surplus lengths in `mpi_overhang_bytes` and lists the unlabelled files under `other_members`. The original archive is unchanged. The exception applies only to 00255; the scientific reduction, native clocks and split are unchanged. No value or frame was supplied from an alternate file.

## Reproduce the E0 baselines

No raw tapes, 5D arrays or GPU required. Verify each file against its run’s `_verified.json` before use. For the [32 training and 16 validation IDs](splits.json), arrange these files under `INPUT/<id>/`:

| Local path | Export key relative to the run |
| --- | --- |
| `checked.json` | `checked.json` |
| `summary/{report,catalog,reconstruction}.json` | Same filenames at the run root |
| `summary/{reference,stability}.npz` | Same filenames at the run root |
| `summary/<bundle>-index.json` | `<bundle>/index.json` for `core`, `extended`, `kinetic` |

```sh
uv run --locked python -m e0.scorecard INPUT NEW_OUTPUT
uv run --locked python -m e0.stability INPUT NEW_OUTPUT
```

The first command audits training summaries and writes `train32.json` and `train32-scales.json` **before** it reads validation summaries. It then scores all 16 held-out runs and each eight-run geometry group in `validation.json` and `validation.md`. The second command rechecks the paired diagnostics against the full midplane histories and writes `stability.json`. Keep detailed per-run outputs outside Git.
