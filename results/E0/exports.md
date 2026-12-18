# E0 · Export layout

[Plan](PLAN.md) · [Pilot checks](train8.md) · [Frozen roster](splits.json) · [Use and attribution](README.md)

The original archives stay private. [Reduced exports](EXTRACT.md) support anonymous HTTPS listing and downloads at `https://gkeyll-e0-exports-f85fc9a5dd59.s3.fr-par.scw.cloud/`. List [training runs](https://gkeyll-e0-exports-f85fc9a5dd59.s3.fr-par.scw.cloud/?list-type=2&prefix=v1%2Ftrain%2F&delimiter=%2F) or [validation runs](https://gkeyll-e0-exports-f85fc9a5dd59.s3.fr-par.scw.cloud/?list-type=2&prefix=v1%2Fvalidation%2F&delimiter=%2F) as XML. An upload may appear before it is complete.

## Discover a run

Use the five-digit ID from the frozen geometry split, not bucket listing order. The object prefix is `v1/train/<id>/` for the 32 training runs or `v1/validation/<id>/` for the 16 validation runs. Train8 is a subset of train32. No test run belongs in either prefix.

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
