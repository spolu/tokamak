# E0 · Gkeyll TCV extracts

**Forecast turbulence from 3D fields.** Keep 5D snapshots to test what those fields miss. The [220 verified training runs](train220.md) contain 181,003 3D frames and 36,286 kinetic pairs (809.32 GB including evidence). The [original 32 training and 16 validation runs](train32.md) remain available. [Train32 scales](train32-scales.json) · [Validation baselines](validation.md) · [Storage costs](cost.md).

We [check each archive](../../e0/stage.py) against the sender’s SHA-256 and verify moments using the full discontinuous Galerkin coefficients. We [export](../../e0/export.py) float32 cell averages at native times, without clipping or interpolation.

| Bundle | Contents | Purpose |
|---|---|---|
| `core` · ~2 µs | Density, parallel flow, temperatures, potential, geometry | Diagnostic checks on the 36 × 24 × 16 grid |
| `extended` · ~2 µs | Native moments, fluxes, sources, integrated histories | Forecasting and transport |
| `kinetic` · ~10 µs | Mapped electron and ion distributions, 12 × 8 velocity cells per spatial cell | Test whether velocity information improves forecasts |

[Forecast inputs](../../e0/moment9.py): `M0`, `M1`, `M2par`, `M2perp` per species from `extended`, plus `phi` from `core`.

**Public data:** [Train](https://gkeyll-e0-exports-f85fc9a5dd59.s3.fr-par.scw.cloud/?list-type=2&prefix=v1%2Ftrain%2F&delimiter=%2F) · [Validation](https://gkeyll-e0-exports-f85fc9a5dd59.s3.fr-par.scw.cloud/?list-type=2&prefix=v1%2Fvalidation%2F&delimiter=%2F) · [File layout](exports.md). Only use runs with a [verified manifest](https://gkeyll-e0-exports-f85fc9a5dd59.s3.fr-par.scw.cloud/v1/train/00192/_verified.json).

Source: [Antoine C.D. Hoffmann et al.](https://doi.org/10.5281/zenodo.20146930) · [Citation](https://doi.org/10.1088/1741-4326/ae4eff) · [Scientific, non-commercial use and co-authorship terms](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/SCANDATA.md).
