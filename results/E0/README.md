# E0 · Gkeyll reference audit

**Metadata verified, pilot only.** No model training, solver reruns or test requests.
[Protocol](../../PROTOCOL.md) · [Frozen manifest](../../Gkeyll%20TCV%20run%20splits.json) · [Verified split index](splits.json)

All 256 parameter rows and file sizes match the [NERSC HPSS listing](https://portal.nersc.gov/archive/home/a/ah1032/www/gkeyll_tcv_miller_scan/). This verifies identity, **not** payload integrity. Each of the 32 blocks holds both signs and all four powers. The 224 training runs occupy 28 blocks. Validation uses (1.2, 0.15) and (1.8, 0.60); sealed test uses (1.1, 0.30) and (1.7, 0.45). Coordinates are (κ, |δ|). The separate E7 roles do not change these assignments. Never form a union of the two training populations.

| Cumulative scope | Train | Validation | Listed TB |
|---|---:|---:|---:|
| Pilot | 8 | 0 | 1.783 |
| E1–2 | 32 | 16 | 14.705 |
| E3 | 64 | 16 | 24.056 |
| E0, excluding test | 224 | 16 | 72.811 |

The pilot admits only 00192–00195 and 00220–00223. **Hold after the pilot** for review of extraction quality, timings, storage and cost. Flag 00179 (15.972 GB) for a completeness audit if the larger job goes ahead; never substitute another run.

## Reproduce the metadata check

From the repository root, with the public directory index saved as `listing.html` and the public parameter table as `parameter_table.txt` under `.e0/source/`:

```sh
uv sync --locked
uv run --locked python -m e0.manifest .e0/source
uv run --locked pytest -q
```

The [pilot fetcher](../../e0/fetch.py) accepts a five-digit ID and an existing private scratch directory. One transfer per directory, exact listed byte count, SHA-256 on ingress and disk readback, no automatic replay of a tape GET. The public listing does not supply independent payload hashes. Keep scratch, original archives and exports outside Git.

Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930), [paper](https://arxiv.org/abs/2605.01117v3), [release terms](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/SCANDATA.md). Scientific non-commercial use; confirm attribution and co-authorship with the authors before publishing results or releasing derivatives.
