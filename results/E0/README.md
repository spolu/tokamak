# E0 · Gkeyll reference audit

**23 December · [Training expansion](../../e0/expansion.py).** The upload snapshot has 220 of 224 training archives. Reuse 32 verified exports and process the other 188 (57.337 TB), starting with train64. Missing: 00054, 00111 and 00179 at train160; 00241 at train224. No substitutions. Keep tests sealed, validation and train32 scales unchanged. Archive presence is not export verification: require each run’s [completion manifest](exports.md) under `v1/train/`.

**[Train32 and validation complete](train32.md)** · [Public downloads](EXTRACT.md) · [Frozen train32 scales](train32-scales.json) · [Validation scorecards](validation.md) · [Reproduction](exports.md#reproduce-the-e0-baselines)

32 training and 16 validation runs, 39,782 frames, 7,975 kinetic pairs. All 177.88 GB of reduced exports passed readback. The +2 µs `moment9` validation persistence MSE is **0.15904347** over 12,528 eligible targets. The Gkeyll A–B comparison shows drift and limited support for some observables. No sealed test data were used.

**[Why electron M1 dominates](m1.md):** copying the other eight channels and erasing only electron M1’s binormal fluctuations cuts validation MSE by 42.7% without predicting those fluctuations. Check fluctuation power and correlation alongside loss.

[Protocol](../../PROTOCOL.md) · [Frozen manifest](../../Gkeyll%20TCV%20run%20splits.json) · [Verified split index](splits.json) · [Pilot time and cost](cost.md) · [Restart tests and staged recovery](resume.md) · [Train8 reference method](train8-method.md) · [Native checks](pilot-checks.md) · [E0-noise-floor: paired restarts](../E0-noise-floor/README.md)

All 256 parameter rows and file sizes match the [NERSC HPSS listing](https://portal.nersc.gov/archive/home/a/ah1032/www/gkeyll_tcv_miller_scan/). This verifies identity, **not** payload integrity. Each of the 32 blocks holds both signs and all four powers. The 224 training runs occupy 28 blocks. Validation uses (1.2, 0.15) and (1.8, 0.60); sealed test uses (1.1, 0.30) and (1.7, 0.45). Coordinates are (κ, |δ|). The separate E7 roles do not change these assignments. Never form a union of the two training populations.

| Cumulative scope | Train | Validation | Listed TB |
|---|---:|---:|---:|
| Pilot | 8 | 0 | 1.783 |
| E1–2 | 32 | 16 | 14.705 |
| E3 | 64 | 16 | 24.056 |
| E0, excluding test | 224 | 16 | 72.811 |

**Train8 first, then train32.** The [eight pilots](train8.md) covered 00192–00195 and 00220–00223. After reviewing reconstruction, cadence, sizes and exploratory comparisons, we reused all eight exports and processed 24 additional train32 runs (8.295 TB) plus the separately authorized validation cohort. Test access, training beyond train32, model fitting and solver reruns were outside that queue. Never substitute another run.

## Train8 → train32

[Author upload guide](upload.md) · [Archive list](archives.txt) · [Standalone Python uploader](../../e0/upload.py). The 48 requested archives cover the 32 training runs and 16 validation runs shared by E1 and E2 (14.705 TB). No geometry-test runs are included. Private staging does not certify an archive. The [updated plan](PLAN.md) separates capture, extraction, readback, review and scoring.

**[Remaining 208 run IDs](remaining-run-ids.txt) · 62.938 TB.** One five-digit ID per line, matching `gkeyll_tcv_miller_scan_NNNNN.tar`. Excludes all 48 archives already received. Includes the 16 test archives for private storage only: keep them sealed on receipt, outside extraction, training and validation. Use the [208-archive guide](upload-208.md) and its separate private bundle, not the original 48-archive ticket.

The [offline review](../../e0/review.py) takes the eight private worker summaries, the machine-readable pilot scores and their Markdown table. It checks the three export manifests against the workers’ recorded checksums and sizes, aligns the clocks, verifies both species’ moment support, reproduces the complete table and recomputes signed transport using a separate covariance calculation. This supplements the workers’ full payload readbacks; it cannot replace them.

```sh
uv run --locked python -m e0.review PRIVATE/{1,2,3,4,5,6,7,8} \
  --scores PRIVATE/train8.json --table PRIVATE/train8.md --out PRIVATE/review.json
```

Inspect the reconstruction residuals (including absolute errors for near-zero reference frames), diagnostic gaps, drift flags, realized bytes and both windows before pinning the review digest. Stop on missing support; do not silently substitute runs. The [train32 increment](../../e0/train32.py) requires this evidence and its reviewed hash, and only accepts the 24 new IDs. It does not launch a fleet or delete inputs. The original pilot commands remain pilot-only.

| New (κ, abs δ) group | Additional IDs | Runs |
|---|---|---:|
| (1.2, 0.45) | 00036–00039, 00056–00059 | 8 |
| (1.3, 0.30) | 00072–00075, 00084–00087 | 8 |
| (1.5, 0.15) | 00140–00147 | 8 |

## Reproduce the metadata check

From the repository root, with the public directory index saved as `listing.html` and the public parameter table as `parameter_table.txt` under `.e0/source/`:

```sh
uv sync --locked
uv run --locked python -m e0.manifest .e0/source
uv run --locked pytest -q
```

The [pilot export](../../e0/export.py) runs offline on an admitted, verified tar and writes to a new private directory. It preserves frame numbers and native seconds separately. A completed export is **not** a passed pilot. Review its diagnostic errors, grids, clocks, missing support, integrated series and bytes before accepting the recipe. No train-wide estimates or validation scores follow from the eight pilots.

For a **stationary** pilot prefix, run `uv run --locked python -m e0.prefix PRIVATE_DIR/00220.part` (substitute the actual pilot ID). Save stdout privately. The [inventory](../../e0/prefix.py) reads tar and native headers without unpacking payloads. It excludes the interrupted member and reports observed common frames for the four moments of each species, `moment9`, `core` and both distributions. Spans are inclusive, without interpolation. A header match does not establish payload integrity, remaining geometry, final-frame coverage or a complete export. [Partial-archive evidence](pilot-checks.md#what-the-five-partial-archives-contain)

The [prefix probe](../../e0/probe.py) reads complete members from an in-progress pilot download. It never writes training data. The [catalog](../../e0/catalog.py) only accepts a complete archive with a matching readback hash. It rejects duplicate paths and mismatched native clocks, and enumerates missing frames. [DG checks](../../e0/physics.py) use the solver's constants, modal basis and mapped velocity coordinates, not moments of the reduced cell-mean export.

Estimate time and cost with `uv run --locked python -m e0.estimate --machine DEV1-L --workers 4 --process-min MINUTES --wait-min MINUTES --remaining LOG...`. Use the measured repeated-run overhead, including tape retries, and simultaneous streams of the chosen type. A single observed rate does not establish parallel scalability. Estimates include worker compute, IPv4, 430 GB per worker (system + temporary scratch), and one 1 TB export volume during the campaign. They exclude VAT, ongoing retention and any separately billed data transfer. The estimator never starts workers or contacts HPSS.

The [pilot fetcher](../../e0/fetch.py) accepts a five-digit ID and an existing private scratch directory. One transfer per directory, exact listed byte count, SHA-256 on ingress and disk readback, and at most one tape GET per invocation. When launching as a service, claim each attempt on the worker with an exclusive directory before opening its log. Disabling automatic retry alone does not prevent an [explicit service restart during system updates](cost.md). The public listing does not supply independent payload hashes. A nonempty interrupted transfer requires inspection before [recovery](../../e0/recover.py). Record the partial file's size and SHA-256 first. The recovery command verifies this checkpoint before a single GET requesting a suffix with at least 8 MiB overlap. Require an exact Content-Range on 206, or compare the entire existing prefix if the server responds 200. Only append after matching all overlapping bytes. Use `--require-range` to refuse full replays or `--staged-tail FILE SHA256` to join a separately staged suffix offline. See [local restart tests](resume.md) before considering any additional tape transfer. Keep scratch, original archives and exports outside Git.

Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930), [paper](https://arxiv.org/abs/2605.01117v3), [release terms](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/SCANDATA.md). Scientific non-commercial use; confirm attribution and co-authorship with the authors before publishing results or releasing derivatives.
