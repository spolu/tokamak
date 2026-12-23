# E0 · 220 training runs verified

**23 December 2026.** All 220 available training runs passed extraction and storage checks. The [training prefix](exports.md#discover-a-run) contains **181,003 native 3D frames and 36,286 paired electron–ion kinetic snapshots**. The 16 validation exports were not changed. All 16 test archives remain sealed.

| Frozen training tier | Verified runs | 3D frames | Kinetic pairs | Stored GB |
|---|---:|---:|---:|---:|
| 32 | 32 | 27,126 | 5,438 | 121.29 |
| 64 | 64 | 52,476 | 10,520 | 234.64 |
| 160 | 157 | 129,173 | 25,893 | 577.55 |
| 224 | 220 | 181,003 | 36,286 | 809.32 |

Rows are cumulative, measured from the verified training manifests and audit records. Decimal sizes include evidence and completion manifests. The [frozen split](../../Gkeyll%20TCV%20run%20splits.json) is unchanged. Missing: `00054`, `00111`, `00179` at train160 and `00241` at train224. No replacements.

## What changed

We reused the [32 original exports](train32.md) and added 188 runs: **57.337 TB → 688.038 GB** (83.3× smaller), 153,877 frames and 30,848 kinetic pairs. All 188 start at frame zero and have consecutive 3D frame IDs. All retain both solver revisions. The largest relative RMS reconstruction errors reported across the new runs were 3.28 × 10⁻⁸ or less for `moment9` and 6.96 × 10⁻⁷ or less for the midplane diagnostics.

Across all 220 runs, `core` occupies 90.30 GB, `extended` 330.47 GB and `kinetic` 385.25 GB. These are the full [E0 bundles](EXTRACT.md), not the smaller set of model inputs. No normalization was refitted and no models were trained. The [train32 scales](train32-scales.json) retain their original digest.

## Verification and recovery

The [extraction recipe](https://github.com/spolu/tokamak/tree/3f5a5220dc03d1ffe3838f970b41c9173a8c0f14/e0) checks the source SHA-256 against the sender's record and reads the staged archive back before reduction. A second machine reviews each run's clocks, reconstruction and reference window. Each new export has 34 create-only payloads. We checked their SHA-256 by reading them back before publishing `v1/train/<id>/_verified.json` last. The final inventory matched **7,700 objects**: 220 verified manifests and 7,480 payloads. No unmarked training objects remained.

Two workers shut down between extraction and publication. We recovered their completed reductions from read-only disk copies. A separate upload timed out after all 34 payloads arrived; another worker verified them before we wrote the missing manifest. Neither recovery repeated an extraction.

## Time and cost

Up to 30 CPU workers ran across two Paris zones. The first lease began at 11:54 CET; the last manifest passed verification at 17:32:59 CET. Cleanup finished at 17:33:52 CET. Estimated compute, temporary IPv4 and disk leases: **€36.54** against an €85 cap. This estimate charges storage through deletion and compute through confirmed shutdown. It excludes tax, short-lived recovery copies and ongoing object storage. It is not an invoice.

We verified by resource ID that all 32 worker instances, three watchdogs, 35 temporary IPs, 35 security groups, 37 volumes and two recovery snapshots were gone. All three temporary watchdog identities, keys and policies were revoked.

[Access and attribution](EXTRACT.md) · [Manifest checks](exports.md) · [Protocol](../../PROTOCOL.md)
