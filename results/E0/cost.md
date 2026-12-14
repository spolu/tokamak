# E0 · pilot cost checkpoint — 14 December 2026, 15:21 CET

**Provisional.** Five pilot streams, not five complete runs. Do not start the other 232 runs on this evidence. No validation or test data inspected. [Protocol](../../PROTOCOL.md) · [Data attribution and usage](README.md) · [Estimator](../../e0/estimate.py)

## Measurements

- First request → first 4 MiB: **351, 758, 739, 802, 775 seconds** for 00192, 00193, 00194, 00220, 00221. Includes zero-byte failures, manual backoff and retries. Some requests closed after ~600 s without delivering any bytes. Other attempts received a short HTML login error, not an archive. Two pilots with no payload were parked. These waits describe successful starts only.
- **124.7 MB/s combined** from 14:15:14 through 14:20:35 UTC (321 s). Interpolate the byte counters to the common interval. Rates in the same order: 23.68, 26.37, 24.17, 26.35, 24.14 MB/s. One DEV1-L (00194), four PRO2-S. Five concurrent streams worked; this does not establish an HPSS limit, long-run rate, or scaling to seven DEV1-L machines.
- One cold sequential SHA-256 trial per type, 4 GiB each while downloading. Measured disk reads equal the test size: **210 MB/s DEV1-L, 530 MB/s PRO2-S**. At the remaining mean archive size (306.2 GB), two full hash passes alone would take ~49 and ~19 min respectively. The fetcher checks the on-disk copy against the incoming digest; the offline extractor independently verifies the captured archive.
- Prefix probe: eight complete electron snapshots per run. Median read/decode/reduce after the first snapshot: **1.54 s DEV1-L, 1.19 s PRO2-S**. Files can be cached. 509,608,382 bytes → 5,308,416 bytes of cell means per sampled snapshot. Only the complete archive can establish frame counts, channel coverage, reduction accuracy and final bytes.

## Can more workers finish in 24 hours?

**Not with the measured source throughput.** For the 232 runs after the pilot, 71.028 TB / 86,400 s = **822 MB/s** sustained, 6.6× the five-stream observation. At 124.7 MB/s, transfers alone take 158 h. Even just the remaining E1–E3 cohort would take 49.6 h before startup and local work.

At 24 MB/s plus 15 min startup per run, tape requests would occupy ~880 slot-hours: at least **37 simultaneous transfers** on average over the day, ignoring queueing and the last extraction. The table applies the same per-archive scheduler and assumes 55 min mean postprocessing on PRO2-S. All scenarios here are **hypothetical**, not capacity reservations or changes to pilot admission.

| Source | PRO2-S | Transfer slots | Per stream | Hours | EUR | Worker + output disks |
|---|---:|---:|---:|---:|---:|---:|
| Current planning cap | 8 | 5 | 24 MB/s | 179.1 | 426 | 4.44 TB |
| Unrealistic portal extrapolation | 48 | 48 | 24 MB/s | 23.7 | 316 | 21.64 TB |
| Pre-staged, no tape wait | 20 | 10 | 120 MB/s | 20.0 | 113 | 9.60 TB |

The staged scenario needs **1.2 GB/s** peak aggregate delivery. At 75 min processing instead of 55, it takes 24.04 h / €136. Staging, transfers billed separately, setup, floor statistics and scientific review are **outside** this clock. Disk figures exclude unrelated volumes and retaining a second raw copy. Reproduce the third row with `--hypothetical --machine PRO2-S --workers 20 --slots 10 --mb-s 120 --wait-min 0 --process-min 55 --remaining` and the same logs.

- Scaleway reported PRO2-S available in fr-par-2 and fr-par-3, low stock in fr-par-1. “Available” is not a count. The [published identity-verified defaults](https://www.scaleway.com/en/docs/organizations-and-projects/organization/organization-quotas) are 4 PRO2-S, 10 DEV1-L, 50 Instance IPs and 5 TB block storage. Four PRO2-S already run in the pilot. At this check, existing disks total 3.45 TB including unrelated volumes. Actual custom limits require the [organization quota dashboard](https://console.scaleway.com/organization/quotas). Do not assume capacity for either large fleet.
- [NERSC](https://docs.nersc.gov/services/science-gateways/) explicitly describes the public tape portal as low-performance, for infrequent access, with two connections per IP. Do not try to force a bulk transfer through it. Ask the dataset owners about a [staged CFS / Globus guest collection](https://docs.nersc.gov/services/globus/) or running the reduction near the data. A staged source and quota confirmation are prerequisites to quoting a one-day turnaround.

## After the pilot: planning scenarios, not authorization

71.028 TB = 216 more training + 16 validation runs. Sort the listed sizes largest first. One archive per worker; occupy a tape slot while staging and transferring. Release the slot during disk checks and extraction. Model **at most five simultaneous requests**, not eight. Estimate queue time as billable. Assume 24 MB/s per transfer, 15 min startup including retries, then **assume** 100 min DEV1-L / 55 min PRO2-S for the mean run, scaled by bytes. This includes both disk checks, indexing, reduction, reconstruction and output verification. Full timings are pending.

| Workers | Tape slots | Days | EUR ex VAT |
|---|---:|---:|---:|
| 2 DEV1-L | 2 | 26.5 | 214 |
| 4 DEV1-L | 4 | 13.2 | 173 |
| 5 DEV1-L | 5 | 10.7 | 166 |
| 6 DEV1-L | 5 | 8.9 | 160 |
| **7 DEV1-L** | **5** | **7.7** | **158** |
| 8 DEV1-L | 5 | 7.5 | 171 |
| 5 PRO2-S | 5 | 9.2 | 340 |
| 7 PRO2-S | 5 | 7.5 | 377 |

Seven DEV1-L is the provisional choice. With five transfer slots, the eighth worker mostly waits. Sensitivity for seven DEV1-L: **7.1 days / €146** at 25 MB/s, 12 min startup, 80 min processing; **9.2 days / €189** at 21 MB/s, 30 min startup, 120 min processing. These are scenarios, not confidence limits. Sustained service outages or a broken large download could exceed them. E1–E3 only (72 more runs including validation, 22.27 TB) would take ~61 hours / €51 at the central settings. These subsets overlap; do not sum them.

Reproduce the central scenario with five simultaneous successful transfer logs (keep these private):

```sh
uv run --locked python -m e0.estimate --machine DEV1-L --workers 7 --slots 5 \
  --mb-s 24 --wait-min 15 --process-min 100 --remaining LOG1 LOG2 LOG3 LOG4 LOG5
```

Scaleway Paris 2 catalog, EUR per hour: DEV1-L 0.04284, PRO2-S 0.22338, IPv4 0.005, 5K block 0.000130/GB. Stop compute and release IP at worker completion. Budget 430 GB per worker plus a shared 1 TB volume for the campaign. No extra storage server assumed. Including the output volume makes shorter schedules cheaper until workers queue. Ongoing retention, separately billed transfers, a private cold copy of all originals, future model work and pilot spend are **not** in the table. Keeping 1 TB on 5K block after the campaign costs €94.90 per 730 h. A stopped worker's two volumes still cost €0.0559/h. The raw archives remain available separately at NERSC; do not assume a second 72.8 TB copy on Scaleway is free.

Replace assumptions with eight-run timings, storage measurements, throughput under retries and a retention decision before scaling. The pilot itself should cost roughly **€7–9** through extraction if remaining downloads start as slots free up and guards stop workers promptly. No full export or reference result claimed.
