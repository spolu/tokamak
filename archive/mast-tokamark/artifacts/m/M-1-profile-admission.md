# M-1 · GPU admission and timing

13 December 2026 · MAST · 50 ms forecasts

**Admitted: all four architectures, past-only actuators, five matched seeds (17–21), up to 30 epochs each.** This is a 20-fit development screen, not the full 40-fit comparison. No training scores informed the choice. Future actuator replay (PF) is deferred. The primary comparison remains spatial attention versus Fourier mixing with temporal attention fixed (D − C).

**M-0 is complete.** Rehashed all 5,641 training and 1,357 validation archives and verified the assembled split identities and timing. Of 115 sensor channels, 111 had usable training variation. Magnetic supervision and sensor coverage overlapped at 41,994/56,410 training, 741/1,000 selection and 9,430/12,570 reporting origins. All forecast windows remain in the task. The official test shots stay sealed.

## Single-H100 measurements

All eight probes passed with effective batch 256 in one update, float32, no TF32. Five warmups and 100 synchronized measured updates per configuration. Each probe included selection, prefix isolation, initialized optimizer checkpoint write/read and exact restored predictions. The probe weights were discarded.

| History / spatial mixer | Past-only median / p95 (ms) | Replay median / p95 (ms) | Peak (GB) |
|---|---:|---:|---:|
| A · Stack / Fourier | 107.9 / 108.7 | 110.7 / 113.0 | 20.6 |
| B · GRU / Fourier | 194.3 / 194.7 | 195.1 / 195.5 | 23.3 |
| C · Attention / Fourier | 220.7 / 223.6 | 223.0 / 225.4 | 24.0 |
| D · Attention / attention | 290.2 / 291.5 | 291.1 / 292.9 | 26.5 |

## Budget and ETA

M-0 used 3,258 s and profiling 312 s including setup and release. The limit is **12 hours summed across nodes**, not 12 hours per node. Four-node projections include 900 s per training node for setup, transfer and release, p95 update times, selection, checkpointing, reporting and an epoch margin of 15%.

| Plan | Aggregate hours |
|---|---:|
| 40 fits × 50 epochs | 32.66 |
| 20 past-only × 50 | 17.26 |
| 20 past-only × 40 | 14.28 |
| **20 past-only × 30** | **11.31** |

The 30-epoch choice also holds with fewer nodes. Longest projected fit: 39.1 minutes, below the two-hour cap. Early stopping patience stays at eight epochs. We will not use saved time to select extra fits based on scores.

**Next:** Start up to four dedicated H100s, subject to Paris capacity. Conservative time from launch through the last shard is approximately 2 h 46 min with four, 3 h 32 min with three, 5 h 04 min with two or 9 h 34 min with one. Analysis follows. I will confirm actual allocations and observed throughput once training is running.

[Admission record](https://github.com/spolu/tokamak/blob/main/artifacts/m/M-1-admission.json) · [Data support](https://github.com/spolu/tokamak/blob/main/artifacts/m/M-0-payload.json) · [Pre-probe rule](https://github.com/spolu/tokamak/blob/2c005a7/M_EXPERIMENTS.md)
