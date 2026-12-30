# E5 · M patch ladder · First admission, 30 December 2026

**Only m111 entered training.** All four configurations passed the numerical checks. The sequential node failed its time gate: 24 h 25 min required versus 23 h 32 min left. No production updates or validation forecasts on that node.

[Study plan](PLAN.md) · [Frozen source](https://github.com/spolu/tokamak/commit/0167f7a7b1391168701fc8b61d02308edd2d00f5)

| Patch x,y,z | Train targets/s | Eval frames/s | Peak GiB/rank | BF16 loss discrepancy | Optimizer h projected |
|---|---:|---:|---:|---:|---:|
| 2,2,2 | 142.63 | 2,168.01 | 0.93 | 0.0246% | 6.23 |
| 1,2,2 | 145.24 | 1,160.25 | 1.59 | 0.0059% | 6.12 |
| 1,1,2 | 121.87 | 598.50 | 2.90 | 0.0435% | 7.29 |
| 1,1,1 | 80.92 | 321.98 | 5.50 | 0.0931% | 10.98 |

Rates cover one complete 8×H100 SXM group per fit. Training: 100 updates after eight warmups, physical B8, one example per rank. Evaluation: 17,600 training-only forwards across 220 simulations, not validation accuracy. Every fit reproduced the next update exactly after recovery. Minimum FP32/BF16 gradient cosine exceeded 0.99998. Probe weights do not enter training. The small speed difference between 2,2,2 and 1,2,2 is from one timing sample per model.

## Time gate

Per fit, project optimizer time from 3.2M targets, evaluation from 854,987 predictions and save time from 40 recovery uploads with readback. Reserve 5% extra optimizer time, 20% extra evaluation time, 45 minutes per fit for replay and overhead, 30 minutes per node and a further 10-minute admission margin. Sum the sequential fits rather than taking their maximum.

| Node | Optimizer h | Evaluation h | Saves h | All allowances included |
|---|---:|---:|---:|---:|
| Dedicated 1,1,1 | 10.985 | 0.738 | 0.024 | 13.860 h |
| Sequential 2,2,2 → 1,2,2 → 1,1,2 | 19.646 | 0.711 | 0.020 | 24.419 h |

The sequential node stopped before production. Verified all ten off-host artifacts (133,562,904 bytes), including the three probe checkpoints, and verified removal of its GPU instance, volume, IP and security group. No shortened schedules or changed safety margins. These measurements do not establish any effect on stripe frequency or transport.
