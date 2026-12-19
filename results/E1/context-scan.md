# E1 · Context length scan

Batch 4. All models see a suffix of the same 32 available input frames. [One-, two- and three-frame extension](short-context.md).

Context 32 stopped early by request after 153,600 logged examples. Its last checkpoint and fixed-window evaluation are at 152k. **100k is the last full evaluation shared by every setting.** No extrapolation or 200k score for 32.

![Context length by examples and measured H100 training time](context-scan.png)

[CSV](context-scan.csv) · [Plot code](scan_loss.py) · [Design and interim results](scans.md)

## 100k examples · all settings

Lowest validation MSE at 100k examples: **2** for reset, **8** for the four-step mean, **8** at +8 µs.

| Context | Train +2 | Valid +2 | Valid four-step mean | Valid +8 | Training GPU-min | Frames/s | Electron M1 corr. | Retained RMS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.023075 | 0.023020 | 0.052340 | 0.080492 | 18.13 | 91.91 | 0.842 | 84.2% |
| 2 | 0.020082 | 0.019861 | 0.048050 | 0.076700 | 17.44 | 95.58 | 0.864 | 86.7% |
| 3 | 0.020589 | 0.020371 | 0.050381 | 0.081330 | 21.79 | 76.50 | 0.861 | 87.1% |
| 4 | 0.020343 | 0.020136 | 0.048565 | 0.077588 | 26.15 | 63.74 | 0.862 | 86.5% |
| 8 | 0.020055 | 0.019890 | 0.047462 | 0.075369 | 43.58 | 38.24 | 0.865 | 86.8% |
| 16 | 0.020134 | 0.019998 | 0.049093 | 0.079507 | 72.54 | 22.98 | 0.864 | 86.4% |
| 32 | 0.019974 | 0.019912 | 0.048666 | 0.078234 | 132.53 | 12.58 | 0.865 | 86.9% |

## 200k examples · completed fits only

Lowest validation MSE at 200k examples: **8** for reset, **8** for the four-step mean, **8** at +8 µs.

| Context | Train +2 | Valid +2 | Valid four-step mean | Valid +8 | Training GPU-min | Frames/s | Electron M1 corr. | Retained RMS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.016912 | 0.017597 | 0.043448 | 0.069228 | 36.25 | 91.95 | 0.883 | 90.0% |
| 2 | 0.015231 | 0.015852 | 0.039397 | 0.063741 | 34.92 | 95.46 | 0.894 | 89.2% |
| 3 | 0.015488 | 0.016160 | 0.040063 | 0.064933 | 43.63 | 76.41 | 0.892 | 89.2% |
| 4 | 0.015250 | 0.015903 | 0.039492 | 0.064284 | 52.30 | 63.74 | 0.894 | 89.0% |
| 8 | 0.015139 | 0.015823 | 0.038959 | 0.062779 | 87.20 | 38.23 | 0.894 | 89.9% |
| 16 | 0.015113 | 0.015829 | 0.039343 | 0.063933 | 145.07 | 22.98 | 0.894 | 89.3% |

## Do extra observations help once feedback begins?

Full four-step panel at 200k examples. Each row makes four predictions starting from the same 12,096 origins; the +2 µs column therefore has different support from the reset score above. A length-L context still includes an observed dynamic frame for the first L predictions. Starting with prediction L+1, the dynamic inputs are entirely generated. Static inputs are always supplied.

| Context | +2 µs | +4 µs | +6 µs | +8 µs | Input-frame uses |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.017594 | 0.034694 | 0.052278 | 0.069228 | 200,000 |
| 2 | 0.015850 | 0.031035 | 0.046962 | 0.063741 | 400,000 |
| 3 | 0.016157 | 0.031487 | 0.047674 | 0.064933 | 600,000 |
| 4 | 0.015901 | 0.030841 | 0.046943 | 0.064284 | 800,000 |
| 8 | 0.015820 | 0.030769 | 0.046467 | 0.062779 | 1,600,000 |
| 16 | 0.015826 | 0.030798 | 0.046817 | 0.063933 | 3,200,000 |

Each completed model trained on the same 200,000 next-frame targets sampled with replacement from 26,102 origins, in 50,000 updates. Input-frame uses count every read of each history, not distinct observations.

- 1 → 2 frames: reset MSE -9.91%, +8 µs MSE -7.93% (10/16 runs lower), 0.96× the training time.
- 2 → 3 frames: reset MSE +1.94%, +8 µs MSE +1.87% (5/16 runs lower), 1.25× the training time.
- 3 → 4 frames: reset MSE -1.59%, +8 µs MSE -1.00% (11/16 runs lower), 1.20× the training time.
- 4 → 8 frames: reset MSE -0.50%, +8 µs MSE -2.34% (9/16 runs lower), 1.67× the training time.

One observation already contains signed momentum and potential. Two observations expose a time difference. A small gain from earlier history would not rule out unresolved kinetic memory. At one frame temporal attention has no choice of key, so its effective capacity also changes.

## Accounting

| Setting | Logged updates | Peak GiB | Selected at examples |
|---:|---:|---:|---:|
| 1 | 50,000 | 19.97 | 200,000 |
| 2 | 50,000 | 19.99 | 200,000 |
| 3 | 50,000 | 20.61 | 200,000 |
| 4 | 50,000 | 21.20 | 200,000 |
| 8 | 50,000 | 23.83 | 200,000 |
| 16 | 50,000 | 29.01 | 200,000 |
| 32 | 38,400 | 39.29 | Stopped · no selection |

Validation persistence on the same reset windows: 0.160757. Full evaluations at 40k, 100k and, for completed fits, 200k. Select the lowest full reset validation MSE, ties to earlier checkpoints. The tables always use the indicated checkpoint. Electron M1 correlation and predicted-to-true binormal fluctuation RMS are for full +2 µs validation. GPU time excludes setup, scoring and transfers. The CSV includes initialization; logarithmic plots omit it.

One seed, 16 runs in two held-out geometry groups. The same ordered draws, transforms and evaluation support within this scan; different supports between scans. Checked sampler states at 100k and for all completed fits at 200k. Checkpoint and score digests verified off-instance, all relevant workers and temporary resources independently confirmed deleted. No test cases used.

## Lease overrun and verification · 19 December 2026

The three short-context fits finished and stored their selections by 09:42 CET. The local coordinator lost connectivity. Guest shutdown timers put the instances in [billable standby](https://www.scaleway.com/en/docs/instances/faq/), not provider-level power-off. All three reservations and IPs were released by 17:44 CET. Combined reservation time was 29.01 hours versus 7.50 planned: an estimated €83.92, **€62.23 above plan**. The three matched 200k controls and the original scans cost €87.85; total campaign estimate €171.77 before tax, excluding persistent storage and the short disk-only tail. This is a rate-based estimate, not an invoice.

Only partial local console logs survived. All 1,077 stored objects were checked, including the complete update histories and 150 checkpoints checked against recorded SHA-256 digests. Initial transfers timed out or failed integrity checks. All three sets of checkpoints were verified in byte ranges against both the stored object checksums and the training-time SHA-256 digests before deletion. No fits were restarted. Future leases need provider-side termination independent of guest shutdown and of the local coordinator.
