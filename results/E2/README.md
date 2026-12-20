# E2 · Spatial mixers, model size and training budget

**Closed 20 December 2026.** Freeze **FAFT zero-shift XL 1M** as the short-forecast reference and **L 1M** as the lower-cost alternative. This decision covers reset and four free steps only. [E3](../E3/PLAN.md) owns longer forecasts, spectral and boundary diagnostics, transport-based selection and three-seed confirmation.

[Frozen checkpoint manifest](checkpoints.json) · [400k vs 1M](../E2d/double/README.md) · [1M results](../E2d/big/README.md) · [Training curves](../E2d/big/curves.png) · [Error rise near 200k](../E2d/bump.md)

## Closeout · FAFT zero-shift

Full validation MSE, seed 17. Each fit used all its updates and selected the last checkpoint. The two budgets are independent schedules, not points along one run.

| Size | Parameters | 400k reset | 1M reset | 1M four-step mean | 1M +8 µs | 1M training GPU-min |
|---|---:|---:|---:|---:|---:|---:|
| M | 3,615,240 | 0.008769 | 0.006681 | 0.019769 | 0.035539 | 200.05 |
| L | 9,711,752 | 0.006875 | 0.005408 | 0.015931 | 0.028908 | 294.11 |
| XL | 28,049,704 | **0.005610** | **0.004933** | **0.013965** | **0.025428** | 605.65 |

XL at 1M reduced reset MSE by 8.78% versus L and 96.93% versus persistence. Training time includes optimizer updates, not scoring or transfers. M and L used H100 SXM; XL used H100 PCIe. The size trend does not establish a compute-optimal scaling law.

XL's full reset MSE fell at every successive evaluation on the 1M schedule. From 800k to 1M, training MSE fell 31% but validation MSE fell only 2.9%. The widening gap suggests diminishing returns. It does not show a validation reversal, and the [rollout error](../E2d/bump.md) was not monotonic.

The manifest pins **14 selected checkpoints** by logical key, byte count, SHA-256 and training revision. It includes the reused E1 reference once. The stopped **Axial-T XL** has no 200k full evaluation or final selection and is excluded. No test cases were used. The four [illustrative replays](eddies.md) do not replace E3's full validation panel.

## Architecture decision

**Use FAFT zero-shift for future experiments.** At 200k examples, it cut next-frame validation MSE by **28.6%** versus the 3.62M Axial-T. It improved all nine fields and all 16 validation runs. The shift itself showed no consistent advantage. Here `faft-zero` means FAFT zero-shift (Δ = 0); `faft` and the original FAFT label still denote the shifted model. Both retain endpoint connections on closed lines only.

[Axial-T S/M/L/XL vs compute](axial-compute.png) · [Field comparison](spatial.png) · [Loss vs examples](examples.png) · [Loss vs training time](minutes.png) · [Frozen design](PLAN.md) · [E1 reference](../E1/closeout.md)

## Spatial mixers · 200k examples · full validation

All six models use four observed frames, physical batch 4 and next-frame training only. Each saw the same targets in the same order: 50,000 AdamW updates, seed 17. The last checkpoint also minimized full reset validation MSE for each model across 40k, 100k and 200k. No sealed tests.

| Model | Reset train | Reset validation | Four-step mean | +8 µs alone | M1 corr. | RMS retained | GPU-min |
|---|---:|---:|---:|---:|---:|---:|---:|
| Axial-T 3.62M | 0.015250 | 0.015903 | 0.039492 | 0.064284 | 0.894 | 89.0% | 52.30 |
| Local-T | 0.018536 | 0.019405 | 0.043422 | 0.066850 | 0.868 | 88.8% | 46.41 |
| FNO-T | 0.026765 | 0.027746 | 0.051379 | 0.072931 | 0.806 | 81.7% | 25.70 |
| AFNO-T | 0.016067 | 0.016943 | 0.040969 | 0.065616 | 0.891 | 89.3% | 38.16 |
| FAFT zero-shift | 0.010593 | 0.011361 | **0.031680** | **0.054472** | 0.931 | 93.4% | 39.83 |
| FAFT | 0.010604 | **0.011347** | 0.031831 | 0.055029 | 0.931 | 93.5% | 39.93 |

Reset: +2 µs on 12,144 origins. Four-step: 12,096 origins, feeding predictions back without future measurements. Average standardized MSE over cells and fields within each run, then weight all 16 runs equally. Correlation and retained RMS refer to electron M1 fluctuations about the binormal mean at reset.

- **FAFT vs Axial-T:** 28.65% lower reset error (16/16 runs), 19.40% lower four-step mean (16/16) and 14.40% lower fourth-step error (15/16). Matched persistence scored 0.160757 at reset. FAFT beat it by 92.94%.
- **Where the gain came from:** electron M1 accounted for 84.82% of the reset improvement. Its MSE fell from 0.10753 to 0.07275. Splitting error by spatial structure instead, fluctuations accounted for 97.57% of the improvement and the binormal mean for the rest. FAFT still underpredicted fluctuation RMS in all nine fields.
- **Shift control:** the analytical shift reduced reset error by 0.12% (11/16 wins) but increased the four-step mean by 0.47% (6/16) and fourth-step error by 1.02% (5/16). Its 3.96% fourth-step advantage at 40k had already reversed at 100k. One seed cannot resolve small differences reliably.
- **Local vs global:** Axial-T reduced reset error by 18.05% relative to Local-T, winning all 16 runs. FAFT cut it by 41.52% relative to Local-T. Six local blocks still propagate information beyond the immediate neighborhood. This comparison tests direct long-range connections, not physical nonlocality.
- **Fourier controls:** AFNO-T came closest to Axial-T among the two 3D Fourier mixers but lost on reset in all 16 runs. FNO-T trained fastest, yet had the highest reset error and retained the least electron M1 fluctuation amplitude.

[![Change in reset and fourth-step validation MSE by field, relative to Axial-T](spatial.png)](spatial.png)

These are short forecasts, not transport measurements. At +8 µs the input still contains one observed frame. The first forecast with an entirely generated input would be +10 µs. This table does not establish long-run stability or heat and particle flux fidelity.

## Axial-T S/M/L/XL · compute vs time

**Closed · 19 December 2026.** All four widths finished 200k training targets. We stopped Axial-T XL during its last full evaluation at the user's request. Its 200k checkpoint and fixed-window scores are verified, but no 200k full score or final selection exists for XL. The last full comparison across widths is at 100k. The top row measures estimated training arithmetic; the bottom row measures elapsed training time. Both use the same checkpoints.

[![Axial-T S, M, L and XL: validation and training errors by estimated training FLOPs and measured H100 minutes](axial-compute.png)](axial-compute.png)

**The budget changes the comparison.** At 96k targets, XL beat L on fixed-window reset MSE (0.015206 vs 0.017746). At a 100 PFLOP budget, L scored **0.013502** after 160k targets (99.05 PFLOP), versus **0.020840** for XL after 56k (99.69 PFLOP). L had 35.2% less error but took 50.46 vs 28.67 training minutes. These are the last measured windows below the cap, not interpolated values or separately tuned schedules.

| Size | Width | Parameters | GFLOP/target | Targets plotted | Cumulative PFLOP |
|---|---:|---:|---:|---:|---:|
| S | 96 | 924,648 | 57.30 | 200k | 11.46 |
| M | 192 | 3,618,696 | 224.67 | 200k | 44.93 |
| L | 320 | 9,963,272 | 619.06 | 200k | 123.81 |
| XL | 544 | 28,635,688 | 1,780.12 | 200k | 356.02 |

[Compute estimate](curves.py): multiply the number of training targets by useful forward and backward matrix FLOPs per target. Count two FLOPs per multiply-add. Include the encoders, all three spatial attention calls even though they share weights, causal temporal attention, feed-forward layers and latest-frame decoder. Exclude elementwise operations, optimizer work, kernel overhead and evaluation. These are estimates, not device counters. Training minutes include optimizer updates but exclude evaluation and transfers. M used H100 PCIe; S, L and XL used H100 SXM.

## Axial-T scaling · 40k examples · full validation

At 40k, reset MSE fell with width. XL reduced it by 19.48% vs the 3.62M reference but used almost twice the training time. At the same example count the original shifted FAFT beat XL by 4.05% on reset (15/16 runs), using 7.99 vs 20.47 training minutes on the same GPU type.

| Axial-T parameters | Reset train | Reset validation | Four-step mean | +8 µs alone | M1 corr. | RMS retained | GPU-min |
|---|---:|---:|---:|---:|---:|---:|---:|
| Axial-T 0.92M | 0.040844 | 0.039137 | 0.072331 | 0.103438 | 0.731 | 71.8% | 5.23 |
| Axial-T 3.62M | 0.032080 | 0.030913 | 0.069214 | 0.108249 | 0.792 | 78.4% | 10.45 |
| Axial-T 9.96M | 0.028380 | 0.027430 | 0.062734 | 0.097901 | 0.819 | 77.6% | 12.61 |
| Axial-T 28.64M | 0.025573 | **0.024891** | **0.058690** | **0.092690** | 0.833 | 80.3% | 20.47 |

## Axial-T scaling · 100k examples · full validation

XL beat L on all three metrics in all 16 runs: 15.41% lower reset MSE, 14.36% lower four-step mean and 13.21% lower fourth-step error. At the same example count FAFT zero-shift had 5.65% higher reset MSE than XL but 2.46% lower fourth-step error, using 19.96 vs 51.19 training minutes. These results use the original 200k schedule, not the [million-target run](../E2d/big/PLAN.md).

| Axial-T parameters | Reset train | Reset validation | Four-step mean | +8 µs alone | M1 corr. | RMS retained | GPU-min |
|---|---:|---:|---:|---:|---:|---:|---:|
| Axial-T 0.92M | 0.027884 | 0.026987 | 0.058329 | 0.088329 | 0.812 | 80.4% | 13.11 |
| Axial-T 3.62M | 0.020343 | 0.020136 | 0.048565 | 0.077588 | 0.862 | 86.5% | 26.15 |
| Axial-T 9.96M | 0.016155 | 0.016487 | 0.044346 | 0.074672 | 0.890 | 89.2% | 31.56 |
| Axial-T 28.64M | 0.013281 | **0.013945** | **0.037978** | **0.064811** | 0.909 | 90.6% | 51.19 |

## Axial-T scaling · 200k examples · fixed windows

All four rows below use the same 256 validation windows per task. XL had the lowest errors but used 2.88× the estimated training FLOPs of L. Do not mix the XL monitor with the other models’ full scores.

| Size | Reset validation | Four-step mean | +8 µs alone | GPU-min |
|---|---:|---:|---:|---:|
| Axial-T 0.92M | 0.022846 | 0.049669 | 0.076117 | 26.20 |
| Axial-T 3.62M | 0.016431 | 0.038651 | 0.062254 | 52.30 |
| Axial-T 9.96M | 0.012634 | 0.030650 | 0.050744 | 63.05 |
| Axial-T 28.64M | **0.010063** | **0.025600** | **0.044482** | 102.33 |

## Axial-T scaling · 200k examples · full validation

L beat M on all three metrics in all 16 validation runs. Against FAFT zero-shift, L had 7.41% higher reset MSE but 5.00% lower fourth-step error. XL is absent here because its final full evaluation was interrupted.

| Axial-T parameters | Reset train | Reset validation | Four-step mean | +8 µs alone | M1 corr. | RMS retained | GPU-min |
|---|---:|---:|---:|---:|---:|---:|---:|
| Axial-T 0.92M | 0.022756 | 0.022433 | 0.049955 | 0.077064 | 0.846 | 85.6% | 26.20 |
| Axial-T 3.62M | 0.015250 | 0.015903 | 0.039492 | 0.064284 | 0.894 | 89.0% | 52.30 |
| Axial-T 9.96M | 0.010789 | **0.012202** | **0.031126** | **0.051750** | 0.921 | 91.6% | 63.05 |

[![Training and validation error by sampled examples](examples.png)](examples.png)

## Training cost · 200k examples · full validation

Completed fits only. Training time includes sampling and optimizer updates, not setup, scoring or artifact transfers. Peak is the allocator high-water mark including resident panels. The reused 3.62M Axial-T ran on H100 PCIe; new models ran on H100 SXM. Timing differences against the reference do not isolate architecture.

| Model | Training GPU-min | Examples/s | Peak GiB |
|---|---:|---:|---:|
| Axial-T 0.92M | 26.20 | 127.22 | 19.95 |
| Axial-T 3.62M | 52.30 | 63.74 | 21.20 |
| Axial-T 9.96M | 63.05 | 52.87 | 23.03 |
| Local-T | 46.41 | 71.82 | 21.22 |
| FNO-T | 25.70 | 129.72 | 20.15 |
| AFNO-T | 38.16 | 87.35 | 21.55 |
| FAFT zero-shift | 39.83 | 83.69 | 20.74 |
| FAFT | 39.93 | 83.47 | 20.74 |

## Same training budget · 25 GPU-minutes

Last fixed-window measurement at or below 25 minutes, not the best. This is the largest whole-minute budget shared by every model. All curves have a later measurement above the cutoff. The 4k interval leaves some time unused. No interpolation.

| Model | Examples | GPU-min | Reset validation | Four-step mean | +8 µs alone |
|---|---:|---:|---:|---:|---:|
| Axial-T 0.92M | 188k | 24.61 | 0.022999 | 0.049948 | 0.077024 |
| Axial-T 3.62M | 92k | 24.06 | 0.022933 | 0.057888 | 0.096410 |
| Axial-T 9.96M | 76k | 24.00 | 0.019808 | 0.048012 | 0.077833 |
| Axial-T 28.64M | 48k | 24.57 | 0.022335 | 0.055159 | 0.090445 |
| Local-T | 104k | 24.18 | 0.024854 | 0.053043 | 0.080663 |
| FNO-T | 192k | 24.67 | 0.028346 | 0.051618 | 0.073431 |
| AFNO-T | 128k | 24.45 | 0.020453 | 0.046040 | 0.072303 |
| FAFT zero-shift | 124k | 24.72 | 0.013956 | 0.038774 | 0.067158 |
| FAFT | 124k | 24.78 | **0.013907** | **0.038316** | **0.066044** |

The FAFT variants lead on all three metrics at this time budget. Within Axial-T, 9.96M has the lowest reset and mean errors; the smallest has the lowest fourth-step error. The fixed validation windows sample 16 origins per run, so individual points can fluctuate more than full scores.

[![The same checkpoints by H100 training minutes](minutes.png)](minutes.png)

## Evidence and reproduction

- [Losses · 485 measured records](losses.csv): fixed windows and full scores. Initialization is omitted on logarithmic axes. XL has 51 monitor and two full records.
- [Field results](fields.csv): full validation only. Profile and fluctuation MSE add to reset MSE. Retained RMS divides mean predicted fluctuation RMS across runs by mean target fluctuation RMS. The four free leads use their own common origins.
- [Paired results](pairs.csv): wins count runs with strictly lower MSE for the candidate. Fraction lower = 1 − candidate / baseline, using aggregate MSEs.
- [Training code](https://github.com/spolu/tokamak/tree/99fd7a71faf399b70070cc15c0978628fda01347/e1) · [40k and 100k spatial results, 10 and 20 minute comparisons](https://github.com/spolu/tokamak/tree/7ac45f20b4c1b7d6609155eff23eb0c9b53c4fdd/results/E2). Verified matching input markers, scales, schedules, sampler states and score digests. Verified 359 outputs each for seven completed fits and 355 for the stopped XL fit, including 400 recovery checkpoints in total. XL has no final full score or selection. Independently verified removal of all three GPU nodes, the watchdog and their disks, addresses, security groups and temporary watchdog credentials. Estimated leases €55.16 before tax and storage; excludes the reused M and later schedules.
- Rebuild from the CSVs with `uv run --no-project --with matplotlib==3.11.2 results/E2/curves.py` and `uv run --no-project --with matplotlib==3.11.2 results/E2/spatial.py`.
