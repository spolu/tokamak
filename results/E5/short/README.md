# E5 follow-up · Shorter XXL training

**XXL 1M beats the 1M checkpoint of the longer schedule but not its endpoint.** Finishing cosine decay earlier reduces +8 µs validation error by 51.5% at matched exposure. Training XXL for 1.6M instead yields a further 16.5% reduction relative to the short endpoint. Both comparisons hold in all 16 cases for reset, four-step mean and fourth-step MSE.

| Full validation · train220 units | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| Original XXL at 1M of 1.6M | 0.004193 | 0.017610 | 0.036688 | 17.53 |
| **Fresh XXL 1M** | **0.003307** | **0.009588** | **0.017793** | **15.14** |
| [Original XXL at 1.6M](../endpoints/README.md) | 0.002887 | 0.008028 | 0.014851 | 28.06 |

The short endpoint uses **46% fewer optimizer GPU-hours** than the long endpoint, with 14.6% / 19.4% / 19.8% higher errors. It takes slightly longer in wall time: 7.57 hours of updates on two H100s versus 7.02 hours on four. These are measured update times, not total leases. The different rank layouts can also affect the reduction order. This one-seed comparison does not locate an optimal training duration.

## Autonomous physics · final

**Keep XXL 1.6M as the reference.** All 32 new trajectories finished. Shortening the schedule improves warm separatrix flux error but worsens cold transport, temperature fluctuation power and profile coverage. Neither model qualifies under the whole-grid screen. [Full physics comparison](physics/README.md) · [Per-case transport](physics/cases.png) · [Ion temperature](physics/holes.png)

The fresh fit completed all 250,000 updates. The terminal checkpoint also minimized full reset validation MSE. Full training MSE was **0.002976** over 173,963 origins, versus 0.003307 on validation (1.11×). The original 1.6M endpoint had 0.002491 / 0.002887 (1.16×). Both training and validation errors are lower at 1.6M, despite the larger gap.

**Closed 25 December 2026 at 00:11 CET.** All 634 private objects verified, including 25 recovery checkpoints. The worker, watchdog, both dedicated disks, temporary IPs, security groups and watchdog credentials were independently verified absent. Estimated leases €67.56 worker + €0.53 watchdog = **€68.09**, excluding storage and tax. Monitoring lost connectivity during the run, but the verified training record has no missing updates.

## Full validation history

| Targets | Reset | Four-step | +8 µs | Short vs longer schedule at same exposure, % (reset / four / +8) |
|---|---:|---:|---:|---:|
| 200k | 0.009537 | 0.040034 | 0.078303 | −5.39 / −3.67 / −2.92 |
| 400k | 0.006202 | 0.023470 | 0.045723 | −8.20 / −9.44 / −9.42 |
| 600k | 0.004874 | 0.022968 | 0.049624 | −17.10 / −14.59 / −11.49 |
| 800k | 0.003658 | 0.012222 | 0.024357 | −19.37 / −19.63 / −17.07 |
| 1M | 0.003307 | 0.009588 | 0.017793 | −21.13 / −45.55 / −51.50 |

Reset MSE falls at all five evaluations; +8 µs error rises 8.5% from 400k to 600k before recovering. The large final matched-exposure gap partly reflects the [original model's 1M spike](../progress.md): its +8 µs error rose 24.9% from 800k while the short model's fell 27.0%. Electron M1 contributes 83.0% of the net +8 µs gain at matched exposure. All nine field averages improve at matched exposure and all nine favor the longer model at the two endpoints.

[![Matched training and validation monitors and full scores](progress.png)](progress.png)

[Scores](progress.csv) · [Reducer and plot](compare.py). The chart stops at the last matched exposure, not at the original 1.6M endpoint. Lines show fixed monitors; dots show full scores. All results are in train220 units.

**Launched 24 December 2026 at 14:34:48 CET.** [Training revision](https://github.com/spolu/tokamak/commit/7e58071ce975a1f5208ef13ae6ea8c11d8582854). Both H100s passed preflight: 36.47 targets/s, 77.94 evaluation predictions/s, 12.43 seconds for a synchronized save and readback. BF16 versus FP32 gradient cosine 0.999990. Next update reproduced exactly after restore. The new fit also reproduced all three initial validation monitor scores exactly. At that rate the optimizer alone takes about 7.6 hours, excluding scores and physics. The [retrospective diagnostics](../losses/README.md) use the old 1.6M run, not this fit.

## Second full validation · 400k targets · 100,000 updates

**The shorter schedule improves all three full validation averages at matched exposure.** It lowers reset MSE in all 16 cases and all nine fields. Electron M1 accounts for 76.5% of the net reset improvement and 75.2% of the +8 µs improvement. At +8 µs eight field averages improve; the electron parallel second moment worsens slightly. Neither schedule has finished its cosine decay at this comparison point.

| Full validation at 400k | XXL 1M | XXL 1.6M at 400k | Change | Short wins |
|---|---:|---:|---:|---:|
| Reset · +2 µs | 0.006202 | 0.006756 | −8.20% | 16/16 |
| Four-step mean | 0.023470 | 0.025917 | −9.44% | 13/16 |
| Fourth step · +8 µs | 0.045723 | 0.050475 | −9.42% | 13/16 |

**Both schedules show a jump on the fixed monitor from 480k to 520k.** The short schedule's reset MSE rises 3.9%, but its +8 µs error rises **61.4%** (0.03932 → 0.06346). The 1.6M schedule's +8 µs error rises **53.4%** (0.04331 → 0.06645). Electron M1 contributes 85.0% and 88.5% of the respective net increases. For the shorter schedule the mean loss over the preceding 10,000 optimizer updates falls from 0.005776 to 0.005318 and the maximum logged gradient norm falls from 0.250 to 0.128. The two fits share the same ordered draws but different learning rates. The coincidence does not identify a cause.

At 520k the short schedule retains lower monitor errors than the reference by 16.7% on reset, 9.8% on the four-step mean and 4.5% at +8 µs.

## 400k fixed monitors

The short schedule has lower monitor reset error in every training and validation run at 400k. At +8 µs it wins 13/16 validation cases.

| Fixed monitor at 400k | XXL 1M | XXL 1.6M at 400k | Change | Short wins |
|---|---:|---:|---:|---:|
| Training reset | 0.006090 | 0.006705 | −9.17% | 220/220 |
| Validation reset | 0.006502 | 0.007191 | −9.58% | 16/16 |
| Four-step mean | 0.023683 | 0.026805 | −11.65% | 13/16 |
| Fourth step · +8 µs | 0.045805 | 0.051845 | −11.65% | 13/16 |

The rollout advantage fluctuates. The short schedule's +8 µs error was **11.1% higher** at 320k, **22.8% lower** at 360k and **11.6% lower** at 400k. From 320k to 360k its own error fell 11.0% while the longer schedule's rose 28.2%. Compare matched supports rather than extrapolating one checkpoint.

## First full validation · 200k targets · 50,000 updates

**The 1M schedule reduces reset error in all 16 cases** at matched exposure. Electron M1 supplies 68.6% of the net reset improvement. The four-step and fourth-step means also improve, with wins in 10 of 16 cases each. These are interim scores, not evidence of better autonomous physics.

| Full validation at 200k | XXL 1M | XXL 1.6M at 200k | Change | Short wins |
|---|---:|---:|---:|---:|
| Reset · +2 µs | 0.009537 | 0.010080 | −5.39% | 16/16 |
| Four-step mean | 0.040034 | 0.041558 | −3.67% | 10/16 |
| Fourth step · +8 µs | 0.078303 | 0.080662 | −2.92% | 10/16 |

Full scores cover 12,144 reset and 12,096 four-step origins. At 240k the **fixed monitor** still favors the short schedule by 3.17%, 3.05% and 1.86% respectively.

## Earlier monitors

Neither schedule consistently led early: the short schedule won all three validation averages at 40k and 120k but trailed at 80k and 160k.

| Fixed monitor at 160k | XXL 1M | XXL 1.6M at 160k | Change | Short wins |
|---|---:|---:|---:|---:|
| Training reset | 0.011662 | 0.011393 | +2.36% | 62/220 |
| Validation reset | 0.011631 | 0.011474 | +1.37% | 5/16 |
| Four-step mean | 0.044006 | 0.040933 | +7.51% | 2/16 |
| Fourth step · +8 µs | 0.085374 | 0.079274 | +7.70% | 3/16 |

Each monitor uses 16 fixed origins per run, with equal run weights in train220 units. Compare only at the same target count and on the same scoring support. The CSV includes initialization; the plot starts at 40k. The original 1.6M schedule uses 8,000 warmup updates versus 5,000 here. All 25 planned draw intervals match. Run `python -m results.E5.short.compare` from the repository root with Matplotlib installed to replot the public table.

## Design

- **One fit:** FAFT zero-shift XXL, 95,958,088 parameters, context four, seed 17. Same 220 training runs, train-only scales, geometry, controls, frame-zero policy, global batch four and one-step native-moment MSE. No new penalty in this fit. No sealed tests.
- **Schedule:** 1,000,000 sampled targets, 250,000 updates. Warm up for 5,000 updates to 0.0003; cosine decay to 0.00003. Same AdamW and ordered seed-17 stream as the first 1M targets of XXL 1.6M. The full draw plan covers 179,805/180,783 distinct targets and 656/660 padded targets. Do not rebalance. Two H100 SXMs with two examples per rank rather than four ranks of one. This can change floating-point reduction order.
- **Controls:** CPU draw fingerprints, exact startup histories, initialization, BF16 parity, memory, throughput, save/readback and exact next-update recovery must pass before fresh training. Keep the original monitors and checkpoints every 10k updates, full validation every 50k, and E5 three-score early stop. Report the actual terminal checkpoint and the minimum full reset checkpoint separately.
- **Readout:** full terminal training and validation reset, four-step errors, 16 uninterrupted cold and 16 warm trajectories, power, positivity, spatial profiles, signed transport, shaping, ion-temperature hole and the retrospective warm correction MSE. The two XL schedules show that lower reset error can coexist with worse cold transport. Require the original physical tests; do not trade a failed check for a better loss. Compare matched cases and report missing support.
- **Infrastructure:** one isolated two-GPU node and one stop-only watchdog. No retry, fallback machine or change to the running cold checkpoint study. Private root: `e5/short-01/xxl-1m/`. [Schedule](../../../e1/xxl_short.py) · [Original protocol](../PLAN.md).
