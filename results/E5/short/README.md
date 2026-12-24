# E5 follow-up · Shorter XXL training

**Question:** does finishing cosine decay earlier improve autonomous physics, or merely reduce forecast skill? Compare a fresh 1M-target schedule against both the [XXL 1.6M endpoint](../endpoints/README.md) and its 1M checkpoint. Never resume the longer schedule or pick a duration by its physics score.

**Launched 24 December 2026 at 14:34:48 CET.** [Training revision](https://github.com/spolu/tokamak/commit/7e58071ce975a1f5208ef13ae6ea8c11d8582854). Both H100s passed preflight: 36.47 targets/s, 77.94 evaluation predictions/s, 12.43 seconds for a synchronized save and readback. BF16 versus FP32 gradient cosine 0.999990. Next update reproduced exactly after restore. The new fit also reproduced all three initial validation monitor scores exactly. At that rate the optimizer alone takes about 7.6 hours, excluding scores and physics. The [retrospective diagnostics](../losses/README.md) use the old 1.6M run, not this fit.

## 400k targets · 100,000 updates · fixed monitors

**The short schedule now has lower reset error in every training and validation run on the monitor.** At +8 µs it wins 13/16 validation cases. The full 400k validation is pending.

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

[![Matched training and validation monitors](progress.png)](progress.png)

[Scores](progress.csv) · [Reducer and plot](compare.py). Each monitor uses 16 fixed origins per run, with equal run weights in train220 units. Compare only at the same target count and on the same scoring support. The CSV includes initialization; the plot starts at 40k. The original 1.6M schedule uses 8,000 warmup updates versus 5,000 here. All 25 planned draw intervals match. Run `python -m results.E5.short.compare` from the repository root with Matplotlib installed to replot the public table.

## Design

- **One fit:** FAFT zero-shift XXL, 95,958,088 parameters, context four, seed 17. Same 220 training runs, train-only scales, geometry, controls, frame-zero policy, global batch four and one-step native-moment MSE. No new penalty in this fit. No sealed tests.
- **Schedule:** 1,000,000 sampled targets, 250,000 updates. Warm up for 5,000 updates to 0.0003; cosine decay to 0.00003. Same AdamW and ordered seed-17 stream as the first 1M targets of XXL 1.6M. The full draw plan covers 179,805/180,783 distinct targets and 656/660 padded targets. Do not rebalance. Two H100 SXMs with two examples per rank rather than four ranks of one. This can change floating-point reduction order.
- **Controls:** CPU draw fingerprints, exact startup histories, initialization, BF16 parity, memory, throughput, save/readback and exact next-update recovery must pass before fresh training. Keep the original monitors and checkpoints every 10k updates, full validation every 50k, and E5 three-score early stop. Report the actual terminal checkpoint and the minimum full reset checkpoint separately.
- **Readout:** full terminal training and validation reset, four-step errors, 16 uninterrupted cold and 16 warm trajectories, power, positivity, spatial profiles, signed transport, shaping, ion-temperature hole and the retrospective warm correction MSE. The two XL schedules show that lower reset error can coexist with worse cold transport. Require the original physical tests; do not trade a failed check for a better loss. Compare matched cases and report missing support.
- **Infrastructure:** one isolated two-GPU node and one stop-only watchdog. No retry, fallback machine or change to the running cold checkpoint study. Private root: `e5/short-01/xxl-1m/`. [Schedule](../../../e1/xxl_short.py) · [Original protocol](../PLAN.md).
