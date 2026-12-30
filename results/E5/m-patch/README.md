# E5 · M patch ladder · In progress

[Study plan](PLAN.md) · [Initial preflight](preflight.md) · [Frozen source](https://github.com/spolu/tokamak/commit/0167f7a7b1391168701fc8b61d02308edd2d00f5)

## 30 December · Matched fixed monitors through 240,000 targets

**Native reduced one-step error on every validation run at each of the first three trained monitors. The fourth-step comparison remains close and changes direction.** These are 256 fixed validation origins per model and checkpoint, not full validation or autonomous physical checks.

| Targets | Reset 222 / 111 | Native change | Four-step 222 / 111 | Native change | +8 µs 222 / 111 | Native change |
|---:|---:|---:|---:|---:|---:|---:|
| 80k | .024785 / .021941 | −11.47% | .065966 / .063344 | −3.97% | .108949 / .107306 | −1.51% |
| 160k | .016895 / .013404 | −20.66% | .047150 / .046299 | −1.80% | .080532 / .083755 | +4.00% |
| 240k | .013450 / .010394 | −22.72% | .042582 / .039904 | −6.29% | .075847 / .075628 | −0.29% |

222 denotes 2×2×2 patching; 111 denotes native cells. At 240k targets native had lower reset, four-step mean and fourth-step MSE on 16, 12 and 10 of 16 runs respectively. Optimizer time on eight H100s: 2,965 s native vs 1,693 s patched (1.75×). These comparisons match training exposure, not compute. Same simulations and fixed origins across checkpoints; counts are not independent replications.

## 30 December · First matched monitor · 80,000 targets

**At 10,000 updates the fully unpatched model has lower one-step MSE on all 16 validation simulations. The advantage shrinks at +8 µs, where only eight simulations improve.** No trained full validation or autonomous density, heating or transport results yet.

| Fixed validation monitor | 2×2×2 | 1×1×1 | Native change | Native lower |
|---|---:|---:|---:|---:|
| Reset, +2 µs | .024785 | .021941 | −11.47% | 16/16 |
| Four-step mean | .065966 | .063344 | −3.97% | 11/16 |
| Fourth step, +8 µs | .108949 | .107306 | −1.51% | 8/16 |

Same 16 fixed origins per simulation, standardized MSE, equally weighted simulations and fields. Negative changes favor native. Same physical B8, four-frame history, one-step MSE and startup-weighted targets. One seed per fit. Shape-dependent initializations differ; even before training the reset monitors were 1.3848 patched and 1.1511 native. At this exposure, native used 987.2 optimizer seconds versus 563.5 patched on eight H100s each. This is not a compute-matched comparison or evidence of improved physical validity.

## Replacement admission

The first sequential worker stopped before production. A new 28-hour worker passed all three probes, including exact next-update recovery. Production started with 2×2×2 at 14:48 CET. The controller now checks each complete fit against the actual remaining lease before starting it, instead of rejecting the whole sequence on an aggregate projection. No changes to training schedules, safety margins per fit or scientific gates.

| Fit | Probe targets/s | Eval frames/s | Projected optimizer h | At 15:03 CET |
|---|---:|---:|---:|---|
| 2×2×2 | 145.04 | 2,166.24 | 6.13 | Training |
| 1×2×2 | 136.54 | 1,160.95 | 6.51 | Queued second |
| 1×1×2 | 118.11 | 598.10 | 7.53 | Queued third |
| 1×1×1 | 80.92 | 321.98 | 10.98 | Training on dedicated node |

The three-fit sequence projected 24.81 h including allowances against 27.53 h remaining, with a further ten-minute admission margin. The dedicated node runs concurrently. These are timed probe estimates, not completed training durations.
