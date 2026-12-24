# XXL loss ablation · first admission check

**24 December 2026 · no production training.** Two FP32 evaluators would need **28.20 hours** for the checkpoint grid. Only **23.06 hours** remained to the workload cutoff. The controller rejected the run before sending a training permit. No optimizer state from this check will enter a fit. These timings do not rank the losses.

The controller verified all 10 private preflight objects (3,455,434,807 bytes). At 15:15 CET independent checks confirmed removal of the worker, shutdown watchdog, both volumes, both temporary IPs and both security groups. The watchdog identity was revoked. **Estimated lease cost: €7.65** before tax and persistent storage, not a final invoice.

## Measured on one 8×H100 SXM node

[Source at launch](https://github.com/spolu/tokamak/tree/1fe39e828a1b9214bbaf20eddebf933269a7c448). Staged and verified the same 220 fitting and 16 validation records as E5. Training scales, persistence scores, calibration and the ordered draw stream matched the archived reference. The three pairs ran the same phases concurrently. Each pair used two examples per GPU, eight warmup updates and 100 timed updates, then 17,600 BF16 forward predictions on **training** windows. Each saved and read back a disposable checkpoint and reproduced the next optimizer update exactly.

| Objective | Targets/s | BF16 predictions/s | Save + readback (s) | Loss difference vs FP32 | Gradient cosine |
|---|---:|---:|---:|---:|---:|
| A · RMSE | 36.617 | 77.581 | 35.355 | 0.00370% | 0.999989 |
| B · MAE | 36.793 | 77.910 | 38.576 | 0.00719% | 0.999979 |
| C · Relative L2 | 36.700 | 78.290 | 37.253 | 0.01455% | 0.999983 |

The parity reference used one GPU and all four examples in FP32, including the three padded histories. Each pair used its own objective for both sides of that comparison. Peak allocation during the timed phases reached 7.845 GiB per training GPU. The two dedicated evaluators measured **8.890 and 8.919 FP32 frames/s**, each on 128 timed single-trajectory predictions with a periodic history reset. These are short probes, not measured end-to-end rollout times.

## Where the time goes

- **Training path: 16.20 h estimated.** Includes monitors, full validation, a terminal training scan, saves and a 20% validation timing margin. The slowest pair determines elapsed time.
- **Evaluation path: 28.20 h estimated.** 120 checkpoint panels, 60 per evaluator. Budget 12,640 cold + 1,600 warm predictions per panel and 90 seconds for restoration, diagnostics and I/O. Use the slower evaluator. This estimate conservatively charges the terminal panels for full inference even though they reuse endpoint trajectories.
- **Admission: 30.20 h estimated.** Take the longer path plus two hours for remaining overhead. The controller also requires ten minutes of headroom. It stopped with `RuntimeError: observed throughput outside remaining lease`.

Reproduce the timing estimates from the repository root, using the rounded rates above:

```python
from results.E5.norms.estimate import Timing, estimate

pairs = [Timing(36.617, 77.581, 35.355), Timing(36.793, 77.910, 38.576),
         Timing(36.700, 78.290, 37.253)]
for helpers in (False, True):
    print(estimate(pairs, [8.890, 8.919], helpers=helpers))
```

### Scheduling alternative · not run

Keep two evaluators live during training. After all three pairs finish, let the six freed GPUs join the same queue of unscored checkpoints. No change to training, checkpoint cadence, trajectory arithmetic, validation cases or metrics. Never score a panel twice.

At these rates the [offline queue model](estimate.py) projects **21.49 hours after admission**, including the two-hour allowance, versus 30.55 hours when only two GPUs serve the queue and wait for the first checkpoint. This assumes comparable per-GPU rates during catch-up. Eight simultaneous evaluators, shared I/O and terminal overhead have not been benchmarked. A new attempt requires separate approval and a fresh admission decision.
