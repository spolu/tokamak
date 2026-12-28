# E10-C8-X2 · Paused before the delayed-response test

**28 December 2026. C8 paused by request.** We stopped the eight-H100 host during the electron and control runs. No ion perturbation advanced, and no trajectory reached +32 µs. The [planned](PLAN.md) +18…32 µs comparison is **unresolved**, not a negative result.

## What we learned

The [interim measurements](INTERIM.md) cover the first seven common intervals, through +14 µs. Adding half the electron pressure drift to the evolving E×B difference reduced the phase loss in two intervals for negative triangularity and one for positive triangularity. It never helped both shapes in the same interval. At +14 µs the positive-triangularity mean signed phase separation was +4.23° versus −15.63° predicted. These are responses to the complete kinetic edits, not isolated pressure changes.

The [rotating representation](../phase/README.md) matters to FAFT. The [observational association](../replication/README.md) also appears directly in Gkeyll, without FAFT. Neither identifies a causal law. [X1](../x1/README.md) rejected the predicted immediate magnitude in these states. The training scan varies shape and heating between runs but lacks matched pressure interventions from the same turbulent state. That limits our ability to distinguish competing explanations. We did not test whether more diverse training would resolve them.

## What was saved

All 12 zero-update checks passed. Eight new evolution starts and 63 subsequent observations were saved. Last complete observations by branch:

| Shape | Electron + | Electron − | Control A0 | Control A1 | Ion ± |
|---|---:|---:|---:|---:|---|
| Negative δ | +18 µs | +18 µs | +16 µs | +18 µs | Preflight only |
| Positive δ | +14 µs | +14 µs | +14 µs | +14 µs | Preflight only |

We verified 168 private objects (1,125,745,625 bytes) under `e10/c8-x2-01/panel/`: 83 native diagnostics, 83 clock logs, runtime and preflight records. All matched storage checksums; 130 also matched independent live-host SHA-256 digests. We checked clocks, Runge–Kutta counts, starts and boundary traces. No terminal report, full placement replay or completion marker. These observations are not restartable kinetic states. No missing frames were filled or scored. [Methods](METHOD.md)

Scaleway confirmed deletion of the GPU host, independent watchdog, both dedicated volumes, IPs, security groups and temporary watchdog access. Estimated leases **€59.30** before tax, storage and transfer (€59.15 GPU host, €0.15 watchdog). The €310 cap is closed. No jobs remain scheduled.
