# XXL 1.6M loss sweep · two-GPU checks

**24 December 2026.** [Training revision](https://github.com/spolu/tokamak/commit/4dd5822b899f95e6276e3657d4d28d2b3a2de154). The [revised plan](README.md) keeps the 40k-target monitor, 200k-target full validation and terminal rollouts. No separate live physics grid.

## B · 80,000 targets

**Same metric, different training objectives.** Both models predict the same nine standardized fields. The [validation code](../../../e1/forecast/e5_run.py#L100-L141) squares both models' errors and weights each simulation equally. The percentage is the change in that common MSE, not a comparison of MAE with MSE. The fixed monitor uses 16 origins in each of 16 validation simulations. Full validation begins at 200k targets.

| Validation MSE ↓ | MSE training | MAE training | Change | MAE wins |
|---|---:|---:|---:|---:|
| Reset · +2 µs | 0.01605160 | 0.01287811 | −19.77% | 16/16 |
| Four-step mean | 0.05303771 | 0.04018694 | −24.23% | 15/16 |
| Fourth lead · +8 µs | 0.09656752 | 0.07388291 | −23.49% | 15/16 |

All nine field averages improved again on each metric. Electron M1 reset MSE fell 13.99%, accounting for 52.9% of the total reset improvement. This is 5% of the training budget, not evidence about long-run transport.

## B · first checkpoint at 40,000 targets

**MAE-trained XXL improved all three validation MSE metrics at 2.5% of the training budget.** The comparison uses the [archived MSE-trained XXL](../progress.csv) at the same 10,000 updates. These are fixed monitors (16 origins per simulation, 16 simulations), not full validation or autonomous physics. Each simulation has equal weight. Both fits used identical initial weights, ordered targets, training scales and schedules. The MAE fit used two ranks of two examples rather than four ranks of one.

| Validation MSE ↓ | MSE training | MAE training | Change | MAE wins |
|---|---:|---:|---:|---:|
| Reset · +2 µs | 0.02672092 | 0.02186943 | −18.16% | 16/16 |
| Four-step mean | 0.07626941 | 0.05763791 | −24.43% | 16/16 |
| Fourth lead · +8 µs | 0.12797115 | 0.09707550 | −24.14% | 15/16 |

All nine field averages improved on each metric. The first electron parallel velocity moment (M1) still dominates reset error. Its MSE fell only 6.3%, accounting for 23.5% of the aggregate reset improvement. The other eight fields improved by 29–56%. This is an early optimization result. The first full validation is at 200,000 targets; the endpoint rollouts will test whether transport and physical validity also improve.

| Field | Reset · MSE training | Reset · MAE training | Change |
|---|---:|---:|---:|
| Electron M0 | 0.00355356 | 0.00230810 | −35.05% |
| Ion M0 | 0.00532163 | 0.00376092 | −29.33% |
| Electron M1 | 0.16296437 | 0.15269334 | −6.30% |
| Ion M1 | 0.02577736 | 0.01316671 | −48.92% |
| Electron M2 parallel | 0.00498413 | 0.00238894 | −52.07% |
| Ion M2 parallel | 0.00831932 | 0.00574091 | −30.99% |
| Electron M2 perpendicular | 0.00596388 | 0.00259859 | −56.43% |
| Ion M2 perpendicular | 0.00868254 | 0.00444858 | −48.76% |
| Potential | 0.01492148 | 0.00971882 | −34.87% |

## A · RMSE stopped before training

Both ranks reported `ValueError: Nonfinite parity check`. This happened **before the first optimizer update**. It is not evidence that training diverged. The [probe](../../../e1/forecast/e5_probe.py) compares an FP32 reference on four examples with BF16 distributed gradients on two ranks. Rank zero broadcasts four numbers: the two losses, relative loss difference and gradient cosine. Both ranks check the same numbers. The failed run did not record which number was nonfinite.

- Verified the seven off-node objects and their digests. The four input records (scales, persistence, calibration and draw manifest) match B byte for byte. The worker and guard, both disks, both temporary IPs and both security groups were independently verified absent. Watchdog credentials revoked. Estimated lease cost €1.58 before tax and persistent storage.
- The [earlier eight-GPU preflight](preflight.md) used the same two-rank RMSE layout. FP32 loss **1.05813658**, BF16 loss **1.05809748**, gradient cosine **0.999989**. The first 100 timed updates and exact restart passed there.
- Reconstructed the fixed four **training** examples from version-checked field ranges and verified geometry and indices. The targets were frames 1, 2, 3 and 92 at train220 roster offsets 0, 7, 17 and 31. The 14 real snapshots include all three padded contexts. All standardized inputs and targets were finite.
- CPU FP32 diagnostic, one example at a time, no optimizer: mean RMSE **1.05813670**. All four forward outputs and parameter gradients were finite. The lowest individual field RMSE was **0.4783**, far from the smoothing scale of 10⁻⁶. The ARM CPU used seed 17 but did **not** reproduce the GPU host's initialization byte for byte. This check is not a GPU parity result.

The failure remains unexplained. Neither a hardware fault nor an unstable loss follows from the trace. A [failure-only diagnostic](../../../e1/xxl_parity.py) can report the original four values, nonfinite gradient counts, first affected parameter and FP64 norms if a future probe fails. It never repeats a forward pass, changes the thresholds or suppresses the failure. It is not installed on B or C. [Tests](../../../e1/tests/test_xxl_parity.py).

### RMSE replacement

One [replacement](https://github.com/spolu/tokamak/commit/3b3937bc055e62e7030af96ef50e9d0c6d12e9c0) queued at 17:29 CET, behind C. Its preflight adds failure reporting only. Training code, parity thresholds, data and optimizer schedule are unchanged. The two RMSE attempts share the original time and cost limits. No production RMSE result yet.

## B · MAE passed admission

The two-H100 pair trained at **36.80 targets/s** over 100 timed probe steps and scored at **77.91 BF16 predictions/s**. Checkpoint save and readback took 14.13 s. Loss difference vs FP32: **0.00719%**; gradient cosine **0.999979**. The next update matched exactly after restore. A fresh process started production at 16:53 CET. All run-level step-zero validation errors matched the archived XXL 1.6M MSE model. Compare only like-for-like validation MSE, never raw optimizer losses.

## C · Relative L2 awaiting capacity

The original dispatcher halted after A failed. A new watcher for the unclaimed C fit started at 17:04 CET. It retains the original input, code, parity, cost and deadline checks. No fit or lease counts as started while waiting for stock.
