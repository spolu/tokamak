# E5 · Model size versus training duration

**[K and L: relative L2 with unit realizability](e5-kl/README.md)** · [Six predictors](e5-kl/physics/with-fd/summary.csv) · [Site errors](e5-kl/physics/with-fd/site-errors.md) · [Forecasts](e5-kl/progress.png) · [Transport and stability](e5-kl/physics/physics.png)

**[e5-ensemble: weights, stepwise predictions and trajectory statistics](e5-ensemble/README.md)** · [Three-page scorecard](e5-ensemble/TCV-ensemble.pdf) · [Site errors](e5-ensemble/site-errors.md) · [All 13 estimators](e5-ensemble/available.csv)

**[M222: A, F, G, H, I and the realizability sweep](m222/README.md)** · [Two-page scorecard](m222/TCV-M222.pdf) · [Eight-fit comparison table](m222/available.csv)

**[All 30 completed train220 fits: forecasts and physics](scorecard/README.md)** · [Four-page PDF](scorecard/TCV-E5.pdf) · [Full data table](scorecard/fits.csv) · [Cold and warm site errors](scorecard/site-errors.md) · [Overlap and realizability results](m-overlap/README.md)

**[All three physics endpoints](endpoints/README.md)** · [Flux by simulation](endpoints/cases.png) · [Physics across checkpoints](grid/README.md) · [1.6M comparison](physics/README.md) · [Training progress](progress.md) · [Validation curves](progress.png) · [Training vs validation](progress.md#training-vs-validation) · [Against XL 400k and 1M](vs-xl.png) · [Full and monitor scores](progress.csv)

At similar training cost, XXL 1.6M beats XL 3.2M on all three short forecasts and sustains at least half the archived separatrix flux in 16/16 cold final windows versus 9/16. Long XL predicts the best warm density and temperature profiles, but five cold runs reverse particle transport. None of the three passes the whole-grid screen.

**[Loss study closed · 25 December](norms/decision.md).** The three fits above used MSE. Use per-field relative L2 for scale-up. Keep MSE for scoring and the original XXL 1.6M as the cold transport benchmark. Relative L2 passed the warm screen but sustained at least half the final separatrix flux in only 9/16 cold cases.

**[XL batch comparison · 26 December](batch/README.md).** At 400k steps, relative L2 B8 reduced +8 µs MSE by 18.5% vs B4 with 48% more optimizer time. At equal exposure B4 led. Neither passed the [physical screen](batch/physics/README.md).

## Eight-H100 benchmark

**[Production launch · 23 December](launch.md)** — Train220 passed preflight and all three fits started. The measurements below are from the earlier train32 benchmark.

**23 December 2026 · All nine measurements passed.** The three jobs sustained **60.8, 60.6 and 62.4 targets/s** together. At those rates the [three-fit plan](PLAN.md) takes **19.5 hours and €495 in node compute**, down 28% from the initial 27.1 h / €686 estimate. This is a train220 projection, not a production run or a spending limit.

[Measurements](benchmark.csv) · [Probe source](../../e1/forecast/e5_probe.py) · [Calculator](estimate.py) · [Protocol](../../PROTOCOL.md#e5--model-size-versus-training-duration)

![Isolated training speed by GPU count and projected concurrent training, other work and paid idle time](benchmark.png)

## Measured on train32

One Scaleway H100-SXM-8-80G in Paris 2. Eight H100 80 GB HBM3 GPUs, NV18 between every pair. PyTorch 2.11.0+cu130, CUDA 13.0, NCCL 2.28.9, driver 580.196.07. [Source revision](https://github.com/spolu/tokamak/commit/96c0d5d991f8bbeeaa207d898a83f588bb3c96f9). We used only 27,126 real frames from the 32 verified training runs. No validation or test access, no production fit. We discarded all probe weights.

**Isolated throughput.** Discard eight warmup updates, then time 32 optimizer updates per configuration. Each global batch contains four targets regardless of GPU count.

| FAFT | 1 GPU | 2 GPUs | 4 GPUs | Speedup on 2 / 4 GPUs |
|---|---:|---:|---:|---:|
| XL · 28.0M parameters | 35.04 | 62.50 | 87.01 | 1.78× / 2.48× |
| XXL · 96.0M parameters | 19.99 | 36.85 | 63.67 | 1.84× / 3.19× |

**Concurrent throughput.** Run all three groups at once. After eight warmup updates each, time 100 full updates per group. Timings include host sampling, pinned transfers, BF16 forward/backward, gradient synchronization, AdamW and loss reduction. Report the slowest rank’s elapsed time and aggregate group rates, not rates per GPU.

| Schedule tested | GPUs | Targets/s | Scoring predictions/s | Save + readback | Peak allocation¹ |
|---|---:|---:|---:|---:|---:|
| XL · 1.6M | 0–1 | 60.85 | 154.26 | 4.75 s | 3.77 GiB |
| XL · 3.2M | 2–3 | 60.64 | 153.99 | 4.97 s | 3.77 GiB |
| XXL · 1.6M | 4–7 | 62.36 | 144.62 | 14.38 s | 4.91 GiB |

¹ Maximum PyTorch allocation across ranks after warmup, including concurrent scoring and restart checks. Not total device use. The highest isolated peak was 12.92 GiB (XXL, one GPU). Every measured peak stayed below 90% of device memory.

Concurrent rates fell only 2.1–3.0% below their isolated equivalents. The timed updates overlapped for 6.40 s; simultaneous saves overlapped for 4.74 s. Each scoring pass covered 2,560 BF16 predictions: 16 reset and 16 four-step origins per training run. These are throughput measurements, not validation scores or FP32 free-run timings.

### Correctness

- **Sampler:** match seed-17 initialization within size. All nine ordered draw digests matched an independent serial replay, including warmup. Each rank drew the full batch before taking its share.
- **Precision:** compare the BF16 distributed objective and gradients to one FP32 GPU on the same batch, including all three padded startup contexts and a real four-frame history. Worst relative loss difference **0.00430%** (limit 2%); minimum gradient cosine **0.999988** (minimum 0.98). No nonfinite updates.
- **Restart:** all three concurrent groups saved model, optimizer, scheduler, sampler and per-rank RNG states. Each restored its local checkpoint in the same process group and reproduced the next draw, LR, loss, gradient norm and parameters exactly. Maximum absolute parameter difference **0** on every rank. This was not a fresh-process or different-layout restart test.
- **Storage:** each save includes local serialization, flush, immutable upload and complete remote SHA-256 readback. A second independent readback verified all 1,825,419,573 checkpoint bytes before deletion. Only metrics, worker log and completion marker remain under private logical ID `e5/bench-01/probe/`.

## Train220 projection

The [four unavailable archives](PLAN.md#available-training-runs) reduce the training roster to 220. The target budgets stay fixed; only monitor and terminal training-score counts change in the calculator.

Use the slower XL training and scoring rates and the longer XL save time for **both** XL jobs. Keep the [planned cadence](PLAN.md#measurements-and-stopping), 181,003 verified training frames, all 16 validation runs, full budgets and two provisional hours per concurrent job for shared staging, preflight, terminal physics and verification.

| Job | Train | Score | Save | Fixed allowance | Finish | Training GPU-hours |
|---|---:|---:|---:|---:|---:|---:|
| XL · 1.6M | 7.33 h | 1.54 h | 0.06 h | 2 h | 10.93 h | 14.66 |
| XL · 3.2M | 14.66 h | 2.76 h | 0.11 h | 2 h | 19.53 h | 29.32 |
| XXL · 1.6M | 7.13 h | 1.64 h | 0.16 h | 2 h | 10.93 h | 28.51 |

**The long XL sets the bill.** The two short jobs finish together, leaving six GPUs idle for about 8.6 hours. At €25.3308 per node-hour we pay for all 156.2 GPU-hours, including 51.6 idle GPU-hours (33%). No job resizing or extra fits. The long XL and short XXL now project to similar training GPU-hours, but the experiment fixes target counts, not compute.

| Sustained training and scoring rates | Node time | Node compute |
|---|---:|---:|
| Measured probe rates | 19.53 h | €494.72 |
| 90% of probe rates | 21.47 h | €543.75 |
| 80% of probe rates | 23.89 h | €605.04 |

These are scenarios, not bounds. Each concurrent timing spans only 6.4–6.6 s of optimization and one save. The larger host cache, uneven validation run lengths, sustained throughput, full scoring reductions, FP32 physics and end-to-end verification remain unmeasured on train220. Costs exclude disks, IPs, watchdog, object storage, transfer, tax margin and retries.

## Probe cost and cleanup

The first controller reused a boot receipt and stopped after staging. Inspection on the one approved restart found no prior benchmark group or measurement. We reused the same node and disk and ran each group once. A 0.16 s guest/controller clock offset tripped the initial closeout check. A separate verifier checked the original source, launch records, all measured intervals and object timestamps inside the authorized lease before release.

Both node leases totaled **686.64 s** (11 min 27 s) of the 25-minute allowance. Estimated worker and watchdog leases **€4.86** before tax; **€7.11** with the probe’s conservative operating allowances and margin, below €15. These are estimates, not an invoice. Independent checks confirmed removal of both hosts, both volumes, three temporary IPs, both security groups and the temporary watchdog credentials and permissions.

**Production scope.** The [verified train220 roster](../E0/train220.md) and a separate authorization cover one bounded attempt. Require fresh throughput, numerical parity, restart, startup and budget checks before admitting all three fits. The train32 benchmark is closed.

### Reproduce offline

From `e1/`, no cloud access or optimizer updates:

```sh
PYTHONPATH=.. uv run --locked python -B -m results.E5.estimate
PYTHONPATH=.. uv run --locked python -B -m results.E5.estimate --prior
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E5.benchmark
uv run --locked pytest -q tests/test_e5*.py
```
