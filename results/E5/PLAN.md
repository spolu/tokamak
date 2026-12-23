# E5 · More training or a larger FAFT?

**[Train32 benchmark passed](README.md) · 23 December 2026. [Train220 verified](../E0/train220.md); production approved subject to preflight.** Three independent fits, one corpus, one seed. No smaller-corpus sweep, train64 pilot, M/L grid, additional seeds or test access. This plan is not a GPU reservation or spending authorization.

[Protocol](../../PROTOCOL.md#e5--model-size-versus-training-duration) · [8× H100 execution](#one-eight-gpu-node) · [Benchmark](#benchmark-and-gono-go) · [Configurations](../../e1/forecast/e5.py) · [Runtime calculator](estimate.py) · [Startup evidence](../E4b/README.md) · [Figure 2 follow-up on Antoine’s feedback](../E3/hole/ion-temperature-hole.pdf) · [Hole evaluator](../../e1/freerun/hole.py)

## Three fits

| Run | Parameters | Targets | AdamW updates | Warmup | Nominal passes¹ | Comparison |
|---|---:|---:|---:|---:|---:|---|
| `xl-1.6m` | 28,049,704 | 1,600,000 | 400,000 | 8,000 | 8.85 | Anchor |
| `xl-3.2m` | 28,049,704 | 3,200,000 | 800,000 | 16,000 | 17.70 | Double the training budget at fixed size |
| `xxl-1.6m` | 95,958,088 | 1,600,000 | 400,000 | 8,000 | 8.85 | Increase capacity at fixed exposure |

¹ [Verified](../E0/train220.md): 181,003 native frames, `D = Σ(Nᵢ − 1) = 180,783` eligible targets. A pass is `sampled targets / D`, not a shuffle without replacement. A target in run i receives `samples / (220 × (Nᵢ − 1))` expected draws. Report actual unique coverage and repetition by run, including padded targets.

Compare both changes to the anchor. Compare the long XL and short XXL on **quality per measured GPU-hour**, not as equal-compute trials. These three fits cannot determine the optimal XXL duration, a data-scaling exponent or seed variance. Earlier train32 results provide context, not a controlled comparison of corpus sizes.

### Fixed model and optimization choices

| FAFT zero-shift | Outer / spatial width | Temporal / spatial heads | Fourier groups | Blocks |
|---|---:|---:|---:|---:|
| XL | 544 / 288 | 17 / 18 | 9 × 32 | 6 |
| XXL | 1,024 / 512 | 32 / 32 | 16 × 32 | 6 |

Widen the existing [FAFT](../E2d/FAFT.md), not its depth, context or resolution. Both keep 32 channels per temporal head, 16 per spatial head, a 4× MLP, seven binormal bins, 2 × 2 × 2 patches, real geometry and prescribed controls. The 1,024-wide configuration is the ~100M model. We checked parameter counts and full-grid output shapes on PyTorch’s metadata-only device, then [benchmarked both widths on H100 SXM](README.md#measured-on-train32).

- Fixed grid 36 × 24 × 16, 2 µs cadence, nine native fields, C=4, physical batch four, H=1. BF16 autocast with FP32 weights and loss. AdamW, weight decay 0.01, linear warmup for 2% of updates to 0.0003, cosine to 0.00003. No gradient accumulation, recomputation or change to the objective.
- Scratch seed 17. Match initial XL weights and the first 400,000 optimizer draws of four targets across all three fits. Store ordered draw digests and sampler states. **Do not extend a decayed fit or treat the long run’s midpoint as a short run.** The [previous schedule comparison](../E2d/double/README.md) showed why.
- Only observed histories enter training. Use the [frame-1 policy](../../PROTOCOL.md#dataset-preparation-for-new-fits) throughout. Sample runs uniformly, then targets uniformly from 1 through the last native frame. Keep startup and solver revision changes. Fill only missing pre-zero slots with zeros **after** standardization.

## Available training runs

The [E0 inventory](../E0/README.md) contains **220 of 224** frozen training IDs: the original 32 and 188 additional runs. The following four absences affect training only. Keep the 16 validation and 16 sealed test assignments intact (252 available runs total).

| Missing ID | κ | δ | MW |
|---|---:|---:|---:|
| `00054` | 1.2 | +0.30 | 1 |
| `00111` | 1.4 | −0.15 | 5 |
| `00179` | 1.6 | +0.15 | 5 |
| `00241` | 1.8 | +0.15 | 0.5 |

All 28 training groups remain: 24 have eight runs and four have seven. There are 111 negative and 109 positive triangularities, with 56 / 55 / 55 / 54 runs at 0.1 / 0.5 / 1 / 5 MW. Sample uniformly by available run; do not rebalance, impute or drop the matched cases. Freeze this roster for all three fits, normalization, calibration, monitors and training scores. All eight validation pairs remain complete.

### Startup coverage before training

Seed 17, uniform run then uniform target. [Serial replay](../../e1/forecast/e5_inputs.py) over the verified lengths gives the following expectations if each schedule finishes. These are sampler checks, not training results.

| Sampled targets | Distinct targets | G₁ | G₂ | G₃ | Targets 4–31 |
|---|---:|---:|---:|---:|---:|
| 1.6M | 180,737 | 2,013 | 2,000 | 1,995 | 56,253 |
| 3.2M | 180,783 | 4,058 | 3,961 | 3,983 | 112,591 |

Both streams include all 660 padded targets. Verify histories for G₁ through G₄ on the packed inputs and compare each 10k-update interval with its independent ordered digest. Reinitialize every model and optimizer after the disposable preflight. [Cold evaluation](../../e1/freerun/e5_replay.py) uses only G₀ as observed dynamic input.

## Data and launch gates

1. Require the exact [train220 roster](../../e1/forecast/e5_panel.py) and the existing validation16 in manifest order. Check all 236 E0 completion markers, indices and input payloads. An archive or partial upload does not count. No substitutions, holdout moves, late additions or access to the 16 sealed tests. E0 controls extraction. No kinetic or M3 inputs.
2. Verify digests, clocks from frame zero, revisions, field order, geometry, controls and E0 references. Fit scales once on **real train220 frames only**. Freeze their digest, split, source, sampler and scoring code before training. Keep validation out of calibration. Recompute persistence, training variability and physical thresholds on the new training support using the E3 recipe; retain E3’s train32 limits as a separately labeled fixed comparison. Never relax a limit after seeing forecasts.
3. Verify the [train220 loader](../../e1/forecast/e5_inputs.py) and [distributed runner](../../e1/forecast/e5_run.py) separately. The existing train32 loader, checkpoint contracts and E3 source pins are not train220 authorization. Test exact frame-1 padding, sampled batch parity, CPU-to-GPU transfer, restart including RNG, full-score reductions, immutable checkpoint readback and the new artifact inventory before production. Verify the panel’s frozen persistence and archived A/B physical diagnostics independently.
4. First obtain a refreshed cumulative cost ledger, explicit launch approval, quota and a hard lease for the entire eight-GPU node. Budget all concurrent work, staging, idle hardware, monitoring, storage, network, tax margin and cleanup against the **approved cumulative and E5 ceilings**. The estimates below do **not** establish enough headroom. No automatic budget increase, substitution, fallback fit or deadline extension.
5. Pass the [distributed benchmark and budget checks](#benchmark-and-gono-go). Reset all seeds and optimizers before the fits.

## Measurements and stopping

- Log every optimizer update in 500-update fragments. At zero and every **40k targets**, score 16 fixed reset windows per train/validation run plus 16 four-step windows per validation run (3,520 training reset, 256 validation reset and 1,024 validation lead predictions). At each nonzero boundary save the complete recovery state. Expect 40 / 80 / 40 recovery checkpoints at budget. No model selection from monitors.
- Every **200k targets**, score all 12,144 validation reset origins and all 12,096 validation four-step origins. Eligibility still requires 32 real prior frames; the network sees four. Report +2 µs reset, all four leads, their mean and +8 µs alone. Average over cells, fields and runs equally. Run full train220 reset once at termination, not at every selection point. Label monitored training loss separately.
- Keep the [E2d stop rule](../E2d/big/PLAN.md): stop if each of three consecutive full validation reset errors exceeds the best **preceding those three** by more than 1%. Earliest stop 800k. Save both the minimum full reset checkpoint (earlier on ties) and the actual last one. Compare requested endpoints only when reached. If stopped early, report the observed budget and compare matching observed scores separately. No retraining or extrapolated endpoint.
- Run physics on **each actual terminal checkpoint**. Report the reset-selected checkpoint separately; never silently swap it for a trained endpoint. A monitor bump, poor physical score or attractive individual profile does not select a checkpoint.

## Physics scorecard · every fit, all 16 validation runs

For each endpoint generate **16 cold and 16 warm** autonomous trajectories in FP32, TF32 off. That is 96 planned trajectories across the three fits, not three starts per case. The two cold windows use the **same uninterrupted trajectory**. Never overwrite a missing prediction, reset mid-run, clip a field or borrow future information.

| Score | Network input | Target B | Earlier Gkeyll A | Input-only baseline I |
|---|---|---|---|---|
| Cold · common age | `[0,0,0,G₀]` | Frames 400–499, 800–998 µs | Frames 300–399 | Hold G₀ |
| Cold · tail | Same continuous forecast through archive end | Final 100 frames | Previous 100 | Hold G₀ |
| Warm · tail | Last four true frames of A, once | Same final 100 frames | Same previous 100 | Repeat those four frames |

Use [E3](../E3/README.md) warm horizons, spectra, fluctuation power, signed species transport and whole-grid checks; [E4b](../E4b/README.md) startup traces, 34-cell profiles, turbulent particle transport and shape contrasts. Count numerical stops, offending frames, nonpositive densities and directional temperatures on grid and midplane; report missing support and uncertainty. Keep numerical completion distinct from physical validity. Compute field errors on a common scale within E5. Do not compare differently normalized historical MSEs as if directly paired.

Report every case, both geometry groups and all eight matched ±δ pairs by power. For cold runs, show the first millisecond in 20 µs bins, [five 200 µs blocks by triangularity](../E4b/triangularity.png), and separatrix flux as a fraction of each run’s Gkeyll value where defined. Include the count reaching half the reference outward flux as a descriptive comparison, not a physical pass. Test whether early edge fluctuations and later density–velocity coupling persist at positive triangularity.

### Mandatory ion-temperature hole test

**Can the model produce the dip, rather than preserve a dip already present in its inputs?** Score all three windows above separately using the [fixed protocol](../../PROTOCOL.md#ion-temperature-hole-test). The warm comparison reproduces the setup in [Figure 2 follow-up](../E3/hole/ion-temperature-hole.pdf). Cold input baselines use only G₀, never the null slots or the four late observations.

- At `z=8` reconstruct ion temperatures in eV from the trajectory’s own native moments **before averaging**. Use the same Jacobian and binormal trapezoidal weights. Measure `D = Ti[5] − Ti[10]` and `H = Ti[15] − Ti[10]`. Keep both temperatures at the rebound sites. Report `H∥`, `H⊥` and check `H = (H∥ + 2H⊥)/3`; never move the three cells to a predicted extremum.
- For B and the forecast, compute the paired radial differences at every frame. Report five successive 40 µs block means of H, block errors and drift/sampling flags. A resolved positive D **and** H means present; either resolved negative means absent; otherwise inconclusive. Require magnitude above two block SEs and no drift or undersampling for a resolved sign. No uncertainty inferred from repeating one or four inputs.
- Count hits, misses, false positives, correct absences and inconclusive cases. Mark stops, incomplete windows and nonpositive ion density at required samples separately as missing, not misses. Keep finite estimates with flags. Give median and P90 absolute errors against B for D, H, H∥ and H⊥ for the forecast, I and A, with labels versus input repetition and A/B variability. With missing support give coverage, not a partial aggregate.
- Publish all paired profiles, sign classifications and errors. Plot κ = 1.8, δ = +0.60, **1 MW (`00254`) and 0.1 MW (`00252`)** side by side for all fits. At 1 MW the archived warm-window rebound is +13.1 eV, but its growth makes classification inconclusive; do not score a matching mean as a hit. At 0.1 MW the +7.9 eV dip is resolved. Neither case alone establishes skill.

The [offline evaluator](../../e1/freerun/hole.py) reproduced all 80 historical validation rows for A, B, four inputs and the two XL endpoints from verified E3 windows. Warm median absolute rebound errors were 5.29 / 5.16 eV (XL 400k / 1M), 3.11 eV for repetition and 2.67 eV for A. Recheck these baselines before E5 scoring. The E5 result is unknown.

### Decision

For each matched comparison report changes in reset, fourth lead, useful horizon, cold transport, warm fidelity, hole recovery and physical failures beside training and total GPU-hours. Keep all three results even if every fit fails physics. The lowest reset score identifies a forecast winner, **not** a solver replacement. Require the E3 physical screen before ranking eligible models by signed transport. If none qualify, report no physical winner. A cold-start claim additionally requires cold validity and evidence of sustained transport. No test access, seed expansion or new run follows automatically.

## One eight-GPU node

Use **one Scaleway `H100-SXM-8-80G` in Paris 2**, with 8 × 80 GB GPUs, 128 vCPUs and 960 GiB host RAM. Verify the actual GPU inventory, peer topology, NCCL communication, price and quota first. Stage data once and start all three fits together. The choice favors elapsed time and availability over the cost of the earlier independent PCIe plan.

| Fit | Physical GPUs | DDP ranks | Targets per rank | Global batch | Training¹ | Finish¹ |
|---|---|---:|---:|---:|---:|---:|
| XL · 1.6M | 0–1 | 2 | 2 | 4 | 7.33 h | 10.93 h |
| XL · 3.2M | 2–3 | 2 | 2 | 4 | 14.66 h | 19.53 h |
| XXL · 1.6M | 4–7 | 4 | 1 | 4 | 7.13 h | 10.93 h |

¹ [Projections from measured concurrent train32 rates](README.md#train220-projection), not train220 timings. The long XL is the expected last finisher. **Budget the whole node until the last fit and verification finish**, not just the GPUs still active. The projection is 156.2 billed GPU-hours, including 51.6 GPU-hours after individual groups finish. Do not change group sizes mid-run or start additional jobs on freed GPUs.

### Preserve the experiment under DDP

- Use three independent single-node PyTorch distributed data parallel (DDP) jobs, one process per GPU. Give each group its own visible GPU list, local ranks starting at 0, unique rendezvous, NCCL collectives, logs, clocks and private prefix `e5/train220/<run>/`. No all-reduce across models. No elastic resizing or automatic retries of submitted fits.
- **Draw four, then split.** Each rank advances the identical seeded sampler once per update for the entire four-target batch. Slice the same ordered IDs and targets using [`rank_slice`](../../e1/forecast/e5.py) before fetching tensors. Do not seed by rank, use a distributed shuffle or give each rank four targets. Check the combined draw digest against the serial census at each recovery. One update still consumes four examples.
- Each rank computes its mean standardized loss. DDP averages gradients once across equal local batch sizes. Do not divide a second time, accumulate gradients, rescale the LR or change the schedule. Reduce losses for logs, check finiteness collectively and synchronize stop decisions. Small floating-point reduction differences are possible.
- Partition validation and free runs by complete simulation within each group. Use the unwrapped synchronized model for inference; unequal trajectories must not require per-frame collectives. Gather once per scoring boundary, verify exactly one record per expected run, restore manifest order and use the original equal-run reductions. Do not average rank means or duplicate examples to fill a batch. Keep the warm/cold and ion-hole tests above unchanged.
- Only each group’s rank zero publishes manifests and checkpoints. Save the unwrapped model, optimizer, scheduler, sampler, rank-specific RNG states, topology and input identities at a synchronized boundary. Require immutable writes, readback and a verified same-layout resume. A failed rank stops its group; preserve completed groups and verified evidence. A hold or node deadline stops all groups.

### Memory and staging

At 497,664 bytes per real FP32 frame, train220 is 90.08 GB and validation16 6.30 GB: **89.76 GiB together**, before model or activations. GPU memory is not pooled. Use one read-only, host-backed packed dataset shared by all ranks and bounded pinned transfers. A global B=4 update moves about 9.95 MB of dynamic inputs and targets, divided across the ranks. Keep normalization and scoring chunked. Never store overlapping histories or fetch random examples directly from object storage.

Size scratch from verified E0 inputs, local cache and outstanding uploads. Budget for ~87 GB of private recovery states plus ~21 GB of trajectories, evidence, temporary staging and logs. Verify a simultaneous save from all three groups. Do not assume the previous single-worker limits, timeouts or upload sizes fit XXL.

### Benchmark and go/no-go

**[The separately approved train32 probe passed](README.md#correctness).** We used 11 min 27 s of the 25-minute node allowance, stayed under €15 and discarded all probe weights. No validation outcomes entered the probe. The requirements below remain in force for production. The production authorization covers one node only, including the bounded train220 preflight. No automatic retry.

1. With the actual C=4 and global B=4, compare one, two and four GPUs per width on identical draws. Check single-device vs DDP objectives and gradients before timing. Require finite values, relative loss difference ≤2% and gradient cosine ≥0.98 versus a single-device FP32 reference. Verify equal seed-17 initialization within size and matching global sampler state. For a fixed DDP layout, verify the next draw, LR and update after a save/restore against the uninterrupted control.
2. Run the exact **2 + 2 + 4** arrangement concurrently. Discard warmup, time at least 100 complete optimizer steps per group, include CPU loading and NCCL synchronization, and measure scoring, checkpoint publication/readback and peak memory. Record aggregate targets/s per group, not per rank. Check peak allocation below 90% on every GPU. Use the slower XL group’s rates. Repeat a bounded preflight on the real train220 path before production.
3. **Stop for review** on any parity, restart, memory, throughput, headroom or deadline failure. Reprice the slowest group from observed rates, add measured setup, terminal physics, verification, safety margin and all ancillary charges. Require a separate production go-ahead. Do not roll the probe into an unapproved production lease.
4. Before boot require exact node/disk ownership, scoped networking, hard cutoffs and an independent provider shutdown guard. Check each group’s inventory off-host; the first completion marker must **not** shut down the other two. Stop on all groups finishing or the safety deadline, whichever comes first. If verification fails, stop and retain unverified scratch. After verification, delete all dedicated resources and revoke watchdog access; independently check absence.

### Cost sensitivity

Paris 2 catalog snapshot, 23 December 2026: **€25.3308 per node-hour**. [The current estimate](README.md#train220-projection) is **19.53 h / €494.72** at measured concurrent rates, **23.89 h / €605.04** at 80% of those rates. Neither is a maximum lease.

#### Pre-probe estimates · superseded

Recalculated for train220. The original assumptions below describe aggregate group throughput relative to one H100 PCIe, not measured speedups or confidence bounds. The quoted ratios include any SXM advantage. Apply them to optimization and distributed scoring, not checkpoint I/O or fixed overhead.

| Scenario | XL pair | XXL quartet | XXL compute factor¹ | Node hours | Compute only |
|---|---:|---:|---:|---:|---:|
| Faster groups | 1.7× | 3.0× | 2.56× | 25.58 | €648 |
| Central | 1.6× | 2.6× | 2.56× | 27.04 | €685 |
| Slower groups | 1.5× | 2.4× | 2.56× | 28.70 | €727 |
| Slower groups, dense XXL | 1.5× | 2.4× | 3.47× | 31.71 | €803 |
| Weak scaling, dense XXL | 1.3× | 1.8× | 3.47× | 41.51 | €1,052 |

¹ Relative to XL on the same single device. The central XXL slowdown is the geometric mean of the width ratio (1.88×) and per-token dense matrix work ratio (3.47×). [E4b](../E4b/forecasts.md) on H100 PCIe measured 27.4 training targets/s, ~58 BF16 scoring predictions/s and ~8.1 s residual overhead per recovery interval. Scale checkpoint time by parameter count. Include the score cadence above and a provisional two hours per concurrent lane for common staging, preflight, terminal physics and verification.

The node time is the **maximum**, not sum, of the three completion times. Report actual training GPU-hours per fit and total paid node time separately. Exclude queueing from run time. Compute prices exclude a separate probe, disks, IPs, watchdog, object storage, transfer, tax margin and retries. The campaign ceiling is cumulative, **not available from scratch**; do not launch on these projections.

#### Reproduce offline

From `e1/`, the calculator reads [measured group rates](benchmark.csv) by default. Use `--prior` for the table above. For a new preflight, pass `--train-frames`, `--fixed-hours` and `--rates` (targets/s, predictions/s, seconds per save for XL then XXL).

```sh
PYTHONPATH=.. uv run --locked python -B -m results.E5.estimate
PYTHONPATH=.. uv run --locked python -B -m results.E5.estimate --prior
uv run --locked pytest -q tests/test_e5*.py
```
