# E5 · More training or a larger FAFT?

**Planned · 23 December 2026. Waiting for verified train224.** Three independent fits, one corpus, one seed. No smaller-corpus sweep, train64 pilot, M/L grid, additional seeds or test access. This plan is not a GPU reservation or spending authorization.

[Protocol](../../PROTOCOL.md#e5--model-size-versus-training-duration) · [Configurations](../../e1/forecast/e5.py) · [Runtime calculator](estimate.py) · [Startup evidence](../E4b/README.md) · [Figure 2 follow-up on Antoine’s feedback](../E3/hole/ion-temperature-hole.pdf) · [Hole evaluator](../../e1/freerun/hole.py)

## Three fits

| Run | Parameters | Targets | AdamW updates | Warmup | Nominal passes¹ | Comparison |
|---|---:|---:|---:|---:|---:|---|
| `xl-1.6m` | 28,049,704 | 1,600,000 | 400,000 | 8,000 | 8.72 | Anchor |
| `xl-3.2m` | 28,049,704 | 3,200,000 | 800,000 | 16,000 | 17.44 | Double the training budget at fixed size |
| `xxl-1.6m` | 95,958,088 | 1,600,000 | 400,000 | 8,000 | 8.72 | Increase capacity at fixed exposure |

¹ Planning assumption: 820 real frames per training run, so `D = Σ(Nᵢ − 1) ≈ 183,456` eligible targets. Replace this estimate with the verified counts. A pass is `sampled targets / D`, not a shuffle without replacement. A target in run i receives `samples / (224 × (Nᵢ − 1))` expected draws. Report actual unique coverage and repetition by run, including padded targets.

Compare both changes to the anchor. Compare the long XL and short XXL on **quality per measured GPU-hour**, not as equal-compute trials. These three fits cannot determine the optimal XXL duration, a data-scaling exponent or seed variance. Earlier train32 results provide context, not a controlled comparison of corpus sizes.

### Fixed model and optimization choices

| FAFT zero-shift | Outer / spatial width | Temporal / spatial heads | Fourier groups | Blocks |
|---|---:|---:|---:|---:|
| XL | 544 / 288 | 17 / 18 | 9 × 32 | 6 |
| XXL | 1,024 / 512 | 32 / 32 | 16 × 32 | 6 |

Widen the existing [FAFT](../E2d/FAFT.md), not its depth, context or resolution. Both keep 32 channels per temporal head, 16 per spatial head, a 4× MLP, seven binormal bins, 2 × 2 × 2 patches, real geometry and prescribed controls. The 1,024-wide configuration is the ~100M model. Parameter counts and full-grid output shapes were checked on PyTorch’s metadata-only device, not benchmarked on GPU.

- Fixed grid 36 × 24 × 16, 2 µs cadence, nine native fields, C=4, physical batch four, H=1. BF16 autocast with FP32 weights and loss. AdamW, weight decay 0.01, linear warmup for 2% of updates to 0.0003, cosine to 0.00003. No gradient accumulation, recomputation or change to the objective.
- Scratch seed 17. Match initial XL weights and the first 400,000 optimizer draws of four targets across all three fits. Store ordered draw digests and sampler states. **Do not extend a decayed fit or treat the long run’s midpoint as a short run.** The [previous schedule comparison](../E2d/double/README.md) showed why.
- Only observed histories enter training. Use the [frame-1 policy](../../PROTOCOL.md#dataset-preparation-for-new-fits) throughout. Sample runs uniformly, then targets uniformly from 1 through the last native frame. Keep startup and solver revision changes. Fill only missing pre-zero slots with zeros **after** standardization.

## Data and launch gates

1. Wait for all 224 training runs in the frozen 28 geometry groups and the existing 16 validation runs. Admit only complete, verified E0 exports in manifest order. No partial roster, replacements or access to the 16 sealed tests. The E0 owner controls extraction. No kinetic or M3 inputs.
2. Verify digests, clocks from frame zero, revisions, field order, geometry, controls and E0 references. Fit scales once on **real train224 frames only**. Freeze their digest, split, source, sampler and scoring code before training. Keep validation out of calibration. Recompute persistence, training variability and physical thresholds on the new training support using the E3 recipe; retain E3’s train32 limits as a separately labeled fixed comparison. Never relax a limit after seeing forecasts.
3. Implement and verify the train224 loader and runner separately. The existing train32 loader, checkpoint contracts and E3 source pins are not train224 authorization. Test exact frame-1 padding, sampled batch parity, CPU-to-GPU transfer, restart including RNG, full-score reductions, immutable checkpoint readback and the new artifact inventory before production. Verify the panel’s frozen persistence and archived A/B physical diagnostics independently.
4. First obtain a refreshed cumulative cost ledger, explicit launch approval, quota and a hard lease for each worker. Budget all concurrent work, staging, idle hardware, monitoring, storage, network, tax margin and cleanup against the **€1,000 cumulative ceiling**. The estimates below do **not** establish enough headroom. No automatic budget increase, substitution, fallback fit or deadline extension.
5. After approval, benchmark each width on the chosen GPU with the real input path: discarded warmup and timed full B=4 optimizer updates, a validation slice and a checkpoint write/readback. Check finite loss and gradients, peak memory below 90%, sustained throughput and projected completion including verification. Reset the seed and optimizer before the fit. Stop for review if memory, lease or cost does not fit.

## Measurements and stopping

- Log every optimizer update in 500-update fragments. At zero and every **40k targets**, score 16 fixed reset windows per train/validation run plus 16 four-step windows per validation run. At each nonzero boundary save the complete recovery state. Expect 40 / 80 / 40 recovery checkpoints at budget. No model selection from monitors.
- Every **200k targets**, score all 12,144 validation reset origins and all 12,096 validation four-step origins. Eligibility still requires 32 real prior frames; the network sees four. Report +2 µs reset, all four leads, their mean and +8 µs alone. Average over cells, fields and runs equally. Run full train224 reset once at termination, not at every selection point. Label monitored training loss separately.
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

## Hardware and duration

**Recommend two independent Scaleway `H100-1-80G` PCIe workers in Paris, one GPU per fit.** One worker slot runs XXL; the other runs the two XL schedules sequentially from scratch. One GPU is sufficient to run the jobs serially. A third independent worker cuts the central estimate by about ten hours. No distributed optimization, multi-GPU node requirement or idle sibling. Release each job’s resources after off-host verification. Availability is not reserved.

**Do not put the entire corpus in GPU memory.** At 497,664 bytes per real FP32 frame, estimated train224 is 91.41 GB and validation16 6.30 GB: **91.0 GiB together**, before model or activations. Use the single H100 instance’s 240 GiB host RAM for one packed copy of training frames, or a verified local memory map. Keep normalization and scoring chunked. Transfer pinned batches of four histories and targets (9.95 MB per update, ~68 MB/s at the XL reference rate). Validation can stay on device. Do not duplicate every overlapping history or stream random examples directly from object storage.

An 80 GB GPU is a planning choice, not a measured XXL requirement. XL peaked near 25 GiB **including** the smaller resident train32/validation16 panels. Check both widths with the new host path. H100 SXM or RTX PRO 6000 Blackwell 96 GB would need a new timing, capacity and cost check. The RTX 4500 that ran E4b inference is not a training benchmark for this workload.

| Fit | Optimization only | Estimated worker time¹ | GPU compute at €2.8665/h |
|---|---:|---:|---:|
| XL · 1.6M | 16.2 h | 22.4 h | €64 |
| XL · 3.2M | 32.4 h | 42.0 h | €120 |
| XXL · 1.6M | 41.5 h (30.5–56.3) | 54.3 h (40.6–73.0) | €156 (€116–209) |
| **Total** | **90.1 h** | **118.7 GPU-h (105.0–137.4)** | **€340 (€301–394)** |

¹ Central elapsed time, excluding queueing: **119 h with one GPU, 64 h with two, 54 h with three**. The two-GPU estimate is `max(XL short + XL long, XXL)`; three GPUs take the longest fit. The ranges vary **only** the unmeasured XXL slowdown, not I/O, startup or hardware availability. They are sensitivity scenarios, not confidence intervals or maximum leases.

**Basis.** [E4b](../E4b/forecasts.md) on H100 PCIe measured 400k targets in 14,601 training seconds (27.4/s), about 1,493 s for 86,630 scored predictions (58/s), and ~8.1 s residual overhead per recovery interval. [E2d XL 1M](../E2d/big/README.md) independently measured 605.65 training minutes. For XXL, vary compute time from the width ratio (1.88×) to the per-token dense matrix work ratio (3.47×), with their geometric mean (2.56×) as the planning point. Scale checkpoint transfer by parameter count. Include the score cadence above and a provisional two hours per fit for setup, terminal physics and verification. Re-estimate after actual staging and throughput probes. These projections are not measurements on train224.

Use private logical IDs `e5/train224/<run>/`. Size scratch from verified input bytes and space for the largest recovery state, not from raw archives. Budget for ~87 GB of recovery states at full duration plus ~21 GB of trajectories, evidence, temporary staging and logs. Verify conditional writes, full readbacks and exact resume before any cleanup. The Paris GPU price is a catalog snapshot on 23 December 2026. Compute estimates exclude disks, IPs, watchdogs, persistent storage, transfers, taxes, queue delays and retries. Require independently enforced provider, local and guest cutoffs for each approved lease. Do not reuse expired guards.

Reproduce the sizing calculation from `e1/` without accessing exports or starting a job:

```sh
PYTHONPATH=.. uv run --locked python -B -m results.E5.estimate  # optional --train-frames N
uv run --locked pytest -q tests/test_e5.py
```
