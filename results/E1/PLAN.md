# E1 · First forecast with Axial-T

**Historical plan.** E1 closed on 19 December 2026. The [frozen C4/B4 reference](closeout.md) supersedes the initial eight-frame configuration below; the historical pilots and data checks are unchanged. [H=1 only](closeout.md#why-h1-only) supersedes the proposed training curriculum.

**Question:** Can eight snapshots of the resolved plasma state predict all nine fields 2 µs ahead on unseen geometries better than copying the last snapshot?

[Protocol](../../PROTOCOL.md#e1--first-forecast-with-axial-t) · [Frozen split manifest](../../Gkeyll%20TCV%20run%20splits.json) · [Pilot measurements](../E0/train8.md)

**18 December:** [Offline checks passed](README.md). The last binormal mean alone beats persistence on all eight pilot runs despite predicting zero fluctuations. Include this diagnostic alongside the prescribed score; do not change the objective or use pilot ratios as validation thresholds. The [single-GPU probe](rtx4500.md) passed on an RTX PRO 4500 Blackwell after an unsuccessful RTX 6000 boot. All four horizons fit. [Train32 and validation passed the full-array checks](h1.md#full-data-checks--before-optimization). [The first H=1 fit is complete](h1.md#final-full-panel-scores): 0.021676 validation MSE, 86.37% below persistence and 72.80% below the mean-only control.

## Scope and first decision

E1 owns the forecast loader, Axial-T, training and the one-step scorecard. It consumes verified exports read-only. It does not operate the extraction fleet, change exports, run Gkeyll, open the test panel or fit any E2 comparator. Keep code and its environment under `e1/`, reports under `results/E1/`, and private state outside Git. Use separate controllers and machines. Require explicit hardware, time and budget approval before launching a GPU.

The first decision is **Axial-T versus persistence**. Report the ratio of their equally weighted validation MSEs, overall and for each of the two shape groups. Below 1× is a win over persistence. If groups disagree, report the disagreement. The protocol’s additional comparison with Local-T remains open until E2a. Neither one-step accuracy nor inference throughput proves a 100× simulator speedup.

## 1. Work now, without waiting for the full dataset

Develop these three pieces independently, using synthetic inputs and then the eight completed pilot runs. Do not select hyperparameters on validation data during bring-up.

| Piece | Implementation | Acceptance test |
|---|---|---|
| Loader | Admit only the frozen 32 fit and 16 selection IDs. Require a verified per-run manifest and SHA-256 for each downloaded file. Select eight moments by name, component and unit from `extended` and potential from `core`. Read static geometry and prescribed power. | Fail on an unexpected run, role, grid, channel, unit, checksum or clock mismatch. Reject missing or duplicate inputs. No archive, kinetic distributions, source feedback or future diagnostics. |
| Evaluator | Independently implement persistence, pooled training statistics and per-run reduction. Build windows from indices, not copies of overlapping frames. | Synthetic constant-offset and unequal-run-length tests. On the pilot, reproduce 4,734 frames, 4,670 eligible targets and the nine per-field persistence scores; aggregate ≈0.1724935 with **pilot-only** scales. Compare unrounded scores with private reference evidence when available. |
| Axial-T | Implement patchify/unpatchify, shared spatial attention, causal temporal attention and the latest-frame decoder. | Exact patch round trip on an axis-labelled tensor, one set of spatial projections per block, temporal causality under future perturbations, correct output shape, finite gradients and deterministic checkpoint resume. |

**Window contract.** Use eight true frames from `t−14 µs` through `t`. At H=1 predict `t+2 µs`, then reset to true history. For H predictions require `8+H` consecutive saved frames from one run. A contiguous segment of length `L` contributes `max(0,L−7−H)` origins. Check native timestamp jitter against frame IDs. Never bridge a gap. Preserve and report solver-revision transitions on the same support as the persistence reference; never use revision as a feature.

**State order:** `elc_M0`, `ion_M0`, `elc_M1`, `ion_M1`, `elc_M2par`, `ion_M2par`, `elc_M2perp`, `ion_M2perp`, `phi`. Build a private in-memory view or disposable E1 cache, not a fourth source export. Compute field statistics in float64 on training cells, once per saved frame rather than once per overlapping window. Keep raw values in float32; standardize before any mixed-precision computation. No division by density, clipping, replacement or masks.

## 2. First model and compute check

On the measured 36 × 24 × 16 grid, each 2 × 2 × 2 patch contains 72 values. The patch grid is 18 × 12 × 8: **1,728 tokens per frame, 13,824 per history**. Keep the time dimension separate. Do not construct full space-time attention.

1. Project patches 72 → 192. Add position, static geometry and power conditioning at each time.
2. Repeat six pre-norm residual blocks: radial → binormal → parallel self-attention, sharing projections across the three axes **within** a block; then causal temporal self-attention at each patch with six 32-wide heads and rotary embeddings; then a 192 → 768 → 192 MLP.
3. Decode the latest token at each patch to 72 standardized values, and invert the patch layout. Predict the next state directly.

Proposed implementation choices, to freeze before the first full fit: factorized learned spatial positions, six spatial heads, separate layer norms per sublayer, GELU, and one conditioning projection of patch-local `jacobgeo`, `bmag`, three `b_i` and six `gij` components plus κ, signed δ and prescribed power. Normalize conditioning from training only, recording constant features. This design has about 3.62M parameters including the decoder. Verify the count in code.

**First paid experiment:** one dedicated Scaleway GPU at a time with an E1-only name, scratch, input access and shutdown guard. Limit the lease to 45 minutes, including staging and cleanup. First overfit a fixed small training batch; compare FP32 and BF16 losses and gradients. Then measure sustained examples/s, peak memory, staging time and checkpoint overhead on real shapes. Probe H=1, 4, 16 and 64 with activation checkpointing as needed. Quote time and cost from measured throughput before committing to the full fit. Verify all required outputs off the worker, then release the IP, delete the worker and dedicated disks, and confirm their absence. Never borrow an E0 worker or modify its access rules.

## 3. Full-data gates and training

- **32/32 training exports:** verify the four shape groups, both signs and all powers. Freeze training means, population standard deviations, static transforms, eligible origins and input hashes. Discard pilot-only normalization and smoke-test weights.
- **16/16 validation exports:** verify `(κ, |δ|) = (1.2, 0.15)` and `(1.8, 0.60)`, eight runs each. Reproduce the independent validation persistence column on exactly the same origins with train32 scales. Do not refit on validation. Do not report a partial cohort as the scorecard.
- **Before training:** pin code, data, seed, optimizer, effective batch, learning-rate schedule, update counts per horizon, checkpoint interval, selection rule and compute cap. Start with one seed and AdamW; size the schedule from the benchmark. For the H=1 milestone, propose selecting the lowest overall validation next-frame MSE at fixed evaluation intervals, breaking ties in favor of the earlier checkpoint. Sample runs uniformly, then valid origins within runs. Save model, optimizer, scheduler, sampler, normalization and RNG state together. Test interrupted versus uninterrupted updates.
- **Train H=1 first.** Deliver its checkpoint and scorecard immediately. Continue the protocol curriculum 1 → 4 → 16 → 64 only within an approved budget. Start from true history and append model predictions directly, retaining eight frames. Optimize equally weighted standardized MSE over predicted steps, cells and fields. Do not use teacher forcing after the origin or silently detach the rollout. Keep reporting reset H=1 at every checkpoint, including multi-step stages.

## 4. Report and handoff

For each field, average squared error over eligible origins and cells **within each run**, then average runs equally. Average the nine field scores equally. Divide aggregate model MSE by aggregate persistence MSE, not the average of per-run ratios. Report each shape group, power and triangularity sign. The two validation shape groups are not thousands of independent experiments.

Report full-field loss, binormal-mean and fluctuation contributions, per-field fluctuation correlations and amplitudes, and error concentration. Electron M1 contributed 79.36% of pilot persistence MSE: make its contribution visible without changing the objective. Break out transients and revision-switch contributions without removing them. The three restart pairs are a sensitivity reference, **not** a target threshold or lower bound.

Deliver an E1 report and protocol-shaped scorecard under `results/E1/`, with code revision, measured parameter count, data coverage, training curves, checkpoint selection, peak GPU memory, examples/s, GPU-hours and cost. Keep arrays, signed URLs, detailed run receipts and weights private. Preserve the checkpoint and scorer so any subsequent E2/E3 comparison can report the same checkpoint’s one-step score. Leave all test columns sealed.
