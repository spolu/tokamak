# M · Maximal neural models

[Current design](../../M_EXPERIMENTS.md) · [Frozen resource and data gates](../../configs/m1.yaml) · [M-0 pilot](M-0-pilot.md) · [M-1 CPU smoke](M-1-smoke.json)

## C2/D2 · Complete

[Final report](CD2-final-results.md) · [Forecast scores](CD2-scores.json) · [Reconstruction](CD2-reconstruction.json) · [Paper, page 4](../../report/mast-forecasting.pdf#page=4). D2.2 had the lowest mean NRMSE (0.41003), 1.72% below matched M-1D. All 36 fits and 240 intervals verified. The four M hosts stopped with public IPs released after 34.68 aggregate H100-hours.

[Conduction](CD2-conduction-results.md) · Neither family improved mean profile error over unrestricted shell flows. Both shot intervals include zero.

[Conservative shells](CD2-shells-results.md) · Numerical balance passed. Shells covered about 34% of windows. D worsened on all seeds vs .1, C showed no clear change. Verified all 200 paired intervals through .4.

[Thermodynamics](CD2-thermo-results.md) · Error rose on all seeds in both families, including on the direct fallback. Verified all 160 paired intervals through .1.

[Flux-surface context](CD2-flux-results.md) · C2.3 beat D2.3 on all three seeds. Neither improved consistently over its geometry-only baseline. Verified all 120 paired intervals through .3.

[Magnetic geometry](CD2-geometry-results.md) · D2.2 led C2.2 by 0.37% on mean profile error. Both models reduced magnetic gradient error but closed fewer contours. Verified all 80 paired intervals through .2.

[Scale · all three seeds](CD2-scale-results.md) · Six new fits, six matched M-1 references, all 40 paired intervals verified. C2.0 led on profile error; D2.0 reconstructed more closed contours.

[Two-seed scale preview](CD2-preview-scale.md) · `uv run --locked python scripts/cd_scores.py --preview` checks the same two seeds for C2.0, D2.0 and both M-1 references. Four new fits and all 40 paired intervals verified. The three-seed analysis remains separate.

[Three-seed amendment](CD2-resume-timing.md) · [Original launch](CD2-launch-status.md) · [Admission](CD2-admission.json) · [Protocol](CD2-protocol.md) · [Original configuration](../../configs/cd2.yaml) · [Pilot](CD2-smoke.json). **36 fits**, seeds 17–19. The five-seed queues ended deliberately at the first requested checkpoint cut, not a model failure. The [replacement](../../scripts/cd_screen.py) only removes seeds 20 and 21. It preserves the original optimizer state, model fingerprints, epochs, batch order and timing guards. The [controller](../../scripts/scw_cd3.py) keeps prior charges and subtracts them from the reduced reservations. The campaign is closed. Do not relaunch either controller.

Private root: `artifacts/runs/cd2/1797194199/screen3/`. Training logs: `train{1,2,3,4}/campaign.log` under that root. The initial ledger is `artifacts/runs/cd2/leases.json`; add elapsed seconds from `screen3/leases.json` once. The per-fit ledgers already carry prior training seconds. The [reviewer](../../scripts/cd_review.py) checks the first two matched scale seeds separately, then each full six-fit stage. It writes private aggregates and completion markers, never email or Git commits.

Offline reproduction from the private archive: `uv run --locked python scripts/cd_scores.py --through 5` and `uv run --locked python scripts/cd_reconstruction.py --through 5`. The public files match `scores-through-5.json` and `reconstruction-through-5.json` byte for byte. For earlier stages use 0, 2, 3, 1 or 4 in execution order. Final review requires all four completion markers, hashes and settled leases. Keep the per-shot files private. The scripts do not start machines, train, or publish.

After a stage passes both reviews, `uv run --locked python scripts/cd_coverage.py 3` checks panel hashes and reports native support at the forecast origin by window and site. Repeat with suffixes 1, 4 and 5. For .3 and .1 the script also splits errors by the same verified density-unit metadata (765 supported and 492 unspecified shots) and checks that the two groups reproduce the all-shot score. Only .1 uses the unit-dependent decoder in that comparison.

## M-1 status

**[M-1 final results](M-1-final-results.md) · [Forecast metrics](M-1-scores.json) · [Reconstruction metrics](M-1-reconstruction.json).** All 20 past-only fits verified. GRU + Fourier had the lowest profile NRMSE (0.41176). D minus C was +0.00102 [+0.00028, +0.00178]; D won three seeds. The primary comparison is unresolved by design. The M-1 allocation closed before C2/D2 started. The official test shots remain sealed.

[The full training gate passed](M-0-full-audit.md). [Independent verification](../../scripts/m_verify.py) rehashed all 5,641 training archives, recounted support by campaign and reproduced both SVD quantiles. See [training](M-0-training.json) and [support](M-0-support.json). Only after that data gate did auxiliary validation acquisition start.

The first 20 development and next 80 audit shots are training discharges, selected by manifest order. No validation forecasts or official test shots contributed to these checks. The [development](M-0-development.json) and [audit](M-0-audit.json) estimates measure representation error of known fields, **not** magnetic prediction skill. Both arrays of estimates contain the median and 90th percentile across shot medians in that order. The gradient metric uses the Euclidean norm of the concatenated vertical and radial gradients in physical coordinates. The 256 basis vectors were fixed before measuring the 80-shot cohort.

All eight M-1 architecture/actuator combinations passed a disposable one-update CPU integration check: 1,000 windows from those 100 training shots were assembled, 32 windows sampled with the same order and masks, eight checked after the update for leakage. The payload held 5,496 distinct valid shot–time maps, reused across overlapping histories, and 715 supported origins. Of the 115 sensor slots, 111 had training variation in that pilot. No pilot weights were retained. No loss or evaluation score from that step is used to rank models.

[M-0 payload support](M-0-payload.json) · [M-1 timing and admission](M-1-profile-admission.md) · [Measurements](M-1-admission.json). Both stages released the first H100 and retained its disk. The 12-hour aggregate limit admits the 20 past-only fits with at most 30 epochs each.

## M-1 · Four-node training

M-1 started on 13 December 2026 at 18:04 CET. Each column below is a single host's sequential queue. All forecasts use past-only actuators. Each row is a matched seed, not a synchronization barrier. [Launch checks and timing](M-1-launch-status.md). The [training controller](../../scripts/scw_m_train.py) seals one assignment only after [direct distribution](../../scripts/m_distribute.py). All workers verified software and data against the profiling host.

| Seed | Node 1 | Node 2 | Node 3 | Node 4 |
|---:|:---:|:---:|:---:|:---:|
| 17 | A | B | C | D |
| 18 | D | A | B | C |
| 19 | C | D | A | B |
| 20 | B | C | D | A |
| 21 | A | B | C | D |

The primary node sent only derived inputs and supervision over a dedicated Scaleway private network via pinned SSH. Each temporary credential allowed only the fixed archive read from the receiving private address. The transfer keys were removed. The three peers did not receive any raw shot stores. The [shared lease ledger](../../scripts/m_budget.py) reserved **11.306 aggregate hours**, including 0.992 hours already charged for M-0 and profiling. Actual allocation elapsed time totaled **8.446 hours**: 0.905 acquisition, 0.087 profiling and 7.455 across the four training leases (components rounded independently). Do not add nested runner time to allocation time. Each shard had its own supervisor and independent release guard. The frozen private plan digest is `956e0e8bf83d826acee5260e4c30cda22fc3d01f72ba9fffc98f749e5b51095d`.

```bash
tail -f artifacts/runs/m/training/node{1,2,3,4}/campaign.log
tail -f artifacts/runs/m/training/launch-*/m*/monitor.log
```

[First seed](M-1-first-round.md) · [four matched seeds](M-1-four-rounds.md) · interim checks only. The [independent scorer](../../scripts/m_scores.py) checks all five files, restores the selected model, verifies the seed-specific panels and replays all 74 event forecasts on CPU. It needs the local history and benchmark archives plus hash-checked copies of the compact validation payloads and training transform, not the new raw data. Run with `--check-seed 17` for one complete seed or without flags only after all four shards close. The final seed-averaged analysis uses whole shots for uncertainty. The report's additional B versus Wide24 peak contrast uses the same paired bootstrap on the 72 sustained-start peak errors from the five verified M-1B fits and the matching archived 03 pastwide24 fits. Check the original prediction and checkpoint digests against [03](../followup/03-scores.json) first.

For magnetic references, [m_linear.py](../../scripts/m_linear.py) reads only the training payload and its verified transforms. On the data host, redirect its binary stdout to private storage (`payload/train/linear-moments.npz` under the M run root). Verify stderr's SHA-256 before loading. We recovered just 907,038 bytes of sufficient statistics from 42,002 labeled origins using one low-priority CPU thread, no extra allocation. Digest: `33e71a6c21e7398f8ef982aec3c8ac75a1bb33fbcb42a194cc0146ad7182c610`. The 5,641-shot magnetic archive stays on the data host. See [evaluation rules](../../M_EXPERIMENTS.md#auxiliary-evaluation-details-fixed-before-reconstruction-scoring).

The [auxiliary scorer](../../scripts/m_reconstruction.py) uses clean field codes at the 9,438 labeled report origins on 1,248 shots and the separate masked outputs at all ten historical prefixes. The two evaluation passes are not interchangeable. CPU checkpoint replay checks selected clean and corrupted rows against the saved CUDA panel rather than redrawing masks with a different RNG. The final commands below require all 20 fits, shard markers and settled leases. They start no training or GPU allocations.

```sh
uv run --locked python scripts/m_scores.py
uv run --locked python scripts/m_reconstruction.py
```

To check one archived seed instead, append `--check-seed 17` to either command. This writes only under the private run directory. The first auxiliary check found 2,094,699 finite evicted readings across ten measurement families. A failed contour has no distance; report failures as well as distances on common successes. Neither the per-seed diagnostic nor agreement with EFIT is a test of physical truth.

[Training and evaluation](../../scripts/m_fit.py) use separate clean forecasts, clean field codes and a fixed evicted-observation panel. Hashes cover the best and latest checkpoints, curve, forecasts and panel. Selection scores in the logs are not evaluation results. Never launch another controller for a sealed plan.

## Acquisition on Scaleway

The Mac stopped downloading at 1,178 completed training archives. One dedicated H100 in Paris handled the rest. The controller [scw_m.py](../../scripts/scw_m.py) verifies the new host identity, imports the existing archive set and frozen benchmark inputs over pinned SSH, and starts [m_acquire.py](../../scripts/m_acquire.py) under an unprivileged user. The node downloads the **other 4,463 training archives directly** from the public TokaMark endpoint while the import runs. Only after verifying those inputs and passing the 5,541-shot holdout gate may the node fetch the 1,357 auxiliary validation stores. No validation sensor archive or test store belongs in the import.

The cloud downloader resumes at completed ZIP boundaries. It switched from 8 fixed workers to 16 with **3,101 training archives already cached** (1,178 imported + 1,923 downloaded directly). Only missing shots enter the timing samples. It tries 32 and then at most 64 concurrent shots, sampling eight completions per worker before each increase. If doubling yields less than 15% extra throughput, it returns to the smaller pool. A detected retry (including a recovered HTTP 429 or 503) or failed shot halves the target down to eight and lowers the ceiling for the rest of the run. Validation inherits at most the final training concurrency after the training gate. The original reader still checks all hashes and writes the cohort indices. The service restart kept the original lease deadline.

| Concurrent shots | Training archives in sample | Shots/min |
|---:|---:|---:|
| 8 | 1,900 | 65.5 |
| 16 | 128 | 129.4 |
| 32 | 256 | 248.1 |
| 64 | 512 | 467.8 |

These are successive intervals on the same host, not repeated downloads of identical objects. Rates use service elapsed time, excluding imported archives. The first 64-worker sample delivered about 30 MB/s (**7.1×** the initial shot rate). No HTTP retries or failed shots were logged across the three increased-concurrency samples. The initial eight-worker log did not count recovered HTTP retries. Keep the cap at 64 on the shared public endpoint.

The first remaining-training audit stopped on flux-loop metadata without a physical unit. A missing required sensor or clock unit now masks the entire affected family for that shot; it does not remove a forecast window. A conflicting unit or an unexpected layout still stops the audit. Rerunning the development and audit checks changed only the audit-code hash. The fixed basis and schema, all measured statistics and all gates were identical.

Two later training archives had absent equilibrium chunks, one midplane landmark and part of one flux volume. After repeated HTTP 404, the controller requires S3 `NoSuchKey`, an exact match between standalone and consolidated array metadata, and Zarr v2 `fill_value: "NaN"` before materializing NaNs for that chunk. Each affected ZIP includes a private `sparse.json` record. Native Zarr 3.1.5 reading those two arrays with their chunks absent reproduced both decoded arrays exactly, including all NaNs. Neither shot was removed. The original geometry checks still reject missing landmarks and incomplete fields. For these sparse stores use the cloud prefetch step before standalone indexing; a plain `m_data.py` run on an empty cache will stop on those 404s.

The working directory is `/srv/tokop/m` on a persistent 120 GB block volume. The controller retrieves logs and aggregate summaries, **not** the new raw archives. Full payloads stay on the node for subsequent checks and in-cloud distribution. A scoped watchdog and two-hour lease bound the acquisition job. The controller charges elapsed time, including setup and transfer, to `artifacts/runs/m/acquisition-ledger.json` against the aggregate 12-hour budget. No automatic training launch. The other three M nodes were not allocated during acquisition.

Check from the controller with `uv run --locked python scripts/scw_m.py status` and `tail -f artifacts/runs/m/acquisition/monitor.log`. During the initial import the monitor samples the remote service log; after handoff `artifacts/runs/m/acquisition/campaign.log` is mirrored as well. Acquisition is complete; do not restart either downloader.

## Reproduction

Use the pinned task stores, full data audit, training windows and [ten-frame histories](../next/07-history.json). Commands below describe the order from a **fresh private cache**, not an instruction to restart completed jobs.

```bash
uv run --locked python scripts/m_data.py development
uv run --locked python scripts/m_zero.py development
uv run --locked python scripts/m_data.py audit
uv run --locked python scripts/m_zero.py audit
uv run --locked python scripts/m_payload.py pilot
uv run --locked python scripts/m_smoke.py
# Only after the audit passes:
uv run --locked python scripts/m_data.py train
uv run --locked python scripts/m_zero.py train
# Only after the independent remaining-training check passes:
uv run --locked python scripts/m_payload.py train
uv run --locked python scripts/m_data.py validation
uv run --locked python scripts/m_payload.py validation
```

- The training acquisition reuses the first 100 archives; the remaining-training gate excludes those 100 shots. The standalone data scripts do not allocate compute. The cloud deployment above uses one GPU-equipped host for staging. No test-stage command exists.
- `.cache/MAST-M1/` contains only the 32 allowlisted arrays or available subset from each selected store, including the sensor clocks and channel names. Source archives and all per-shot records under `artifacts/runs/m/` stay private. No changes to the earlier benchmark or energy caches. Acquisition is resumable by completed archive; the limit is 45 GB, retaining at least 25 GB local free space. The old local `artifacts/runs/m/train-cache.log` ends at migration.
- Check the hashes in the JSON summaries. Keep the original basis and schema. Rebuilding the SVD on a different linear algebra library can change coordinates and hashes; do not combine checkpoints across builds.
- The model sees only the six named input tensors. Historical EFIT fields, axis, signed span and 32 arc-length contour landmarks are loss targets. Every observed contour is resampled on the verified physical mesh. The magnetic field loss uses the full map, not its projection as a label. Missing frame index zero points to a dedicated all-NaN row.
- Estimate sensor moments on training historical slots and equilibrium moments on unique supported training frames. Do not normalize on the validation payload. A sensor with no training variation stays masked. Use benchmark training moments for profiles and actuator features. The score uses the separate pinned evaluator scales.
- Deterministic eviction panels are indexed by archive row in seed/epoch order, before batch shuffling. The effective batch supplies the loss denominators for every microbatch. The three loss components are tested for gradient equivalence under partitioning. The [profiling runner](../../scripts/m_profile.py) verified full-batch execution and exact restored predictions. Full comparison admission follows the measured projections, not probe scores.
