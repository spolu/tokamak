# E0 · From Gkeyll archives to E1

18 December 2026 · [Protocol](../../PROTOCOL.md#e0--ground-truth) · [Frozen splits](splits.json) · [Pilot method](train8-method.md)

**18 December scope update:** [train8 passed review](train8.md). Reuse those eight exports. Process the 24 additions and the 16 validation runs in parallel, one temporary CPU worker per run as capacity allows. The two cohorts are disjoint. No fitting, simulation, test access or expansion past train32 and its validation set.

## 1. Prove the path on 00222

- Use the original private Paris object, not another tape request. Pin the object version by ETag and enforce the manifest length, exact range responses and sender SHA-256. A multipart ETag is not a content hash.
- Read back the local capture. Check the directory, member boundaries and end padding. The pilot originals contain a terminal 256-byte htar consistency record and one zero block. Recognize only that exact metadata layout; never extract a supplied path.
- Catalog the complete run. Check the actual grid, geometry, controls, solver revisions, native precision, clocks, missing diagnostics, velocity maps and both species before accepting any product.
- Measure acquisition, hashing, indexing, reduction, storage and peak memory. A failed check blocks acceptance; keep evidence and fix the cause. Never substitute a run.

## 2. Finish all eight pilots

Use one CPU worker per run. Overlap independent input checks with the first extraction. Start the remaining reductions together once the canary passes. Preserve every original object and historical partial. Use only a verified local prefix when combining it with a new suffix. Keep private work directories, exclusive claims, bounded concurrency, independent shutdown timers and per-run receipts. Stop each worker after collection. Do not leave workers idle during scientific review.

| Product | Contents and checks |
| --- | --- |
| `core` | Native density, flow, directional temperatures and potential; coordinate maps, Jacobians, magnetic geometry and controls. |
| `extended` | Native moments, Hamiltonian/source diagnostics, signed transport and integrated series. Preserve raw restart histories and last-branch masks. |
| `kinetic` | Both species’ mapped 5D cell means, native timestamps and velocity maps. Reintegrate the full DG coefficients **before** reduction and compare with the saved moments. |

Construct `moment9` from the eight native moments and potential at load time. Check density, energy identities, float32 round trips, velocity and temperature recovery, spectra and signed fluxes. Record missing support and nonpositive values without interpolation, masking or clipping. Verify files against the export manifest on disk. Keep payloads, private logs, credentials and per-run hashes out of Git.

## 3. Review train8 before scaling

1. **Persistence at +2 µs.** Compare `moment9` and the original diagnostic representation on identical eight-frame histories. Use separate train8 scales and equal run weights. Report per-field MSE, invalid states, solver switches and the ten largest transitions’ share of error.
2. **Gkeyll vs Gkeyll.** Compare the preceding and final 200 µs at r/a = 0.9, 1.0 and 1.2. Report median/P90 profile, fluctuation, particle and heat flux, spectral, correlation, distribution and extreme-event differences. Recompute the signed transport independently. Do not move windows over missing frames or solver changes.
3. **Stationarity.** Check additional late windows where available. Separate transients, estimate autocorrelation and block uncertainty per observable, and mark drift or insufficient support inconclusive. These paired windows from one trajectory are not independent repeats.
4. **Restart reference.** Rescore the existing nine continuations with the measured training scales, retaining both flagged controls. Separate mean and fluctuation errors. This measures sensitivity, not an irreducible model loss.
5. **Accept or hold.** Reproduce the private scores and Markdown table with [the independent review](../../e0/review.py). Inspect all eight sets of timing, reconstruction, coverage and storage evidence. Pin the reviewed digest only after acceptance. Document actual timings, costs, failures and the E1 data contract.

## 4. Train32 and handoff

Reuse all eight accepted exports. Admit [only the 24 additions](../../e0/train32.py) with the pinned review. Schedule the largest first across available workers; bound scratch and concurrency by measured throughput and headroom. Verify each capture, export and durable copy before counting it. Stop at 32 training runs.

Fit normalization on train32 only. Freeze the loader, units, clocks, missing-frame rules, diagnostic tolerances and extraction recipe. Record actual sample counts and sizes, repeat the restart comparison with train32 scales and deliver a reproducible manifest for E1. No GPU is required for E0.

## 5. Validation · approved in parallel with step 4

Apply the frozen recipe to all 16 validation runs. A separate opt-in and the same reviewed pilot evidence are required. Extract per-run summaries independently; only score after fitting all scales and thresholds on the 32 training runs. Fill the E1 persistence and E3 Gkeyll-vs-Gkeyll columns, reporting both geometry groups separately. Do not tune against these results. The exploratory train8 tables do not replace them. The protocol’s other 192 training runs and all 16 sealed test runs remain outside this campaign.

### Training references for later comparisons

Freeze separately for `moment9` and native diagnostics, before scoring validation. For each observable and location, retain the median and P90 of absolute train32 A–B discrepancies (`train32.json → <state>.reference.discrepancies`). For later C–B / A–B ratios, use the training median as an absolute reference instead of dividing when the validation median is zero or ≤10⁻⁶ of the training median (a numerical safeguard, not a significance test). Report absolute errors and the training reference in native units; never replace the denominator with a fitted validation constant. A missing or under-sampled reference is inconclusive, not a pass. These are empirical comparisons, not confidence bounds.

For signed flux comparisons across observables, scale the absolute difference by the median of the 32 absolute training A means at the same radius. If that scale vanishes, report only the dimensional discrepancy. Never divide by a near-zero signed validation flux. Report both signed means as well as the discrepancy. Thresholds for extremes are three times the median training A fluctuation RMS per signal and radius. These conventions do not authorize a different cohort or an E7 fit.

## 6. Storage and cleanup

Keep original archives private. The [reduced exports](EXTRACT.md) use a separate Paris Multi-AZ bucket with public listing and read-only access under `v1/{train,validation}/<id>/`. Preserve the three bundles, native clock and revision indices, reconstruction, reference and stability summaries. A run counts as stored only after every file matches its local SHA-256 on a fresh GET and the object listing matches the inventory. Write `_verified.json` last, without overwriting existing keys. Never publish credentials, signed URLs or private logs.

For each of the 40 new runs, enforce the approved lease (four hours maximum, 3½ hours for the 15K allocation). After independent export verification, release the temporary IP, delete the worker and both dedicated volumes, then verify all three resource types are absent in Scaleway. Match IDs against creation receipts. Stop failed workers for inspection and complete cleanup once resolved. Preserve both object buckets.

The eight pilot servers were deleted after export readback. The first 27 workers checked the original disk inventory before recording each cleanup. After those checks, all 23 approved historical disks (3.96 TB) were deleted and verified absent. The [final wave](cost.md) checked a fresh inventory, finished the remaining 13 runs and verified all instances, disks and temporary IPs gone. [Results and E1 handoff](train32.md).
