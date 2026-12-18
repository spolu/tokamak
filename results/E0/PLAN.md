# E0 · From Gkeyll archives to E1

18 December 2026 · [Protocol](../../PROTOCOL.md#e0--ground-truth) · [Frozen splits](splits.json) · [Pilot method](train8-method.md)

**Priority: finish train8, then process the other 24 runs in train32.** The 16 validation archives may be staged in parallel. Do not process them without a separate go-ahead. No fitting, simulation, test access or expansion past train32 in this pass.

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

## 5. Separate validation decision

After approval, apply the frozen recipe to all 16 validation runs. Fill the official E1 persistence and E3 Gkeyll-vs-Gkeyll columns, reporting both geometry groups separately. Do not tune against these results. The exploratory train8 tables do not replace them. The protocol’s other 192 training runs and all 16 sealed test runs remain outside this campaign.
