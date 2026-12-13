# M · Maximal neural models

[Current design](../../M_EXPERIMENTS.md) · [Frozen resource and data gates](../../configs/m1.yaml) · [M-0 pilot](M-0-pilot.md) · [M-1 CPU smoke](M-1-smoke.json)

## Status

The first 20 development and next 80 audit shots are training discharges, selected by manifest order. No validation forecasts or official test shots contributed to these checks. The [development](M-0-development.json) and [audit](M-0-audit.json) estimates measure representation error of known fields, **not** magnetic prediction skill. Both arrays of estimates contain the median and 90th percentile across shot medians in that order. The gradient metric uses the Euclidean norm of the concatenated vertical and radial gradients in physical coordinates. The 256 basis vectors were fixed before measuring the 80-shot cohort.

All eight M-1 architecture/actuator combinations passed a disposable one-update CPU integration check: 1,000 windows from those 100 training shots were assembled, 32 windows sampled with the same order and masks, eight checked after the update for leakage. The payload held 5,496 distinct valid shot–time maps, reused across overlapping histories, and 715 supported origins. Of the 115 sensor slots, 111 had training variation in that pilot. No pilot weights were retained. No loss or evaluation score from that step is used to rank models.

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

- The training acquisition reuses the first 100 archives; the remaining-training gate excludes those 100 shots. CPU acquisition and validation do not allocate GPUs. No test-stage command exists.
- `.cache/MAST-M1/` contains only the 32 allowlisted arrays or available subset from each selected store, including the sensor clocks and channel names. Source archives and all per-shot records under `artifacts/runs/m/` stay private. No changes to the earlier benchmark or energy caches. Acquisition is resumable by completed archive; the limit is 45 GB, retaining at least 25 GB local free space. Follow `artifacts/runs/m/train-cache.log`.
- Check the hashes in the JSON summaries. Keep the original basis and schema. Rebuilding the SVD on a different linear algebra library can change coordinates and hashes; do not combine checkpoints across builds.
- The model sees only the six named input tensors. Historical EFIT fields, axis, signed span and 32 arc-length contour landmarks are loss targets. Every observed contour is resampled on the verified physical mesh. The magnetic field loss uses the full map, not its projection as a label. Missing frame index zero points to a dedicated all-NaN row.
- Estimate sensor moments on training historical slots and equilibrium moments on unique supported training frames. Do not normalize on the validation payload. A sensor with no training variation stays masked. Use benchmark training moments for profiles and actuator features. The score uses the separate pinned evaluator scales.
- Deterministic eviction panels are indexed by archive row in seed/epoch order, before batch shuffling. The effective batch supplies the loss denominators for every microbatch. The three loss components are tested for gradient equivalence under partitioning. Full-size CUDA memory, hardware timing, checkpoint recovery and campaign admission still need verification.
