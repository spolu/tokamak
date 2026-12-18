# E0 · Train8 extraction review

18 December 2026 · [Plan](PLAN.md) · [Method](train8-method.md) · [Dataset, attribution and scope](README.md) · [Extraction recipe](https://github.com/spolu/tokamak/tree/0ce93062e01d56ae0e57fdf0a57f738b0b5ee2b0/e0)

**Accept the extraction recipe for the 24 additional training runs.** All eight pilot archives passed sender SHA-256, independent disk readback and catalog checks. Workers verified the three exports against their file manifests. The offline review reproduced the scores and table and checked signed transport independently. This is a training diagnostic from one shape group, not a validation score or a claim of stationarity.

## What was measured

| Quantity | Train8 |
|---|---:|
| Original tar archives | 1,782,984,689,664 bytes |
| Core | 2,363,758,344 bytes |
| Extended | 8,647,264,590 bytes |
| Kinetic | 10,075,494,545 bytes |
| **Three bundles** | **21,086,517,479 bytes (84.6× smaller)** |
| 3D frames / eligible next-frame targets | 4,734 / 4,670 |
| Paired electron and ion 5D frames | 949 |
| Nine forecast fields alone, float32 | 2,355,941,376 bytes (view, not an extra export) |

All eight grids are 36 × 24 × 16 with 12 × 8 velocity cells per species. The observed 3D intervals were 1.996–2.008 µs and the paired kinetic intervals 9.997–10.006 µs (rounded). No missing core or kinetic frames or missing extended channels. All 18 integrated series per run retain the original rows and restart masks. No gaps were flagged on the latest branches. Every A/B pair stayed within one solver revision.

## Acceptance checks

- Reintegrating the native distributions gave a worst modal RMS discrepancy of **5.54 × 10⁻¹¹** relative to the peak RMS of the same component in its run. At the near-zero initial parallel momentum, relative errors against that single frame can exceed one. The initial absolute M1 residual was below 2.85 × 10⁻¹⁵ of the corresponding peak signal. Do not interpret that frame’s relative error as a finite-flow discrepancy.
- Both M0 channels match the diagnostic densities at export precision. The M2 component-sum discrepancies were below 3.22 × 10⁻⁸ relative RMS. The independent midplane drift and transport reconstruction from the original diagnostics agreed within 3.02 × 10⁻⁷ relative RMS.
- Dividing cell means does **not** exactly recover native flow or temperature. Across paired midplane samples the worst per-run relative RMS discrepancies were 6.83% for parallel flow, 0.88% for scalar temperature and 0.037% for particle flux. Keep the native diagnostic cross-check separate from model error.
- Nonpositive densities and temperatures occur on the full grid. No cells were clipped or excluded. Neither species had nonpositive density on the paired midplane support. Full-field persistence uses only consecutive histories of eight true frames.

## Implications for E1

The +2 µs `moment9` persistence MSE is **0.17249** with train8 scales and equal weights across runs and fields. Electron M1 accounts for **79.36%** of that loss. Report channel-level skill alongside the objective. Across all pilot runs and forecast fields, the ten largest cell transitions contributed at most **0.057%** of a field’s persistence squared error. The corresponding median for the original electron parallel temperature was **99.95%**. These are different targets, not a model improvement.

Using train8 scales on the [existing restart experiment](../E0-noise-floor/README.md), A/archive MSE was **0.007053**, or **6.36% of persistence on those same three starts** (0.11084). A/B was 2.73% and A/C 1.32%. The two flagged controls remain included. Never use the full-pilot persistence denominator for this comparison or treat these numbers as a theoretical lower bound.

## Limits and decision

The two final 200 µs windows show observable-dependent drift and sampling limitations. At the separatrix, the drift screen flagged five of eight electron-density fluctuation comparisons and four of eight electron conductive heat-flux comparisons. The additional six 100 µs windows per trajectory gave 46 of 48 windows on the final solver revision; two earlier windows crossed a revision change. Do not shift the prescribed windows or turn these training discrepancies into universal tolerances.

The private review includes both representations, full A/B tables, uncertainty flags, late-window checks, reconstruction residuals and receipt hashes. Preserve all eight outputs. Reuse them without recomputation, fit training scales again on train32, and keep validation staged only. No test access, model training or solver work.
