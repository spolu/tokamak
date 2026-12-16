# Train8 · native diagnostic checks

**14–16 December 2026 · partial archives.** These are extraction checks, not a passed pilot, a scientific floor estimate or evidence of training quality. Selected complete members only. Neither data nor per-cell derivatives are published. [Attribution and release terms](README.md)

## What the five partial archives contain

**16 December · inventory from earlier scans, not new downloads.** The tar files are uncompressed. Each complete member before the cut can be read separately. Members are grouped by diagnostic, not by simulation time: a third of an archive can contain hundreds of electron frames but no matching ion series. Ignore the interrupted member. No missing quantity or time step is filled in.

| Run | Retained GB | Electron 3D frames per moment seen | Electron 5D snapshots seen | Estimated GB through ion moments |
|---|---:|---:|---:|---:|
| 00192 | 78.82 | 624 | 125 | 188.72 |
| 00193 | 203.58 | 645 | 129 | 194.92 |
| 00194 | 128.76 | 660 | 132 | 198.90 |
| 00220 | 197.02 | 521 | 105 | 158.84 |
| 00221 | 174.89 | 525 | 105 | 158.44 |

The first two count columns come from complete tar members, not a check of every payload. We counted **2,975 frames per electron moment** (`M0`, `M1`, `M2par`, `M2perp`) and **596 electron distributions**. On the observed 36 × 24 × 16 grid, those four fields would occupy 658 MB as float32 cell means. The electron distributions would add 3.16 GB at 12 × 8 velocity cells per spatial cell. These sizes exclude metadata and other diagnostics. We also saw 521 and 525 potential frames for 00220 and 00221 respectively. An earlier scan of 00220 reached 77 ion distributions; that count is not a continuous time interval. The current larger cuts have not been fully indexed.

**Estimate, not evidence of ion coverage.** In 00221 we saw the start of the ion distributions near the archive midpoint. Assume the same ordering as for electrons: distributions, then BiMaxwellian, Hamiltonian and seven scalar moment series, before the large source files. Add to half the listed size the observed electron counts times the corresponding native member sizes (509,608,382; 3,539,281; 2,654,545; and 885,073 bytes per scalar file, respectively), rounding each file up to a 512-byte boundary and adding a 512-byte tar header. This puts **00220, 00221 and 00193** past the estimated end of the ion moments by ~38, 16 and 9 GB respectively. Differences in ordering, source output or species coverage could invalidate this estimate.

If all nine native series line up in those three runs, they would give **1,691 frames (~842 MB)** of `moment9` values before history requirements. First index the retained files and intersect by run, frame, grid, native time and solver revision. Check geometry separately: even complete moments and potential do not establish that the spatial Jacobian and maps needed for transport and reconstruction are present. Partial checks cannot certify a complete run, the final pair of windows or the train8 baseline.

## Rare native cells dominate the one-step error

**Two prefixes, not a train8 score.** Scanned the complete electron BiMaxwellian members in the saved prefixes of 00220 (frames 0–520) and 00221 (0–524). Used the native float64 DG cell means over the full 36 × 24 × 16 grid. For each field separately, divided the sum of the ten largest squared copy errors by the sum of all squared copy errors at eligible +2 µs targets, starting at frame 8. This share is invariant to a fixed per-field standardization. Two transitions can touch the same outlier.

| Run | Eligible cell transitions | Density | Parallel flow | Parallel temperature | Perpendicular temperature |
|---|---:|---:|---:|---:|---:|
| 00220 | 7091712 | 0.022% | 93.48% | **99.97%** | 93.35% |
| 00221 | 7147008 | 0.021% | 67.75% | **96.09%** | 76.55% |

The largest absolute parallel-temperature cell in each prefix occurs at frame 65 (~130 µs), with negative cell-mean density. That single cell accounts for 95.6% and 39.5%, respectively, of the within-run sum of squared deviations of parallel temperature from its own mean. **The scale as well as the loss can be dominated by a few cells.** The three candidate midplane cuts in the final 200 observed frames had no nonpositive electron densities or directional temperatures. That does not clear other fields, earlier times, or the full grid.

Cross-check: decoded native 3D MPI boxes separately from Postgkyl for frames 55, 60, 65, 70, 75, 425 and 520 in both prefixes. All BiMaxwellian coefficients matched exactly. Reintegrating the simultaneous 5D electron distributions reproduced the native parallel flow and both directional temperature diagnostics, including the spikes (maximum component-wise relative DG L2 < 3.6 × 10⁻¹³). The [solver](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/zero/gk_maxwellian_moments.c#L154-L197) divides by the Jacobian-weighted density before removing the spatial Jacobian from the saved density. Both worst cells have negative weighted density and activate the [corner fallback](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/core/ker/bin_op/binop_div_set_3d_ser_p1.c). These are native diagnostic values, not float32 conversion artifacts. This does not establish why the density became negative.

**No filtering.** Retain all runs, frames and values. The [pilot table](../../e0/floor.py) will report raw persistence plus concentration and nonpositive-state checks on the actual float32 exports. Separate any subsequent proposal to change the training objective or support from this extraction audit.

## Native moments on the same cells

**The largest ten transitions account for less than 0.04% of squared copy error in every electron moment tested.** This is a concentration check, not a reduction in forecast MSE. The moment fields and the ratio fields have different physical meanings.

Repeated the scan on the same complete electron frames in both prefixes. Read `M0`, `M1`, `M2par`, `M2perp`, `M2` and `BiMaxwellianMoments` directly from matching native files. Checked frame IDs, clocks and solver revisions, then cast the cell means to the export precision (`float32`) before differencing in `float64`. For each channel, rank all eligible squared increments independently and sum the largest ten. No clipping, masking or recomputation of moments from ratios.

| Electron channel | 00220 · top ten share | 00221 · top ten share |
|---|---:|---:|
| Density (`M0`) | 0.0223% | 0.0207% |
| Parallel flow | 93.48% | 67.75% |
| Parallel momentum (`M1`) | 0.0381% | 0.0244% |
| Parallel temperature | 99.97% | 96.09% |
| Parallel energy (`M2par`) | 0.0324% | 0.0174% |
| Perpendicular temperature | 93.35% | 76.55% |
| Perpendicular energy (`M2perp`) | 0.0319% | 0.0161% |

`M0` and the BiMaxwellian density agree exactly after rounding. Relative RMS of `M2par + M2perp − M2` against `M2` is below 3.2 × 10⁻⁸ for both runs. These are **two electron-only prefix checks**, not complete exports, ion checks, validation results or proof of recovered transport. [Matched train8 procedure](train8-method.md)

## Two magnetic fields, two different jobs

The release contains both `bmag` (interior projection) and `bmag_corn` (corner projection). The [Gkeyll moment dispatcher](https://github.com/ammarhakim/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/zero/gkyl_mom_gyrokinetic_priv.h#L585-L598) reads **geo_corn.bmag** for M2⊥. By contrast, the [PyGkyl analysis](https://github.com/Antoinehoff/personal_gkyl_scripts/blob/f8320cb183adfc5eba520c997cc7bf8ef679bfe5/pygkyl/pygkyl/classes/dataparam.py#L86-L88) uses **bmag** for radial drift. Preserve both. Using the latter for perpendicular velocity integration gave an erroneous ~0.3–0.4% residual on the initial probes.

Checked 15 native electron snapshots against simultaneous 3D BiMaxwellian diagnostics. Used frames 0, 5, 310, 610, 620 for 00192 and 0, 5, 260, 510, 520 for 00220 and 00221. The latter run was checked after identifying the projection mismatch. Reintegrated all 48 modes on the mapped 12 × 8 velocity grid before cell averaging, comparing all eight spatial modes per component. The configuration Jacobian cancels from these velocity and temperature ratios; this does **not** check absolute 5D → density integration.

| Check | Largest error in sample |
|---|---:|
| Parallel temperature / mass, relative L2 | < 6.3 × 10⁻¹⁶ |
| Perpendicular temperature / mass with corner projection, relative L2 | < 7.4 × 10⁻¹⁶ |
| Parallel velocity, relative L2 at noninitial frames | < 5.1 × 10⁻¹⁵ |
| Parallel velocity at initialization, absolute RMS over DG coefficients | < 3.5 × 10⁻¹⁰ m/s |
| 3D M0 vs 3D BiMaxwellian density, relative L2 | < 3.2 × 10⁻¹⁶ |

Initial parallel velocity is numerically near zero; a relative error there is not informative. The exporter now logs residual and reference RMS alongside relative errors. The sampled 3D configuration output interval is ~2 µs and the sampled kinetic interval ~10 µs.

## Solver revision changes within runs

In four partial archives the solver hash changes **within the time history**, not just between geometry and kinetic files. The first hash matches the release notes. The [second revision](https://github.com/gkeyllorg/gkeyll/compare/75c25360e3de...6362e2a19fa5) is 79 commits ahead. The diff includes field-solver changes but not the native 3x2v P1 moment kernel. Matching layouts do not establish numerical equivalence.

| Run | Electron BiMaxwellian frames seen | First frame at `6362e2a19fa5` | Last 200 observed frames |
|---|---:|---:|---:|
| 00193 | 0–644 | 285 | 445–644 |
| 00194 | 0–659 | 290 | 460–659 |
| 00220 | 0–520 | 225 | 321–520 |
| 00221 | 0–524 | 230 | 325–524 |

Before the indicated frame, the hash is `75c25360e3de`. The time axis stays contiguous across each switch. The largest observed absolute offset from the nominal 2 µs clock is 40.1 ns (rounded). For 00221 the potential and electron BiMaxwellian clocks match exactly on all 525 frames. All four candidate pairs lie after the switch **on this support**. Full archives and matching ion coverage remain necessary.

Store solver hashes per frame in all three bundles and non-frame header hashes separately. Reject unknown frame hashes, conflicting hashes at one frame, reversals and layout changes. Never slide the reference windows to avoid a switch. Keep all adjacent pairs for persistence and log the squared-error contribution from switch pairs separately.

## Integrated clocks

The native integrated diagnostic streams contain repeated timestamps and backward jumps of up to ~8 µs. Independent parsing of the binary chunks reproduced the Postgkyl clocks and values exactly for electron inventory, adaptive particle sources and lower radial boundary losses in 00192 and 00220. This is not a loader artifact. At some equal timestamps the values differ.

| Electron integrated moments | Raw rows | Equal adjacent times | Backward jumps | Rows on latest branch | Median interval on branch |
|---|---:|---:|---:|---:|---:|
| 00192 | 67,912 | 692 | 16 | 62,320 | 20.05 ns |
| 00220 | 56,600 | 580 | 14 | 52,020 | 19.99 ns |

Keep **every** native row in write order. Provide a separate boolean `latest_branch` mask: a row survives iff its time is strictly earlier than all later writes. A restart supersedes the earlier overlapping continuation. Never sort and splice, average duplicate values or treat rolled-back rows as extra samples. This convention is for the integrated streams only. Check it against full captures and restart provenance before using it for balance measurements.

Next gate: verified downloads, complete inventories, both species including density and higher moments, grid/clock agreement, all three bundle hashes and sizes, and the [train8 same-run reference](train8-method.md).
