# Train8 · native diagnostic checks

**18 December · original archive format.** All eight pilots have the expected root and the same terminal metadata layout: a regular 256-byte `HTAR_INX` consistency record at a numeric `/tmp/HTAR_CF_CHK_…` name, 256 bytes of zero padding and one 512-byte zero block. Verified the actual trailers by bounded reads, not by assuming two zero blocks. [The parser](../../e0/native.py) accepts only this final record shape and never writes an archive path. Header and trailer checks are not a full integrity check. See the [execution plan](PLAN.md).

**17 December · extended 00192 prefix.** The final tape attempt added 109.47 GB to this run. Header support now spans frames 0–623 for both species, potential and `core`, plus 125 paired kinetic frames. That brought header-aligned `moment9` coverage to 2,315 frames in four simulations. The 1,691 decoded frames below refer to the earlier cut, not this new inventory.

**14–16 December 2026 · partial archives.** These are extraction checks, not a passed pilot, a scientific floor estimate or evidence of training quality. Selected complete members only. Neither data nor per-cell derivatives are published. [Attribution and release terms](README.md)

## What the five partial archives contain

**16 December, 10:57 CET · 1,691 consecutive nine-field frames across three runs.** We decoded every `moment9` member on the observed time axes of 00193, 00220 and 00221. All three have both species and potential at every observed electron frame. This confirms the [earlier size-based prediction](https://github.com/spolu/tokamak/commit/c684bf7), not the end of any simulation. The five prefixes total 783.07 GB; none is a complete archive.

| Run | Saved GB | Electron 4 | Ion 4 | Potential | Matched `moment9` frames | Matched 5D pairs | Cut inside |
|---|---:|---:|---:|---:|---|---:|---|
| 00192 | 78.82 | 624 | 0 | 0 | — | 0 | Electron source |
| 00193 | 203.58 | 645 | 645 | 645 | 0–644 | 129 | Ion source |
| 00194 | 128.76 | 660 | 0 | 660 | — | 9 | Ion distribution |
| 00220 | 197.02 | 521 | 521 | 521 | 0–520 | 105 | Ion source Hamiltonian moments |
| 00221 | 174.89 | 525 | 525 | 525 | 0–524 | 105 | Ion source |
| **Total** | **783.07** | **2,975** | **1,691** | **2,351** | **1,691** | **348** | |

**Inventory.** Each worker verified the saved prefix against its disk SHA-256 before any new archive request. The [scanner](../../e0/prefix.py) read headers of complete members only. Species columns count frames with all four native moments (`M0`, `M1`, `M2par`, `M2perp`). All matched 3D fields have exactly equal native timestamps within each frame and share a 36 × 24 × 16 grid and solver revision. The three runs also have the original `core` diagnostics on the same frames, and 339 simultaneous pairs of distribution headers every fifth frame (~10 µs). The other nine pairs, from 00194, are **not** contiguous. The tar groups files by quantity, not simulation time.

**Payload check.** For the three matched runs, reread all **15,219** target members (13,469,946,057 bytes). The [native decoder](../../e0/native.py) checked element sizes and MPI box coverage, then Postgkyl decoded all eight float64 DG coefficients per cell. All coefficients and float32 cell means (constant mode divided by √8) were finite. We rechecked run, frame, time and revision, with no interpolation or filtering. This was an in-memory check, not a stored export. The nine fields alone would occupy **841,549,824 bytes** at float32. Eight-frame histories leave **1,667** one-step targets, not independent samples.

**Missing geometry.** No prefix contains `jacobgeo` or `mapc2p`. The available frames support preliminary persistence and field statistics, not the prescribed radial transport or absolute 5D moment reconstruction checks. The last 200 observed frames of each matched run stay within one solver revision, but an incomplete tar cannot certify that those are the final windows. No train8 baseline, training normalization or train32 admission follows from this scan.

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
