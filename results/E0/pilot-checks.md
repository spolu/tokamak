# Train8 · native diagnostic checks

**14 December 2026 · partial archives.** These are extraction checks, not a passed pilot, a scientific floor estimate or evidence of training quality. Selected complete members only. Neither data nor per-cell derivatives are published. [Attribution and release terms](README.md)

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

## Integrated clocks

The native integrated diagnostic streams contain repeated timestamps and backward jumps of up to ~8 µs. Independent parsing of the binary chunks reproduced the Postgkyl clocks and values exactly for electron inventory, adaptive particle sources and lower radial boundary losses in 00192 and 00220. This is not a loader artifact. At some equal timestamps the values differ.

| Electron integrated moments | Raw rows | Equal adjacent times | Backward jumps | Rows on latest branch | Median interval on branch |
|---|---:|---:|---:|---:|---:|
| 00192 | 67,912 | 692 | 16 | 62,320 | 20.05 ns |
| 00220 | 56,600 | 580 | 14 | 52,020 | 19.99 ns |

Keep **every** native row in write order. Provide a separate boolean `latest_branch` mask: a row survives iff its time is strictly earlier than all later writes. A restart supersedes the earlier overlapping continuation. Never sort and splice, average duplicate values or treat rolled-back rows as extra samples. This convention is for the integrated streams only. Check it against full captures and restart provenance before using it for balance measurements.

Next gate: verified downloads, complete inventories, both species including density and higher moments, grid/clock agreement, all three bundle hashes and sizes, and the [train8 same-run reference](train8-method.md).
