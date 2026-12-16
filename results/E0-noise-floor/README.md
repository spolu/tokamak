# E0-noise-floor · one-frame Gkeyll restarts

**First continuation underway; 0/9 verified endpoints at 14:13 CET on 16 December.** How much does a small change in the kinetic state affect the next observed frame? Do different distributions with the same eight resolved moments also predict the same next frame?

Use a single [train8](../E0/README.md) simulation, `00193` (κ = 1.7, δ = −0.6, 0.5 MW). Use three checkpoints and three branches at each. Advance once to the archived **next 3D timestamp**, not one solver timestep or one kinetic output interval. Each restart takes many adaptive timesteps. No fitting or test data.

| Phase to probe | Native frame | Start → target (µs) | Solver revision |
|---|---:|---:|---|
| Initial transient | 25 | 50.001747 → 52.000825 | [75c25360e3de](https://github.com/gkeyllorg/gkeyll/tree/75c25360e3deae1c3209b9c8ba1b8a197560d170) |
| E×B development window | 125 | 250.002249 → 252.003449 | 75c25360e3de |
| Late turbulence | 550 | 1100.031751 → 1102.031572 | [6362e2a19fa5](https://github.com/gkeyllorg/gkeyll/tree/6362e2a19fa52eb7fc095023a14a2939504ecacc) |

These times follow [Hoffmann et al., §IV.A](https://arxiv.org/pdf/2605.01117v3#page=4), not a claim that every run makes the same transition at exactly 250 µs. An edge flow proxy rises locally over 240–260 µs, but a stronger rise already occurs around 60–80 µs. We checked the RMS over radial cells 5–11 of `−∂x mean_y(ϕ) / mean_y(B)` at the outboard midplane (cell 8), using cell means and centered differences. This proxy does not reconstruct the full drift. Late-time particle energy varies less over the ±10 µs neighborhood than at either earlier origin. This does not establish stationarity. The solver revision also changes between the second and third checkpoints. Compare **within** origins, not only across them.

## Paired design

- **A — unchanged.** Reload the exact saved electron and ion distributions. Compare A to the archived next frame to measure restart mismatch. The source run used two A100s; the restart target is one RTX PRO 4500 Blackwell GPU per branch. Rebuilding the field, resetting adaptive timesteps and source state, or changing the parallel reduction order can change the trajectory.
- **B — tiny perturbation.** Add a small parallel-velocity slope to both species (zero-based hybrid mode 4, ε = 10⁻¹⁰). **B − A** measures sensitivity to that perturbation plus numerical variability. It does not isolate roundoff.
- **C — unresolved kinetic perturbation.** Change the mixed parallel-velocity × magnetic-moment coefficient (mode 15, ε = 10⁻³). **C − A** probes sensitivity to kinetic information absent from one `moment9` snapshot. It does not establish a lower bound for a model given eight history frames. B and C differ in both magnitude and direction.

Both additions are `ε × f₀ × cos(2π(j+½)/24)` in each velocity cell, where `f₀` is the native constant coefficient and `j` the global binormal index. Leave the outermost x and z cells unchanged to avoid directly perturbing boundary data. No clipping, masking or filtering of evaluated cells. This is a prescribed numerical perturbation, not a sampled distribution of physically likely states.

Report full-grid per-field RMS differences at the origin and endpoint, in native units and relative to the archived one-step change when nonzero. Report initial field mismatch separately. A slight departure from the archive does not invalidate the paired comparisons. Investigate large discrepancies, especially in the starting moments or potential, before attributing divergence to unresolved physics. One trajectory per branch cannot estimate a stochastic noise distribution, a Lyapunov exponent or an irreducible error floor.

## Input checks · 16 December 2026

- Read the stopped worker's existing partial archive on a read-only mount. Copied and independently hashed **377 complete members (3,447,970,409 bytes)** including six native distribution files and matched references. All decoded with Postgkyl. Source worker stopped and IP released after 114 s (~€0.007 compute/IP). No additional archive download or verified full export.
- Verified both MPI blocks per distribution on the 36 × 24 × 16 × 12 × 8 grid, 48 float64 coefficients per cell. Reassembled all 18 branch/species files independently and matched their planned SHA-256 values.
- **C changes the kinetic state without changing the eight moment contractions.** Across both species and all three origins, relative coefficient L2 changes were 5.72 × 10⁻⁴ to 6.30 × 10⁻⁴ for C, and 5.72 × 10⁻¹¹ to 6.30 × 10⁻¹¹ for B. Reintegrated the arrays with [our contraction code](../../e0/physics.py) and independently with the [native C kernels](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/ker/gyrokinetic_mom/gyrokinetic_mom_3x2v_ser_p1.c), identical in both revisions. For C all coefficients of M0, M1, M2par and M2perp **before spatial Jacobian division** matched A bit-for-bit. M3perp changed in every case (relative L2 8.77 × 10⁻⁵ to 3.62 × 10⁻⁴). B changed M1 and M2par, not M0 or M2perp.
- The partial archive lacks `jacobgeo`. These are comparisons of velocity contractions at fixed geometry, not an absolute validation of density. The solver must regenerate the geometry and potential. **The ninth channel, ϕ, still requires a post-restart check.**

## Reproduction

Follow the [source attribution and usage terms](../E0/README.md). Keep the native data, branches and run manifests private. For each origin stage the original `elc` and `ion` files, the nine required diagnostic files at both timestamps, both `mapc2p_vel` files and `bmag_corn`, preserving basenames. Use the [published scan input](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c).

```sh
uv run --locked python -m e0.noise PRIVATE/native PRIVATE/inputs
uv run --locked python -m e0.noise_run deck tcv_miller_scan_input.c PRIVATE/restart.c
```

[Preparation](../../e0/noise.py) reads the original MPI layout and saves replacement coefficients, not rounded kinetic exports. The [bounded driver](../../e0/noise_run.py) verifies the source digest, retains the original physics setup and restart call, bounds the simulation name, and replaces the normal output loop. It writes the recomputed origin diagnostics **before** advancing and limits the last solver step to land on the exact archived target. Input files are never used as writable output paths. Each case requires its own new directory and a matching revision-specific executable. A process exit alone does not certify a result.

## First control: live origin check (not an endpoint)

Both solver revisions linked on the dual RTX node. At 14:08:40 CET the queue started 25-A on GPU 0. The solver loaded the two archived MPI blocks per species on a single GPU and wrote the recomputed origin before its first update. Compared with the archived frame 25, across all 13,824 cells:

| Channel(s) | Relative RMS of cell means | Relative DG L2 | Different float32 cell means |
|---|---:|---:|---:|
| Eight moments (range over channels) | 5.39–6.06 × 10⁻¹³ | 1.41–1.49 × 10⁻¹² | 1 of 110,592 (electron M1) |
| Potential | 2.54 × 10⁻⁵ | 3.22 × 10⁻⁵ | 1,142 of 13,824 |

The potential difference is 1.06 × 10⁻⁴ of the archived 25→26 RMS increment. The recomputed potential is close, **not identical**. This only tests restart initialization against the source, not C versus A or the evolved frame. Confirm against the completed receipt before treating these as final.

The first 50 updates advanced 0.123 µs (6.15% of the interval) in 195 s after the origin write, about 3.90 s/update. Sampled GPU memory peaked at 18,705 MiB of 32,623 MiB during this early check. This fits one GPU so far. Neither the adaptive timestep nor throughput is guaranteed to persist.

## Running and scoring on Blackwell

One Paris node with two 32 GB RTX PRO 4500 Blackwell Server Edition GPUs, driver 580.178.04. Build each pinned solver separately with CUDA 12.8.1 (`sm_120`), cuDSS 0.7.1, SuperLU 7.0.0 and OpenBLAS. The pinned solver sources include `cuDSS.h`; the toolkit directory aliases that filename to the newer `cudss.h`. No source kernel changes. Supply the correct 12-character `GIT_TIP` when building from tarballs. Check the linked libraries and GPU architecture before admission.

Use a separate `PRIVATE/<revision>/restart` executable and matching `libg0gyrokinetic.so` per revision. With dependencies on the library search path, an example for the first control is:

```sh
CUDA_VISIBLE_DEVICES=0 python3 -m e0.noise_run run PRIVATE 25 A
uv run --locked python -m e0.noise_score PRIVATE 25 A
```

Start 25-A alone. Check peak memory, step timing, timestamps, field finiteness and archive agreement before parallel work. Keep all three branches of an origin on the same physical GPU. All runs are single-rank. The solver's [serial reader](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/core/zero/array_rio.c#L301) iterates MPI ranges. The [restart routine](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/apps/gyrokinetic.c#L2898) recomputes the evolving field from the distributions, not from an archived potential. Time-integrated boundary-flux restart diagnostics are disabled in this deck.

[Scoring](../../e0/noise_score.py) checks the source plan, both species’ restart digests, output digests, matching executable within each pair, exact timestamps, physical grid, polynomial order and solver revision. At each endpoint report the following, separately per channel:

- Cell-mean RMS difference in native units, divided separately by the reference RMS and by the archived RMS one-step increment. The denominator for the increment is the same for all branches. A zero denominator yields no ratio.
- Relative L2 and bitwise equality over **all eight DG coefficients** per cell. Float32 equality of cell means alone can hide a nonzero difference.
- Count of cells that would differ after float32 export. For the two supplementary M3perp checks only, use the existing export unit of 10³⁰ s⁻³ before casting. Electron M3perp exceeds unscaled float32 range in these checkpoints. Compute RMS differences from float64 values, not from the cast.

The live `--initial-only` preview lacks the solver completion receipt and is not a verified result. An archive-against-itself test on the RTX host passed for all three origins and both endpoints, including M3perp. That tests the scoring path, not restart fidelity.
