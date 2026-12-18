# E0-noise-floor · one-frame Gkeyll restarts

**[18 December · Adaptive clocks and ω_H](clock.md).** 550-A and C accepted 710 steps each, but all 29 logged step sizes differed. A cold-electron calculation predicts a spatial mode pair that captures 87.5–89.0% of the mean-y potential gap’s radial gradient energy. This makes timestep convergence a priority, not a proven explanation. [Figure](clock.png) · [Frozen-scale comparisons](../E0/train32.md#existing-kinetic-restart-comparisons)

**17 December 2026 · 9/9 endpoints verified.** All three A/B/C triples finished. The collection-only reboot retrieved the two outstanding cases; it did not rerun the solver. Seven endpoints passed without a warning. Two unchanged controls exceeded the archive agreement threshold. Both passed file integrity checks and remain flagged.

**Nine-case report:** [PDF](draft/report.pdf) · [Markdown](draft/report.md). Across three starts in run `00193`, restarting Gkeyll gave **93.8% lower one-step MSE than persistence**. Matching that result from eight observed frames would be a strong empirical benchmark, not evidence of an irreducible loss floor. No model was trained.

Working draft based on the [TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) by Antoine C.D. Hoffmann et al. See the [simulation study](https://doi.org/10.1088/1741-4326/ae4eff) and [usage terms](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/SCANDATA.md). Author approval and co-authorship remain unconfirmed.

## Interim results · first seven collected cases

At frame 25, A and C started with identical float32 values in all nine observed fields. Two microseconds later, their potential differed by **15.26 V RMS**, almost entirely in the binormal mean. The tiny B perturbation also produced a large difference in nearly the same spatial pattern, with opposite sign. These observations do not isolate kinetic closure error.

[One-step standardized MSE](loss.md) uses the E1 formula with provisional scales from three archived starts. The A/B loss averages **0.003269**, or **2.67%** of persistence. This is a sensitivity comparison, not a model loss floor. The field-specific RMS percentages below use a different denominator.

Percentages compare RMS differences to the **archived one-frame increment** of each field. Fluctuation columns subtract the binormal mean at each (x, z) from both numerator and denominator before computing RMS. [All nine fields, both timestamps and float32 counts](comparisons.md).

| Origin | Comparison | Steps | Wall (min) | Potential | Potential fluct. | Electron M1 | Electron M1 fluct. |
|---|---|---:|---:|---:|---:|---:|---:|
| 25 | A − archive | 836 | 56.1 | 28.37% | 0.052% | 28.52% | 0.589% |
| 25 | B − A | 835 | 56.5 | 25.44% | 0.041% | 8.96% | 0.186% |
| 25 | C − A | 834 | 56.2 | **50.69%** | **0.079%** | **6.31%** | **0.135%** |
| 125 | A − archive | 736 | 48.2 | 55.57% | 0.327% | 20.10% | 1.893% |
| 125 | B − A | 737 | 48.2 | 45.11% | 0.258% | 15.41% | 1.465% |
| 550 | A − archive | 710 | 48.5 | 67.91% | 0.748% | 28.56% | 3.356% |
| 550 | B − A | 712 | 49.7 | 15.01% | 0.192% | 24.52% | 2.876% |

The archived potential discrepancy exceeded the 50% review threshold for 125-A and 550-A. Both controls remain flagged and are used only for the paired comparisons. The threshold concerns A versus the archive, not C versus A. For this interim table, we verified the 154 files from the first seven collected cases, reproduced the scores with Postgkyl and independently checked the serialized DG blocks.

### Collection and cost

The monitoring Mac slept and lost connectivity before it copied 125-C and 550-C. Both branches had finished on 16 December (550-C at 20:20:29 CET and 125-C at 20:27:36). The shutdown guard depended on that same Mac. Scaleway recorded a successful stop request at 21:36:00 CET, **71 seconds after the 21:34:49 cutoff**. IP cleanup and protection finished at 21:54:42. The stop request and cleanup times are not precise compute billing boundaries.

On 17 December we started the retained instance solely to retrieve the two outstanding receipts, diagnostic files and logs. A guest shutdown timer backed up the local guard. Retrieval and cleanup took **73 seconds** (~€0.06). All 198 selected diagnostic files across nine cases verified locally. We confirmed the node stopped, protected and without a public IP. Counting all RTX lease time through cleanup at the full rate gives a conservative **€19.42** estimate before tax, excluding storage outside the leases. The retained 80 GB disk costs ~€0.25/day.

## Checkpoints

How much does a small change in the kinetic state affect the next observed frame? Do different distributions with the same eight resolved moments also predict the same next frame?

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
- The partial archive lacks `jacobgeo`. These are comparisons of velocity contractions at fixed geometry, not an absolute validation of density. The solver must regenerate the geometry and potential. The C versus A comparison must also check the ninth channel, ϕ, after each restart.

## Reproduction

Follow the [source attribution and usage terms](../E0/README.md). Keep the native data, branches and run manifests private. For each origin stage the original `elc` and `ion` files, the nine required diagnostic files at both timestamps, both `mapc2p_vel` files and `bmag_corn`, preserving basenames. Use the [published scan input](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c).

```sh
uv run --locked python -m e0.noise PRIVATE/native PRIVATE/inputs
uv run --locked python -m e0.noise_run deck tcv_miller_scan_input.c PRIVATE/restart.c
```

[Preparation](../../e0/noise.py) reads the original MPI layout and saves replacement coefficients, not rounded kinetic exports. The [bounded driver](../../e0/noise_run.py) verifies the source digest, retains the original physics setup and restart call, bounds the simulation name, and replaces the normal output loop. It writes the recomputed origin diagnostics **before** advancing and limits the last solver step to land on the exact archived target. Input files are never used as writable output paths. Each case requires its own new directory and a matching revision-specific executable. A process exit alone does not certify a result.

## First control: verified origin and endpoint

Both solver revisions linked on the dual RTX node. At 14:08:40 CET the queue started 25-A on GPU 0. The solver loaded the two archived MPI blocks per species on a single GPU and wrote the recomputed origin before its first update. Compared with the archived frame 25, across all 13,824 cells:

| Channel(s) | Relative RMS of cell means | Relative DG L2 | Different float32 cell means |
|---|---:|---:|---:|
| Eight moments (range over channels) | 5.39–6.06 × 10⁻¹³ | 1.41–1.49 × 10⁻¹² | 1 of 110,592 (electron M1) |
| Potential | 2.54 × 10⁻⁵ | 3.22 × 10⁻⁵ | 1,142 of 13,824 |

The origin potential difference was 3.20 mV RMS, or 1.06 × 10⁻⁴ of the archived 25→26 RMS increment. The recomputed potential is close, **not identical**.

### 25-A → frame 26: unchanged restart versus archive

**At the next timestamp, seven fields differ by less than 1% of their archived change. Electron M1 and potential differ by about 28% of their respective changes.** This is a material restart mismatch even though the origin matched closely. The control reached exactly 52.00082548 µs (rounded here). Both species' restart digests were unchanged. We retrieved and verified all 22 selected output files and independently read the serial and MPI blocks to reproduce the nine field comparisons at both times.

RMS is over all 13,824 cell means. The two percentage columns after absolute RMS divide it by the RMS of archived frame 26 and of the archived 26 − 25 change, respectively. Relative DG L2 uses the archived frame 26 coefficients. The last column counts cells whose means differ after float32 rounding, not the magnitude of the difference.

| Field | RMS difference (native units) | % of field | % of step | Relative DG L2 (%) | Float32 cells changed |
|---|---:|---:|---:|---:|---:|
| Electron M0 | 1.479e15 | 0.00650 | 0.205 | 0.0157 | 13,810 |
| Ion M0 | 1.425e15 | 0.00632 | 0.142 | 0.00695 | 13,523 |
| Electron M1 | 9.706e23 | 23.12 | 28.52 | 20.15 | 13,824 |
| Ion M1 | 2.701e20 | 0.180 | 0.781 | 0.171 | 13,822 |
| Electron M2par | 3.747e29 | 0.0340 | 0.931 | 0.0629 | 13,821 |
| Ion M2par | 1.732e25 | 0.00800 | 0.137 | 0.00869 | 13,680 |
| Electron M2perp | 1.772e29 | 0.00828 | 0.180 | 0.0156 | 13,806 |
| Ion M2perp | 3.353e25 | 0.00750 | 0.128 | 0.00878 | 13,539 |
| Potential (V) | 8.544 | 6.844 | 28.37 | 11.34 | 13,824 |

**The two largest discrepancies are almost entirely in the binormal mean.** Let `e = restart − archive` at frame 26. The share `mean(mean_y(e)²) / mean(e²)` is 99.959% for electron M1 and 99.99998% for potential. The ten largest cell errors account for only 4.25% and 1.63% of the respective squared errors. Subtracting the y mean at each (x, z) from both the error and the archived increment gives fluctuation RMS differences of **0.589%** and **0.0521%** of their fluctuation increments. This additional diagnostic does not replace the full-field comparison. It is not evidence that the mean can be ignored, or that a particular hardware or solver difference caused the mismatch.

The solver took **836 accepted updates in 3,366 s** (56 min 6 s, including setup) on GPU 0. Peak sampled GPU memory: 18,705 MiB of 32,623 MiB. The [adaptive Runge–Kutta code](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/apps/gyrokinetic_update_ssp_rk3.c#L144-L237) retries at a smaller timestep, counting stage-3 retries in both failure counters. The reported counts reconcile exactly: 3 × 836 accepted stages + 2 × (614 − 9) + 3 × 9 = 3,745 forward-Euler calls. No failed trajectory or process restart.

This single control measures reproduction of the archive, **not** kinetic closure uncertainty. B and C must be compared with the matched A, not directly with the archive.

## First paired result: 25-B versus 25-A

**The tiny perturbation produces a measurable difference after 2 µs, concentrated in the binormal mean.** Both restarts ran on GPU 0 with the same executable and reached the exact same time. At the origin, the relative RMS changes in electron and ion M1 were 3.15 × 10⁻¹⁰ and 1.43 × 10⁻¹⁰. The potential difference was 1.56 × 10⁻¹² V RMS. B took 835 updates (3,391 s), one fewer than A. The adaptive timestep sequences already differ at the first logged update.

Below, both RMS columns use native units. The last four columns refer to the endpoint. The field and DG denominators use **A**, while the step denominator remains the **archived** frame 26 − 25 increment, not the B − A difference.

| Field | Origin RMS | Endpoint RMS | % of field | % of step | Relative DG L2 (%) | Float32 cells changed |
|---|---:|---:|---:|---:|---:|---:|
| Electron M0 | 6052 | 6.288e+14 | 0.002763 | 0.08737 | 0.0125 | 13,797 |
| Ion M0 | 5910 | 5.732e+14 | 0.002543 | 0.05707 | 0.003018 | 13,646 |
| Electron M1 | 1.328e+15 | 3.051e+23 | 7.303 | 8.965 | 6.353 | 13,824 |
| Ion M1 | 2.084e+13 | 9.344e+19 | 0.06226 | 0.2703 | 0.05993 | 13,773 |
| Electron M2par | 4.223e+20 | 3.1e+29 | 0.02814 | 0.7708 | 0.04768 | 13,819 |
| Ion M2par | 3.409e+17 | 7.028e+24 | 0.003247 | 0.05561 | 0.003672 | 13,752 |
| Electron M2perp | 6.665e+17 | 1.464e+29 | 0.006838 | 0.1488 | 0.0131 | 13,816 |
| Ion M2perp | 1.408e+14 | 1.371e+25 | 0.003067 | 0.05213 | 0.00401 | 13,683 |
| Potential (V) | 1.562e-12 | 7.66 | 6.159 | 25.44 | 10.32 | 13,824 |

The binormal mean accounts for 99.959% of the electron M1 and 99.99999% of the potential squared differences. The fluctuation differences are **0.186% and 0.0414%** of their respective archived fluctuation increments. No cells were dropped.

The spatial pattern matters. Over all cell means, the cosine similarity `dot(u,v)/(‖u‖ ‖v‖)` between `u = B − A` and `v = A − archive` at frame 26 is **−0.99981 for electron M1 and −0.99990 for potential**. The perturbation moved the solution closer to the archive on these fields, not toward a new, independent pattern. This one pair cannot separate sensitivity to the perturbation from numerical effects, including timestep selection. It does not measure a random noise floor.

## Review stop: 125-A versus archive

**The unchanged restart reached frame 126 but failed the archive agreement check.** The automated queue required every A endpoint RMS discrepancy to be at most 50% of its archived RMS increment. Potential was the only exception: **13.906 V / 25.023 V = 55.57%**. That is 6.32% of the archived potential RMS, not 55.57% of the field. At initialization, relative moment RMS differences were 5.43–6.40 × 10⁻¹³ and relative potential RMS difference was 5.02 × 10⁻⁵. GPU 1 took 736 updates (2,890 s). The denominators here use archived frame 126 and the 126 − 125 increment.

| Field | Origin RMS | Endpoint RMS | % of field | % of step | Relative DG L2 (%) | Float32 cells changed |
|---|---:|---:|---:|---:|---:|---:|
| Electron M0 | 1.059e+07 | 1.736e+15 | 0.009453 | 0.08379 | 0.02341 | 13,815 |
| Ion M0 | 1.053e+07 | 2.105e+15 | 0.01154 | 0.08226 | 0.01454 | 13,805 |
| Electron M1 | 2.422e+12 | 7.753e+23 | 20.22 | 20.1 | 17.13 | 13,824 |
| Ion M1 | 1.791e+11 | 1.947e+20 | 0.0672 | 0.2239 | 0.0686 | 13,813 |
| Electron M2par | 4.656e+20 | 3.447e+29 | 0.04168 | 0.4449 | 0.06418 | 13,820 |
| Ion M2par | 1.015e+17 | 2.199e+25 | 0.01177 | 0.07656 | 0.01442 | 13,815 |
| Electron M2perp | 9.159e+20 | 1.571e+29 | 0.009733 | 0.08626 | 0.02176 | 13,823 |
| Ion M2perp | 1.852e+17 | 3.904e+25 | 0.01146 | 0.0819 | 0.01432 | 13,798 |
| Potential (V) | 0.01107 | 13.91 | 6.317 | 55.57 | 10.57 | 13,824 |

The binormal mean accounts for 99.9968% of the potential discrepancy’s squared magnitude. Only 0.456% is attributable to a single global offset; this is **not** a constant potential shift. Two of 16 z planes (zero-based 3 and 5) account for 90.2% of the total. The potential discrepancy after subtracting the y mean is 0.0786 V RMS, **0.327% of the fluctuation increment**. For electron M1 the corresponding ratio is 1.89%. Across the two origins, the full-field A − archive patterns have cosine similarity −0.9933 (potential) and +0.9812 (electron M1). The recurring spatial structure merits investigation; the cause remains unresolved.

### First lease: verification and shutdown

The three first-lease solver receipts match the planned restart inputs, executable digest and exact clocks. We verified all 66 selected files against their digests, reproduced the scores offline with Postgkyl and checked the nine fields independently from the serialized blocks. Output integrity and archive agreement are separate checks. **25-A and 25-B passed; 125-A remains flagged**, not a faithful archive reproduction by the stated criterion.

125-A triggered review at 15:53 CET. The already-running 25-B finished at 16:01. No other branches started on the first lease. The node stopped at 16:26 CET, protected and without a public IP. Estimated 2.806 h × €2.8354/h = **€7.96** including compute, IPv4 and disk for this lease, before tax. The retained 80 GB disk costs ~€0.25/day.

## Continuation after review

After review, retain 125-A **only as a paired control**, not as a successful reproduction of the archive. For the remaining runs, record any A endpoint discrepancy above 50% of the archived step as a warning rather than rejecting paired comparisons. Keep the restart, clock, field, finiteness and input checks. The same instance restarted with one different physical GPU. Both devices have the original model and driver. The controller rechecked the executable, previous three results and two builds before starting 25-C and 550-A at 17:54 CET. It did not repeat any branch. Frame 125 retains its original GPU; 550-A/B/C share one GPU. **25-C used a different physical GPU from 25-A/B**; this comparison includes that extra source of numerical variability.

### First closure comparison: 25-C versus 25-A

**At the origin**, all 124,416 float32 cell means (13,824 × 9) compare equal, including the recomputed potential. Native float64 arrays are not bitwise equal. The largest relative cell RMS difference across the eight moments is 3.09 × 10⁻¹⁵; potential differs by 1.34 × 10⁻¹⁴. Meanwhile, M3perp relative DG L2 differences are 3.38 × 10⁻⁴ (electrons) and 1.21 × 10⁻⁴ (ions). These are solver diagnostics after restart, not the pre-geometry contractions above.

**At the endpoint**, 123,968 of 124,416 float32 values differ. That count measures visibility, not magnitude. C − A is 50.69% of the archived step for potential (12.27% of the A endpoint RMS), 6.31% for electron M1, 1.61% for electron M2par and below 0.25% for each other field. For potential, 99.999987% of the squared difference is in the binormal mean. The residual fluctuation difference is only 5.46 mV RMS. No fluctuation difference exceeds 0.135% of its archived fluctuation increment at this origin.

**Can we attribute this difference to hidden kinetic information?** Not from this triple alone. The potential difference C − A is 1.99 times as large as B − A but points almost exactly in the opposite direction (cosine −0.99990). Electron M1 also has opposite sign in this spatial comparison (cosine −0.99737) and is smaller for C than B. Both comparisons resemble the spatial pattern of the restart mismatch, up to sign. A, B and C took 836, 835 and 834 adaptive updates, respectively, and C used a different physical GPU. Numerical sensitivity remains a competing explanation. The two other origins use the same physical GPU within each triple; even those comparisons cannot estimate run-to-run variance without repeats.

## Running and scoring on Blackwell

One Paris node with two 32 GB RTX PRO 4500 Blackwell Server Edition GPUs, driver 580.178.04. Build each pinned solver separately with CUDA 12.8.1 (`sm_120`), cuDSS 0.7.1, SuperLU 7.0.0 and OpenBLAS. The pinned solver sources include `cuDSS.h`; the toolkit directory aliases that filename to the newer `cudss.h`. No source kernel changes. Supply the correct 12-character `GIT_TIP` when building from tarballs. Check the linked libraries and GPU architecture before admission.

Use a separate `PRIVATE/<revision>/restart` executable and matching `libg0gyrokinetic.so` per revision. With dependencies on the library search path, an example for the first control is:

```sh
CUDA_VISIBLE_DEVICES=0 python3 -m e0.noise_run run PRIVATE 25 A --timeout-s 5400
uv run --locked python -m e0.noise_score PRIVATE 25 A
```

Start 25-A alone. Check peak memory, step timing, timestamps, field finiteness and archive agreement before parallel work. Keep all three branches of an origin on the same physical GPU where possible; record any reassignment. All runs are single-rank. The solver's [serial reader](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/core/zero/array_rio.c#L301) iterates MPI ranges. The [restart routine](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/apps/gyrokinetic.c#L2898) recomputes the evolving field from the distributions, not from an archived potential. Time-integrated boundary-flux restart diagnostics are disabled in this deck.

[Scoring](../../e0/noise_score.py) checks the source plan, both species’ restart digests, output digests, matching executable within each pair, exact timestamps, physical grid, polynomial order and solver revision. At each endpoint report the following, separately per channel:

- Cell-mean RMS difference in native units, divided separately by the reference RMS and by the archived RMS one-step increment. The denominator for the increment is the same for all branches. A zero denominator yields no ratio.
- Relative L2 and bitwise equality over **all eight DG coefficients** per cell. Float32 equality of cell means alone can hide a nonzero difference.
- Count of cells that would differ after float32 export. For the two supplementary M3perp checks only, use the existing export unit of 10³⁰ s⁻³ before casting. Electron M3perp exceeds unscaled float32 range in these checkpoints. Compute RMS differences from float64 values, not from the cast.

With the complete `PRIVATE/runs/<origin>-<branch>/` directories, including all nine `reached.json` receipts, recompute the [standardized loss](../../e0/noise_loss.py) offline. Keep the output private. Require all three origins for every comparison before interpreting a final mean; the scorer can also report subsets while branches are pending.

```sh
uv run --locked python -m e0.noise_loss PRIVATE
```

The live `--initial-only` preview lacks the solver completion receipt and is not a verified result. An archive-against-itself test on the RTX host passed for all three origins and both endpoints, including M3perp. That tests the scoring path, not restart fidelity.
