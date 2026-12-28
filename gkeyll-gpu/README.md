# Gkeyll on H100 · TCV Miller optimization plan

**Fastest measured: 322.40 H100 loop seconds per simulated µs.** Both fixes together beat the ≤330 target on all eight devices but failed one endpoint check. Keep [direct diffusion](DIFFUSION.md) as the fastest candidate that passed the numerical screen: **332.26 s/µs, 1.200× paired**. Stay on `00225` frames 505→506.

![H100 solver time: smaller grids 1.014×, direct diffusion 1.200×, adding smaller grids to direct diffusion 1.032×. Combined changes failed the numerical screen.](gains.png)

| Test | Control s/µs | Candidate s/µs | Decision |
|---|---:|---:|---|
| [H100-01 · flux grids](h100/README.md) | 391.59 | 386.10 | Timing overlap; endpoint spread increased |
| [H100-02 · direct diffusion](h100-02/README.md) | 397.07 | 332.26 | Numerical screen passed; missed target by 0.69% |
| [H100-03 · direct diffusion + grids](h100-03/README.md) | 332.83 (direct) | 322.40 | Speed target passed; electron M2∥ spread failed |

Use each experiment’s own controls. H100-03 measures the **incremental** grid gain, not a comparison with stock. From `gkeyll-gpu/`, run `python3 score.py`, `python3 crossover.py` and `python3 crossover.py --combined` for H100-01, 02 and 03 respectively. Regenerate the chart with `python3 gains.py` (Matplotlib).

**Correctness issue in the pinned solver:** the [CUDA range maximum can lose an earlier block’s result](CFL.md). The compiled code resets the global output inside the reduction. Both arms use this path for timestep selection. Test the reduction on fixed data before interpreting the endpoint differences or changing timestep policy.

## What the previous runs cost

Six single-rank L40S controls, two unchanged starts per state, 0.5 MW, 16 intervals to the original timestamps (~32 µs). [E3 clocks](../results/E3/restart-clocks.csv) · [E10 clocks](../results/E10/sep/phase/audit.csv) · [solver timers](l40s.csv). E10 reused E3's `00225` controls; count them once. Exclude perturbations and changed boundaries.

| Run / frame | κ / δ | Wall h/run | Wall s/simulated µs | Steps/µs | RHS/step | RHS on failed attempts | Loop ms/RHS |
|---|---|---:|---:|---:|---:|---:|---:|
| `00045` / 900 | 1.2 / −0.15 | 4.633 | 521.2 | 232.6 | 4.307 | 30.4% | 516.5 |
| `00225` / 505 | 1.8 / −0.60 | 8.097 | 911.0 | 390.6 | 4.485 | 33.1% | 517.5 |
| `00253` / 505 | 1.8 / +0.60 | 9.506 | 1,069.5 | 443.5 | 4.649 | 35.5% | 516.8 |

Reproduce with `python3 gkeyll-gpu/baseline.py`. Pool each D0/D1 pair before dividing. Wall runs from process launch through the final observation, including past output acknowledgements. **Loop ms/RHS** divides the [update timer](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gyrokinetic.c#L1967-L1979) by forward-Euler calls. It includes field solves, retries and RK work, not just the right-hand side (RHS) kernel time. Work per simulated µs explains nearly all the 2× spread in wall cost.

The [E3 H100 attempt](../results/E3/paired-restarts.md) failed at the frame-zero publishing handshake, before any updates. The [original scan](../PROTOCOL.md#2-reference-data-and-first-experiment) averaged ~266 A100 GPU-hours/run across different lengths and diagnostics. Neither supplies a matched H100 denominator.

### Where the loop time went

We matched each terminal `solver.log` to the public step, RHS and retry counts. [l40s.csv](l40s.csv) retains only aggregate seconds and public identifiers. Divide each [printed timer](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gyrokinetic.c#L2030-L2079) by that run's `Time loop`, then take the range across runs. Don't sum the printed percentages: denominators vary and some timers nest, notably Maxwellian projection (LTE) inside sources.

| L40S timer | % of loop | Implication |
|---|---:|---|
| Charged collision terms | **55.93–56.05** | LBO drag + diffusion, excluding moment preparation. Split these first. |
| Charged collisionless terms | **19.67–19.70** | Surface fluxes plus DG update. Fix launch geometry before fusion. |
| Charged sources | **12.20–12.38** | Profile feedback and reprojection on stage-1 retries. |
| Collision moments | 3.32–3.33 | Also look for repeated contractions in other phases. |
| Field solves | 2.54–2.61 | Defer a field-solver rewrite unless H100 changes the ranking. |
| Euler distribution step / RK arithmetic | 1.91–1.92 / 1.13–1.19 | Fuse memory passes only if still material. |

At this mix, 2× faster collisions alone give **1.39×** loop speedup; 4× gives **1.72×**. These are Amdahl scenarios, not H100 forecasts. Recompute from the H100 profile after each change.

## First H100 experiment

The [pilot](PILOT.md) uses one eight-H100 SXM node for at most 60 minutes, including setup and teardown. Each trial runs on a single GPU. The plan below motivated the measurement; the pilot protocol specifies the actual trial counts and placement.

1. **Prepare offline.** Pin [Gkeyll `6362e2a19fa5`](https://github.com/gkeyllorg/gkeyll/tree/6362e2a19fa52eb7fc095023a14a2939504ecacc), the [Miller deck](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c), [restart logic](../e1/freerun/twins.py) and [adaptive loop](../e1/freerun/twins_loop.c). Build stock and launch-only `sm_90` variants before leasing. Record compiler flags, CUDA, cuDSS, linked libraries and digests. Test the publish/readback handshake locally. Keep patches and harnesses here; never edit shared solver trees or experiment drivers.
2. **One process per trial, identical `00225:505` restart.** Use both original FP64 DG distributions, not reduced exports. Keep 36×24×16 × 12×8 cells, 48 coefficients/cell, mapped velocities, source feedback, boundaries, CFL, diagnostics and output caps. Verify initialization before advancing. Record SKU, clocks, power, peak VRAM and profiler permissions.
3. **Measure stock first.** Warm up 8 accepted updates, measure 32, repeat from identical inputs. Separate startup, update, diagnostics, publication and total wall. Keep unprofiled timings. Trace a few steady updates with NVTX + Nsight Systems, including a retry. Label each species and [drag vs diffusion](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/zero/dg_updater_lbo_gyrokinetic.c#L54-L74); both launch `hyper_dg`. Read existing `drag_tm`/`diff_tm` separately. Use Nsight Compute on individual hot launches only: FP64 throughput, registers, spills, occupancy, HBM/L2 traffic and stalls. If counters are blocked, retain CUDA events, host timings and compiler reports.
4. **A/B the grid fix.** The [two surface kernels](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/zero/gk_collisionless_flux_cu.cu#L17-L195) assign one thread per cell but launch one **block** per cell. At 256 threads/block, the two ranges across both species need **19,872 instead of 5,087,232 blocks per RHS**. Use `ceil(volume / threads)` for each range, preserving the shortened v∥ range and upper ghost faces. Check coverage, flux arrays and CFL bitwise on fixed inputs. This cuts blocks 256×, not arithmetic or time 256×.
5. **Stop and report.** Deliver the matched timing, ranked H100 profile, numerical checks and cost estimate for the next round. No lease without explicit budget and time limits. Verify private off-host results and delete only the job's dedicated resources.

## Custom kernels and tuning, in priority order

**1 · LBO.** The [generic update](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/vlasov/zero/hyper_dg_cu.cu#L23-L109) assigns a thread to a phase cell and dispatches volume, face and boundary functions indirectly. First specialize 3x2v P1 with direct calls, fixed strides and separate interior/edge paths. Sweep 64/128/256 threads, device LTO and [ptxas constant optimization](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/Makefile#L65-L69) separately. Keep stock math flags as the control.

- **If mapped diffusion dominates:** the generated [v∥](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/ker/lbo_gyrokinetic/lbo_gyrokinetic_diff_surfvpar_3x2v_ser_p1.c#L15-L298) and [μ](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/ker/lbo_gyrokinetic/lbo_gyrokinetic_diff_surfmu_3x2v_ser_p1.c#L15-L302) faces repeatedly evaluate map powers, rational weights and Jacobian divisions. On each interior face, `phaseFac` splits into 16 groups of 3 modes for v∥ or 24 pairs for μ, then six 8-mode configuration products. Precompute only the static velocity stencils per species. Keep evolving collision moments dynamic. Test warp-cooperative mode tiles against one thread per cell. For the 8-mode products, compare FP64 CUDA cores to batched H100 FP64 tensor-core MMA including packing cost. Keep stock edges first.
- **If drag dominates:** specialize upwind sign tests and quadrature-to-modal transforms. Reuse shared faces across adjacent velocity cells. Compare separate passes with fused drag/diffusion; reject fusion if spills or traffic erase the gain. Preserve skip tests, zero-flux boundaries, additive RHS and CFL.

**2 · Transport and sources.** After right-sizing grids, test direction-specific flux kernels, tiled coefficient layouts and reuse of face data in the DG update. Count layout conversion and boundary consumers. For [adaptive sources](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gk_species_source.c#L273-L362), batch loss reductions and reuse static map/shape work. Only reuse a projection on retry if every input and side effect matches, including the first-step exception.

**3 · Reductions and orchestration.** Compare [atomic moments](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/vlasov/zero/mom_calc_cu.cu#L13-L56) with one block per spatial cell reducing 96 velocity cells. Test reuse of raw M0/M1/M2 before weak division. [Every CUDA wall-clock read synchronizes the device](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/core/zero/util.c#L81-L112). If the trace shows host gaps, replace only profiling barriers with deferred events; try graphs for fixed substeps between host decisions. Keep end-of-window synchronization and error checks.

**4 · Separate numerical and scaling studies.** [RK3](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gyrokinetic_update_ssp_rk3.c#L144-L237) counts stage-3 failures in both counters: `RHS = 3 × accepted + 2 × stage2 + stage3`. Test conservative next-step proposals against stock on **RHS per simulated µs**, not retry count alone. Changes to timestep policy, precision or integrator require convergence tests; never fold them into kernel speedups. For ensembles, compare independent runs per GPU with one trajectory split over 2/4 GPUs only if latency matters. Report wall latency and total GPU-hours separately.

## Acceptance

- Replay identical operator inputs against stock: both species, all DG modes, interior and boundary cells, CFL, charge, momentum and energy balances. Require bitwise parity for launch-only changes. For reordered FP64 arithmetic, freeze tolerances from reference roundoff and repeated stock H100 runs before scoring.
- Short fixed-step-count screens rank candidates only. Confirm finalists over matched **physical time**: start with three paired trials at `00225` frames 505→506, alternating order, then check `00253` and `00045`. Report spread, accepted steps, retries, RHS, caps and exact endpoints. Promote only reproducible improvements outside timing noise with no numerical regression. Check full distributions, moments, mean and fluctuating potential, electron M1, sources and transport against stock repeat variability, not the archive alone.
- Report warm solver speed separately from end-to-end cold runs including spin-up and writes. Keep the [E8 comparison](../PROTOCOL.md#e8--the-100-test) distinct. Keep native states, raw logs and profiler traces in private storage.
