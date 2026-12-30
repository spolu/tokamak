# E10 · native startup controls

[Periodic seam evidence](SEED.md) · [directional fluid controls](DRIVE-PLAN.md).
These tests concern **how symmetry breaks**, not whether late turbulent
transport is physical. Use only the cold **training** pilots 00194 (NT) and
00222 (PT), κ=1.7 and δ=∓0.6, with the original 1 MW [deck setting](POWER.md).
No raw 5D restart, measurement-driven feedback, manual perturbation or neural
input. No time, angle or phase fit.

## Physical arms

* **base**: stock Gkeyll startup revision `75c25360e3de`, full-f two-species
  electrostatic system, velocity cells 12 × 8, p1 hybrid basis, 36 × 24 × 16,
  actual Miller chart and native self-adjusting sources.
* **seam**: same, but use the centred y differentiation stencil at the
  periodic ends, where normal-y faces use one-sided stencils. Evaluate the
  original analytic map just outside the sector, not a discontinuous periodic
  wrap of Cartesian coordinates. Two endpoint conditions in each of
  `gk_geometry_mapc2p.c` and `calc_metric.c`; no change to DG flux kernels.
* **wall**: keep the original seam and absorption, replace only the lower
  radial potential condition, grounded → zero Neumann datum. Retain the
  grounded outer wall and limiter. This alters equilibrium electric fields
  and can change the losses, not a proposed improved physical boundary.
* **y48**: retain the original seam and boundaries; double y cell count
  over the same physical sector. Keep physical source widths, x,z and
  velocity grid unchanged. Time steps may change. Test absolute k=7,11
  against fixed grid-relative k=14,22. No spectral interpolation.

## Method and admission

The [generator](../../../../e1/gyrofluid/kinetic/variant.py) verifies the
input deck, bounds string parsing and simulation names, forbids restarts,
and records the actual grid, options, clock and detected ending. Keep the
original 3 ms first step request, adaptive loop, phase and configuration
diagnostics and 20 ns nominal integrated diagnostics. Add only field and
species moment writes at accepted steps 1,10,50,100. No cap to land on an
output. Single rank, unlike the archived MPI runs. Double precision; keep
the native compiler flags. [Build](../../../../e1/gyrofluid/kinetic/build.sh).

1. On CPU compare **base** and **seam** after one accepted step in each
   shape. Same executable, separately built libraries from the pinned
   source. Stop after the first step; this is not a GPU time estimate.
   Require matching initial fields and verify the actual accepted clocks.
   Compare the whole-domain binormal fluctuation RMS, fraction at y=23,0
   and dipole projection for each density and φ. Also inspect the first
   nonzero y slope of the p1 density. A >10× reduction in density RMS in
   both species and both shapes with base seam fraction >50% supports the
   stencil as a major **first-step seed**. Otherwise report mixed or null.
2. Cross-build SM90 on CPU. Before GPU allocation verify runtime dependencies,
   an independent stop guard, budget, outputs and eight distinct lanes.
   Target one H100 per shape and arm through the eighth native frame
   (~16 µs). GPU deployment and runtime require a separate immutable gate.
   Do not assume the refined arm fits memory or the lease; keep partials.
3. At startup require all nine native 24-cell fields to agree with the
   corresponding G₀ within 5 × 10⁻⁵ relative to each species' 2 × 10¹⁹
   m⁻³, thermal momentum and second-moment scales, and 100 V, in RMS. Check
   anisotropy explicitly. Compare y48 ring means. No bitwise trajectory
   claim across ranks or backends. Before attributing the archived onset,
   require each GPU base case to exceed 10⁻⁴ domain RMS in nₑ, with >50%
   power in the first two radii and the originally observed dominant k
   (11 NT, 7 PT) at the first qualifying 2 µs observation. Otherwise
   distinguish the new simulation's response from the archived result.
4. At matched frame IDs report actual times, whole-domain and inner
   density RMS, seam and inner shares, dominant modes, k=7,11 power and
   the 10⁻⁴ and 1% crossings. Distinguish a smaller initial signal from
   a different amplification rate. If the seed changes but the dominant
   k returns, a purely imposed wavelength is unlikely. If the peak tracks
   Ny instead of physical k under refinement, flag resolution dependence.
   One kinetic realization per arm cannot identify the distribution of
   growth times or the instability eigenmode. Do not equate any of these
   tests with a 2 ms benchmark.

Reference: [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff),
[dataset](https://doi.org/10.5281/zenodo.20146930).
