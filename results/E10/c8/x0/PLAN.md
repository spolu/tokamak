# E10-C8-X0 · Construct pressure changes without evolving Gkeyll

[Boundary result](../boundary/README.md) · [Identification](../identification/README.md) · [Replication](../replication/README.md). Frozen before reading the native distributions for construction. This is a feasibility test, not permission to evolve any branch. Keep the **original** parallel connection. No test cases, new machines or training.

## Target

Use the original full 3x2v, 48-coefficient hybrid P1 checkpoints at frame 505 from the two [E10-SEP-B starts](../../sep/phase/START.md): κ=1.8, δ=±0.60, 0.5 MW. Four perturbations per state: increase or decrease electron perpendicular pressure gradient only (E±) or ion only (I±). Keep the other species byte-identical. Use actual kinetic degrees of freedom, never edit fields or manufacture a Maxwellian from moments.

For each species let P(x,z) be its unmodified mean-y perpendicular pressure (m M2⊥/2). Target the **mean pressure profile** change

    ΔP(x,z) = ±a u(z) w(x) [P(x,z) − C(z)].

Zero-based cells: w=1 at x=3…8, ½ at 2 and 9, zero elsewhere; u=1 at z=2…13, ½ at 1 and 14, zero at the parallel end cells. This keeps edits off the source-side boundary, the LCFS and the SOL. Select C to cancel the change in volume-integrated perpendicular energy for each z using the native DG geometry response. Thus the centered radial pressure derivative is multiplied by **1±a** at x=4…7, z=2…13, exactly two radial patches times six parallel patches. Report the compensating shoulders, not only the target. For a negative gradient, + means steeper, not numerically more positive. Preserve the original sign of the particle charge in drift readouts.

## Kinetic constraints

Change μ structure, leaving the parallel marginal at every configuration and parallel-velocity cell unchanged. Compare two constructions on **capacity**, not forecasts:

1. Change only the pure linear μ coefficient (index 5). It enters perpendicular energy but no parallel moments. The density kernel never reads it.
2. Exchange constant-mode mass between lower and higher μ cells at fixed parallel velocity, with zero sum in each such group. The parallel map is independent of μ. For each group use the largest symmetric first-moment change allowed by the local bounds, then scale to the requested pressure. Require direct roundoff checks of all collateral moments.

Compute the minimum of each original 5D cell polynomial on its full reference cell: multilinear in x,y,z,μ and quadratic in parallel velocity. Check all 16 corners of the linear coordinates and the endpoints and interior minimum in the remaining coordinate. Use at most 80% of a positive minimum as the symmetric pointwise perturbation allowance, with roundoff protection. Leave cells without certified margin unmodified; count them, never discard them from diagnostics. This is a bound on the change, **not** a positivity fix for the original simulation. Require no new negative cell minima or worsening of original negative cells. Do not mask, clip or smooth the archived fields.

Seek the largest common feasible a on **10%, 5%, 2%, 1%, 0.5%, 0.2%, 0.1%**. Prefer an equal cell-mean pressure increment at all y in a ring. For a capacity-limited ring also test distributing the requested mean change in proportion to symmetric capacity. Report any induced binormal structure explicitly. At equal a prefer uniform changes, then the slope-only method. No grid search over location, response or output quality. Do not manufacture a passing branch if neither method can support the ladder.

## Verification and release

- Verify full object hashes and native geometry, velocity maps, headers, box order and clocks. Use previously authenticated checkpoints and original auxiliary members, via bounded exact-range reads if necessary. No full raw archive downloads. Target <€5 transfer, hard bound €15 including preparation. Keep all nonpublic material private. No field or solver update, GPU lease, resource deployment, E0 changes or email.
- Reintegrate original and perturbed distributions; compare with simultaneous archived M0, M1, parallel and perpendicular M2. Check original relative RMS <10⁻⁶; changed gradient relative RMS error ≤10⁻⁸ relative to the **requested change**, not the background. Require relative norms of density, M1 and parallel M2 changes ≤10⁻¹¹ and fractional inventory changes ≤10⁻¹¹. Check both signs, symmetry, non-target bytes and unchanged field-solve inputs. Verify native moments independently with pinned Gkeyll kernels and read back completed outputs. Record raw charge differences, not just percentages relative to species density.
- The prescribed polarization, original boundary parameters and species densities fix the initial field problem. Assess equality of its charge input independently. Report whether φ and E×B were actually re-solved or only constrained. If not solved, require a **separate native initialization gate before any evolution**. Do not claim kinetic equilibrium, solver stability or a measured phase response from X0.
- Report predicted signed E± and I± phase separations before any future evolution, including k=3,4,5 and the distinction between changing the profile in a new state and a wave moving naturally. Compare with the actual A-repeat mismatch. Only code, aggregate checks and logical artifact IDs in Git.
