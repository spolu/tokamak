# E10 · How many moments does the TCV startup need?

**Question.** Does evolving the heat fluxes or the next two velocity orders
restore the fast amplification missing in the autonomous [four-moment
solver](../autonomous/VARIANTS.md)? Does improvement survive a step-size
check and carry over to developed fluctuations? No neural forcing.

## Freeze before simulation

Two already inspected 1 MW training pilots: 00194 (NT) and 00222 (PT),
κ = 1.7, δ = ∓0.6. No new shape, sealed cases, interpolation between grids,
clipping, density floors or deleted cells. Use the same electrostatic
polarization, geometry, connection and path-aware sheath for all orders.
Set the [deck target](../autonomous/POWER.md) to 1 MW **per species** and
log realized power. Do not equate that to equal kinetic deposition.

* **4** per species: retain the path solver with its instantaneous gradient
  heat model and corrected target. This is a new control, not a relabelling
  of the old six-case trajectories.
* **6, 9, 12** per species: evolve all gyrotropic moments of total velocity
  degree ≤3, 4, 5 respectively. For parallel velocity v and perpendicular
  energy per mass w, use vᵖ wʲ with degree p+2j. Use a local expansion in
  shifted Hermite and Laguerre polynomials. Set omitted coefficients to zero;
  recompute omitted raw moments, **not** zero raw heat or fourth moments.
  The highest flux can require two additional degrees. Keep the numerical
  flux penalty common across orders. This is one closure family, not a
  comparison of every possible moment model.
* Use native E0 M0, M1, M2∥, M2⊥ and, from six onward, M3∥ and M3⊥ at
  initialization only. Derive potential from charge. Do not insert measured
  φ into the solver. Initialize unmeasured higher coefficients at zero in
  the local basis. Do not treat 5D cell means as full DG coefficients.

## Matched trials

1. **Cold.** From genuine frame zero, 16 µs at 8 ns and 4 ns steps. No
   artificial seed. Same 36 × 24 × 16 grid and 120° sector. At each 2 µs
   output compare whole-domain electron RMS about each instantaneous y mean,
   first crossings of 10⁻⁴ and 10⁻² of n₀, and one-sided k power. See the
   [native control](../autonomous/STARTUP.md) for why a single early peak
   is not a converged target. Do not use longer runs to repair short failures.
2. **Growth challenge.** Separate short initial-value tests. Start one native
   interval before the [archived](../autonomous/crossing.csv) 10⁻⁴ crossing:
   frame 4 → 5 (NT, k=11) and 6 → 7 (PT, k=7). Use the actual perturbed
   macroscopic state, not just a density sinusoid. Compare final / initial
   domain RMS in that fixed electron mode, excess over persistence and
   full fluctuation errors on all nine common fields. Check the initial
   potential mismatch **before** interpreting any growth. A failure from
   an already visible perturbation cannot be attributed just to the size
   of the cold seed. The 3D initialization still discards subcell structure
   and unmeasured velocity moments. It is not a kinetic restart.
3. **Developed-state challenge.** Separately initialize at frame 100 and
   compare frame 101, on both shapes. Report common-field errors, recovered
   third moments and instantaneous turbulent particle flux at the first open
   midplane cell. This flux is a snapshot, not a transport window. Neither
   challenge counts toward cold survival. Use native elapsed time for each
   pair with 250 and 500 equal steps. No resetting within a trial.

**Report every attempt.** Reject missing or nonphysical inputs, stop at the
first nonfinite or nonpositive density or temperature stage. Log particle
and total energy budgets including field energy, source, loss and internal
work redistribution. Check necessary moment realizability conditions beyond
positive temperatures where available. Treat their violation as a physical
failure even if integration continues. Test step sensitivity. Do not rank
by survivors alone. Check measured heat flows independently before treating
any increase in moment count as a physics improvement.

A candidate to advance must stay physical on both pilots and steps, improve
fixed-mode growth error versus four on both shapes and not worsen median
common-field fluctuation error in the developed-state challenge. Require
both steps to agree on the direction of improvement. No 2 ms or speedup
claim from these tests. Record secondary diagnostics separately, including
what higher labels full native DG data provide and what the existing neural
operator's temporal correction actually captures.

References: [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff) ·
[TCV dataset](https://doi.org/10.5281/zenodo.20146930) ·
[gyromoment hierarchy](https://arxiv.org/abs/1709.01411) ·
[previous equations](../autonomous/METHOD.md).
