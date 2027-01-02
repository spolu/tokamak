# E10 · Which terms change the within-cell density slope?

Frozen before any new integration. [Previous drift result](../drift/README.md) · [Static slope diagnostic](../drift/MECHANISM.md). With native potential and only the y-odd density coefficients substituted, the 10 µs common-wave advection-rate error fell from 58.9% to 9.9%. No measured slope enters the new autonomous trajectories after initialization.

## Matched panel

Same inspected training pilot `00194` (NT, κ 1.7, δ −0.6, 1 MW per species), Ny 24, measured radial-slope contrast at native replay frame 4 → 5 only. Use the original three files. Keep the four-moment N field solve at each stage, plasma connection, pressure rule, geometry, sources, losses and original face transfers. No cold runs, fitted controls, kinetic updates, neural predictions or later evaluation times. Run each of nine variants at 2,000 and 1,000 SSPRK3 steps, fine first. Eighteen attempts, 27,000 accepted steps at most. No retry or extension. Report all dispositions and cumulative physical screens.

## Slope-only intervention

For each contribution to the **electron density rate** after Jacobian division, take half the difference of the two y Gauss values on each x,z line. At each stage reduce one such odd contribution by 10% at x0 and x1. The original flux decomposition uses the current y-cell mean at fixed node. The four lines span y, xy, yz and xyz. Use all binormal wave numbers equally, not a k11 filter. No change to a cell mean or to any y-even particle coefficient at fixed state. Only the electron number rate is targeted. Treat the change as a transfer between the two y sites: add opposite rates to their densities and split the corresponding electron electric work equally between their total energy rates. Use the resulting charge rate for the work audit. No direct ion change, change to a boundary flux or rescaling of a characteristic speed. The evolving states can respond. This is a conservative sensitivity test, not a proposed closure.

| Arm | Term reduced in the y-odd rate only |
|---|---|
| N | None; archive replication |
| A | Mean binormal electric drift × density, volume and faces together |
| D | Fluctuating binormal electric drift × mean density, volume and faces together |
| I | Fluctuating radial electric drift × mean density, x0/x1 face |
| O | Same, x1/x2 face, x1 receiving cell only |
| V | Parallel streaming, volume and faces together |
| X | Radial jump penalty, both interior radial faces contributing to x0 or x1 |
| Y | Binormal jump penalty |
| Z | Parallel jump penalty, including the closed-line connection |

These arms test each term on its own evolving trajectory. The changes do not add. An odd-rate test of a face term is not a change to the original common transfer across the face. The untouched x2 side and all other cells keep their local equations. All comparisons are one-sided, equal fractional perturbations, not derivatives or estimates of the physical error in a term.

## Tests

- Use the [prior unweighted k11 convention](../drift/SCORING.md). The **full slope** is the k11 vector of the four odd coefficients at each x0,x1 and z. Equivalently use all four half-differences at fixed x,z Gauss sites with equal weights. Report complex relative L2 error against native slopes, signed cosine, gain, phase, component errors, and common/opposite and individual cell results for the pure y coefficient. Also report the paired cell-mean error, whole-mode growth, signed cosine, radial winner, and the static mean-advection rate of the common wave using each endpoint’s own potential and density in the original stencil.
- Require the full and active screens, completion without x0 intervention, resolved comparisons (RMS > 10⁻¹³ in density units), and agreement of the integrated ledger with sampled RHS and observed changes within 10⁻⁶ relative per ring for both full slope and cell mean. Require N to reproduce archived drift N at each step, gain within 1% and cosine ≥0.999 for whole k11, paired full slope and pure y. Decisions need both timesteps. Ineligible or absent comparisons stay unresolved; no prefix substitutes for the endpoint.
- **Primary A vs N:** does reducing the mean-drift odd rate improve the full slope error by at least 10% relative, reduce the paired cell-mean error and retain whole-mode gain within a factor two of Gkeyll? Require all three at both steps. Score the other changes identically. Report the signed change in each error, gain ratio, and a material slope response if the norm of the slope change vs N is ≥10% of kinetic slope norm at both steps. Call one response dominant only if material and at least twice every other response at both steps, with all controls available. Rank movement separately from improvement.
- Separately retain the [wave gate](../drift/PLAN.md): gain within a factor two of kinetic, timestep discrepancy ≤10% of fine, signed cosine ≥0.70 and strictly above unchanged-seed persistence at both steps. Report whether a slope gain also improves the unedited common advection rate. No late-time or generalization claim.

## Mechanism

Integrate electron density slope tendencies in ten equal accepted-step bins with RHS weights 1/6, 1/6, 2/3. Separate central electric terms, streaming, magnetic drift, jumps, volume and surface terms, losses, sources, the added transfer and an independent RHS sample. Compare projections along the measured complex change and the final error. Distinguish the added transfer from the full response including evolving fields. Check work, charge, heating, number, field nonreciprocity and correction ledgers. Reconstruct the y-advection symbol and compare with physical flux traces at the common origin. Independently compare saved model and native coefficients using direct trigonometric sums. Kinetic packets provide endpoints, not time-integrated kinetic face fluxes or a valid fluid restart. Do not assign causal percentages from cancellations in a fluid budget.
