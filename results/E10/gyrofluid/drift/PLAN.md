# E10 · Does mean electric advection reverse the radial k11 preference?

Frozen before running the new trajectories. This follows the [face test](../flux/README.md), not a new validation case. The mean drift term in that fluid budget opposed growth much more strongly in x0 than x1. That projection did **not** show that removing the term would repair the phase. The second radial face is a competing influence on the sum of the two waves.

## Experiment

Use only training pilot `00194` (κ 1.7, δ −0.6, 1 MW per species), Ny 24, measured radial-slope start at native replay frame 4. Stop at native frame 5 (about 8→10 µs). Use the same authenticated packet, geometry and clocks as the prior N. Keep its four moments per species, charge-based shared-node potential at every stage, losses, sources, plasma connection, buffered pressure treatment and jump-speed formula. No imposed field, kinetic measurements after initialization, neural inputs or newly selected starts.

For axis k, A is the Jacobian-weighted electric drift, U any conserved component. Bars average over y cells at fixed x,z and Gauss-node index at the **current stage**. On the first two rings write the mean binormal velocity as

$$v_i=\overline{A_y}_i/J_i,\qquad v_i=C+S_i,\quad C=(v_0+v_1)/2,\quad S_i=(v_i-v_{1-i})/2.$$

Match like Gauss indices between x0 and x1. This separates drift shared by both cells from its radial difference, not all shear within either cell. In both volume and face central y fluxes replace $A_y U$ by $[A_y+J((a-1)C+(b-1)S_i)]U$ there. On the x1/x2 face only, add $(r-1)(A_x-\overline{A_x})\overline U$ on each side **before tracing** the central flux. This changes drive by fluctuating radial drift on the mean profile, not the trace-product convention or wall. Always use one common transfer with opposite lifts and the actual volume and face number fluxes for energy work. Both species, all four components. Do not edit the potential, electric forces, jump speeds or geometry explicitly. They can respond to the evolving state. The edits are diagnostic, not proposed physical closures.

| Arm | a | b | r | Test |
|---|---:|---:|---:|---|
| N | 1 | 1 | 1 | Replication |
| Z | 0 | 0 | 1 | No mean y advection |
| C | 1 | 0 | 1 | Shared velocity only |
| S | 0 | 1 | 1 | Difference only |
| L | 0.9 | 0.9 | 1 | Weaker mean y advection |
| H | 1.1 | 1.1 | 1 | Stronger mean y advection |
| R | 1 | 1 | 0.9 | Weaker second-face drive |
| T | 1 | 1 | 1.1 | Stronger second-face drive |

Run all at 2,000 and 1,000 SSPRK3 steps, fine first. Sixteen attempts, at most 24,000 accepted steps. No retries, extra doses or late clocks. Report all stops, time caps, full and active screens, pressure actions, field solves, heating, number and energy including nonreciprocal field work. No stopped prefix substitutes for an endpoint.

## Frozen tests

Use the [previous sign, normalization and clock conventions](../flux/SCORING.md). For electron density k11 let $c=(n_0+n_1)/\sqrt{2}$, $d=(n_0-n_1)/\sqrt{2}$ over all 16 parallel positions, where subscripts here label radial cells. The signed cosine $q=\mathrm{Re}(c^*d)/(\|c\|\|d\|)$ selects the stronger cell. Positive favors x0. Report the two-cell x0 fraction, q, the unshifted common-channel cosine against Gkeyll, complex relative errors in c, d and the pair, and the original full-grid wave scores. No roll, fitted phase, rescaling or time shift.

- Require N to reproduce archived flux N to 1% in gain and ≥0.999 unshifted cosine for k11, c and d. Require both steps, cumulative full screens, no x0 pressure repair, RMS above 10⁻¹³ for each compared channel and relative closure ≤10⁻⁶ against each observed complex x0 and x1 increment. Missing controls or ineligible endpoints leave affected physical tests unresolved.
- **Primary: Z vs N.** Does removing mean advection restore the correct cell? Require q > 0, smaller common-channel complex relative error **and** smaller paired complex error at both steps. Score all other changes identically. Report a robust q shift if its magnitude is ≥0.10 in the same direction at both steps, independently of improvement. Check C vs N and S vs N; report interaction Z−C−S+N in q. Never infer that a single part explains the full response by subtraction alone.
- **Small changes:** compare centered responses (H−L)/2 and (T−R)/2 in q, pair share and common and paired errors. Call one influence larger on q only if its absolute response is ≥2× the other, at least 0.01 and consistently signed at both steps. Report both one-sided changes. These are responses to equal fractional changes, not infinitesimal derivatives.
- Score [previous radial recovery](../flux/PLAN.md) separately: halve absolute x0 whole-grid share error and lower paired complex error. Retain the independent wave gate: gain within a factor two of Gkeyll, coarse/fine discrepancy ≤10% of fine, signed cosine ≥0.70 and strictly above unchanged-seed persistence at both steps. No inference about later onset or transfer.

## Mechanism checks

Keep accepted RHS weights 1/6, 1/6, 2/3 and ten bins. Split mean y advection by shared vs differential velocity and by y-even vs y-odd flux at the two y Gauss sites. Check the four contributions sum to the mean y term. Project the fluid terms onto the measured common and opposite increments and report their direct contributions to the x0 bias at fixed final d as in [the earlier split](../flux/PAIR.md). An opposing signed term is not necessarily dissipation.

Independently apply the same central y operator to saved potential and density polynomials at both clocks, including the original kinetic polynomials. Swap only the mean velocity or density in this **static diagnostic** to distinguish velocity error from the density pattern on which it acts. Compare common-wave actions with complex norms; no fitted factors. This is a common stencil, not a reconstruction of Gkeyll’s velocity-resolved numerical fluxes. Keep the two endpoint measurements separate from reconstructed fluid histories and autonomous tests.
