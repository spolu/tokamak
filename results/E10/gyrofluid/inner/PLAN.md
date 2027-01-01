# E10 · Conservative repair at the inner radial boundary

**Question:** Can we keep the four-moment model physical through the
onset of turbulence without erasing the growing wave? This is a new
paired numerical experiment, not a rerun of the [atlas](../atlas/README.md).
No sweep or late transport claim.

## Why test radial slopes?

Exploratory inspection of the four archived rejected proposals: all
11 invalid Gauss nodes were ions at x0. Extrapolating the conserved
polynomials also gives nonpositive **densities**, all on the inner
side of x0 in x0–10. Pressure redistribution alone cannot fix those
traces. But at fixed y,z vertex, the two x endpoints have physical
weighted totals and a positive weighted mean of the lesser species
density in every line inspected. This suggests a local correction
that preserves both species' integrals and charge at every node.
These are observations used for design, not prospective tests.

## Before evolution

Check all four frozen proposals, not just the first reported cell.
Measure failures before/after, line feasibility, altered moments,
maximum line and nodal charge residuals and change in the field.
Require finite positive Gauss densities on input. Reject impossible
line totals. Test synthetic identity, inadmissibility, nonuniform
geometry and an independent projection implementation.

## Frozen contrasts

At x0 only, between each SSPRK3 proposal and its use, compare:

- **G · Gauss only.** At fixed y,z Gauss point, repair a radial pair
  only when its nodal pressure is invalid. No density changes. This
  should follow the previous trajectory until a Gauss failure, not
  erase earlier bad boundary traces.
- **V · vertices.** Constrain all eight P1 vertices in the cell.
  This is the primary candidate. Let E map raw Gauss values to
  vertices, and use dual weights w = E⁻ᵀJ, not the vertex Jacobian.
  At each y,z vertex, c = min(nₑ,nᵢ) at the two x endpoints. Only
  when c is nonpositive, contract c toward its positive weighted
  mean, adding the same δc to both species. This explicitly relaxes
  the earlier ban on changing individual nodal densities at x0 but
  keeps all charge coefficients. No modification of incoming packets.

Both conserve the weighted radial sums of n, m, H, P separately per
species and line. If needed, first vary H only, giving its anchor a
uniform positive parallel thermal energy per particle. Otherwise use
common velocity and specific energies from line totals at fixed
corrected densities. Contract only the affected species and line.
For maximum admissible retained fraction b, retain b[1−0.01(1−b)];
cap b at 1−2⁻⁴² for a binding constraint at roundoff. No floors, outside
reservoir, P exchange at x0, or cell-wide fallback. Require both the
chosen domain and Gauss states to pass. Log any refusal, conservation
or roundoff failure. Keep the existing transport, field, sources,
untouched x1–10 and [outer treatment](../positive/METHOD.md).

## Matched panel and decision

Use the two previously inspected training pilots 00194 (NT), 00222
(PT), κ=1.7, |δ|=.6, 1 MW per species. Same Ny24 and equal-work split.
Start from the original **clean** frame-0 cold and frame-4 NT / frame-6
PT measured-slope packets, not from already flagged continuations.
Keep the cold and prescribed perturbation questions separate. Each
lane takes the original replay interval, then follows the native
archive clocks through frame 16 (~32 µs). No measured fields, noise,
resets or later inputs beyond clocks. Run G and V with 1,000 steps
per interval and V also with 2,000: 12 planned trajectories. No
retrospective timestep selection. Compare with the verified prior
unmodified trajectories at shared clocks. The atlas saved full-domain
RMS but not the full mode vector after the first replay interval. Use
G as the paired unmodified control **only before its first repair**,
checking the full first endpoint and subsequent archived RMS and
midplane cuts. Flag discrepancies and score missing controls as
unresolved, never use a later corrected G snapshot as the old model.
Numerical stops, time
limits, physical failures and missing pairs stay distinct.

1. Primary survival: V should pass at least three of four starts at
   **both** timesteps through frame 16. Require positive means, Gauss
   states, saved faces and full corners, including intermediate-stage
   vertex checks; report the hybrid screen separately. Never let a
   later success waive a violation. G is a diagnostic control.
2. Growth: measure nonzero-y electron density RMS from cell means,
   Fourier amplitudes and signed unshifted mode cosine. At the first
   measured-slope endpoint and each later common frame before the
   old stop, compare k11 NT and k7 PT with the old model and Gkeyll.
   Use the replay at the first endpoint, E0 thereafter. To call the
   old growth preserved require V amplitude between ½ and 2 times
   the old model and cosine to Gkeyll no more than 0.1 lower at
   **every** paired endpoint on both timesteps. A missed endpoint
   fails. Report total power and peaks too. Agreement with the old
   model does not establish agreement with Gkeyll.
3. Independent cold check: compare first 10⁻⁴ and 1% crossings in
   units of n₀, peak mode, late RMS and signed transport snapshots.
   Require the 1% crossing within one output frame of Gkeyll and
   final RMS within a factor two at both timesteps for each shape.
   Report when the correction first acts relative to growth and
   compare raw and corrected pressure, mass, charge, power and
   energy budgets. Keep all signed fluxes and unsupported radii.

No new kinetic runs, validation or sealed outcomes, neural inputs or
additional geometries. Numerical preservation and physical accuracy
are separate tests. Even 32 µs survival cannot qualify a shaping map.
