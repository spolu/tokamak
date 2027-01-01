# E10 · Conservative margin and matched wave probes

**Freeze before integration.** Does a tiny conservative margin prevent
the [vertex conversion refusals](../inner/README.md)? Does k4 dominate
because the unforced simulation gives it a larger seed, or does the
fluid amplify k4 faster than the kinetic peak given equal seeds?
These are separate questions. No new kinetic runs or shaping sweep.

## B · autonomous trajectories

Keep the previous V rule at x0. On each affected two-species radial
pair only, move the repaired endpoints a fraction $2^{-40}$ toward
the interior state already tested [offline](../inner/RESERVE.md).
From the incoming vertices take the lesser species density c and
its weighted radial mean C. Add C−c to both species to form the
interior densities. Use uniform velocity and specific energies from
each species' weighted line totals at those densities. The interior
state and hence the blend conserve each species' four line totals
and every nodal charge. Keep the 42 bisections, the original backoff,
all input and roundtrip guards, and the outer filter. No fallback,
retry, reset, artificial cold seed, pressure exchange at x0 or tuning.
First check the new C++ map on **all** x0 cells of all eight old V
rejections, independently checking conserved quantities and positivity.

Same two inspected training pilots 00194 (NT) and 00222 (PT), κ=1.7,
δ=−.6/+.6, 1 MW per species. Same clean original cold and measured-slope
packets, Ny24, four moments per species, equal work, replay interval
then actual E0 clocks through frame 16 (~32 µs). Both 1,000 and 2,000
steps per interval: eight autonomous B trajectories. No kinetic fields
or measured potential after initialization. Recompute the field every
stage. No holdout claim.

- Separately score passing the old accepted clock, first refusal,
  numerical completion and full physical completion. Primary survival:
  the same ≥3 of 4 starts must pass through frame 16 at both step
  sizes. Initial and saved Gauss states, means, faces and full corners,
  plus accepted intermediate-stage corners, must pass. Report hybrid
  screen separately. No credit for later recovery or declined updates.
- Keep [the previous growth and cold gates](../inner/PLAN.md) unchanged:
  NT k11 and PT k7 measured-slope amplitude within ½–2× and signed
  cosine to Gkeyll no more than 0.1 below the old model at all three
  pre-stop frames per shape and both step sizes. Use the already
  verified unmodified G controls only at their original clocks. A
  missing endpoint fails. Compare the cold first 10⁻⁴ and 1% crossings,
  require 1% within one frame and final RMS within 2× of Gkeyll at
  both step sizes. Report post-intervention B vs V fluctuation overlap,
  spectra, spatial location, conservation, and signed matched snapshots.
  Neither the probes below nor stopped prefixes can replace an endpoint.

## P · controlled linear-response probes

Take the *same cold packet*. In separate trials add a single common
perturbation to both nodal densities at x0–10, all z, all eight nodes
per cell, with no change elsewhere. For y-cell index j the addition
in units of n₀ is

$$
\Delta n = \pm\sqrt{2}\,\epsilon\cos[2\pi k(j+1/2)/24].
$$

Thus the initial perturbation is cellwise constant, with the same
radial and parallel support and the same RMS for each k. Scale every
other conserved component locally by the species' new/old density to
hold velocity and both temperatures fixed. No imposed charge, field,
third moment or forcing. Verify both signs, support, initial spectrum,
charge, means, corners, unchanged primitives and positivity. These are
diagnostic interventions, not kinetic restart conditions.

For each shape run k4 and the observed kinetic peak (k11 NT, k7 PT),
each sign separately. Primary ε=10⁻¹⁰ at both step sizes; half ε at
1,000 steps. End at frame 3 (~6 µs), the last complete clock before
any correction in the previous cold controls. Use the same B solver
and first three cold intervals. **24 probes; 32 trajectories total,
258,000 steps maximum.** One CPU panel, no adaptive additions.

For each signed pair, Fourier transform the odd response in electron
density cell means $(n_+-n_-)/2$ along y. Use the same unweighted
one-sided domain RMS, Nyquist once. Divide the amplitude in the
injected mode by its actual initial amplitude. Report gains and
location at frames 1, 2 and 3. Report leakage to other nonzero modes,
the RMS of $(n_++n_-)/2-n_{cold}$ relative to the odd RMS, and signed
unshifted mode cosine between the resolution/scale controls. Include
zonal terms in the even/odd RMS. No phase rotation or alignment.

Primary endpoint: frame 3. Require both signs and the corresponding
cold run clean and untouched by any inner or outer correction through
that sample. Require ≤10% even/odd RMS, ≥99% of nonzero odd power in
the injected mode, positive resolved mode RMS (>10⁻¹³ n₀), gains
within 10% and signed cosine ≥0.99 for both sensitivity controls vs
primary 1,000-step response. Otherwise call the inference unresolved;
show earlier frames separately. At all three settings a k4/target
gain ratio ≥2 favors differential amplification of k4; ≤½ favors the
target; strictly between ½ and 2 means no large separation if all
agree. Mixed classifications stay unresolved. A target win despite
cold k4 dominance implicates the seed or its spatial projection, not
necessarily its scalar amplitude alone. One matched input direction
cannot identify an eigenmode, all spatial drives or kinetic growth rates.
