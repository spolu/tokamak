# E10 · Does subcell geometry fix autonomous growth?

[Previous panel](../limiter/README.md) · [voltage diagnostic](../limiter/VOLTAGE.md)
· [equations](../spatial/METHOD.md) · [work split](../limiter/METHOD.md)

The previous limiter study got the voltage at the upper face to about
2.5% yet missed the zonal potential difference between two nearby
Gauss nodes by 67%. On 27 additional snapshots, recovering variation
of the static Miller geometry cut this error from 49–88% to 1.6–1.7%.
At the time this was only an instantaneous, kᵧ=0 diagnostic.

Now put that reconstruction into the solver. Do not prescribe potential
or later measured fields. No change of velocity orders, time steps,
initial moment data, wall model, heating, collision closure or trial
selection. No neural prediction, clipping, additional seeds, geometry
selection or time extension.

## Intervention

* Use the measured mean Jacobian and its reconstructed x, z, xz
  coefficients at the eight Gauss points for every mode of charge.
  Retain the consistent open-ended parallel mass projection, radial
  Dirichlet and grounded limiter corner, and post-solve closed-line
  twist. No periodicity of the plasma on open field lines.
* Reconstruct the radial polarization coefficient on the z planes by
  the frozen periodic minimum-norm rule. In a geometry-only check the
  cross term changed sign across the sheared seam. Independently
  applying the same periodic interpolation to all tensor components
  made both tensors indefinite. Instead scale each old positive plane
  tensor by the ratio of recovered to old xx. This preserves its
  anisotropy and the zonal diagnostic. Test nonzonal accuracy separately.
* Use the same nodal J for the time derivative, density and energy
  budgets, work, sources and loss accounting. Reconstruct static
  streaming and drift coefficients at volume nodes. Do not impose a
  periodic inverse on sheared quantities. Keep the two-volume limiter
  scheme, including the pressure-weighted numerical work contrasts,
  unchanged otherwise.
* Before advancing check J positivity and means, ellipticity, individual
  transfer and full-grid semidiscrete balances, and agreement with
  the independent zonal and nonzonal solves. Check what happens to
  the **whole** initial electron T∥ rate at x12 y0 z15 node 4 at each
  native PT origin. Prediction: the equal-share rate is less negative
  than before in all three. No presumption of a sign reversal. At the
  same state compare field-only and transport contributions offline.
  Do not substitute any of these for an evolution.

## Exact paired rerun

Use the identical authenticated [roster](../limiter/PLAN.md) and
[work variants](../limiter/WORK-PLAN.md): 120 dispositions, 8 unchanged
native NT pre-rejections and 112 admitted integrations. Check every
initial packet byte-for-byte; additional geometry is static and
stored separately. The two training pilots (00194 NT, 00222 PT)
both have κ=1.7, |δ|=.60 and 1 MW **per species**. Actual native
elapsed times, 1,000 and 2,000 equal SSPRK3 steps per growth interval;
1,000 for the eight cold 0→1 checks. No retries. These are inspected
training trajectories, not a held-out test.

| Shape | Ny | Frames | k | Reference gain |
|---|---:|---|---:|---:|
| NT | 24 | 4→5 | 11 | 147.90 |
| PT | 24 | 6→7 | 7 | 33.07 |
| NT | 48 | 4→5 | 11 | 206.20 |
| NT | 48 | 4→5 | 22 | 289.73 |
| PT | 48 | 6→7 | 7 | 18.82 |
| PT | 48 | 5→6 | 22 | 183.54 |

1. **Numerical survival:** compare last accepted times, cause, location,
   active and extrapolated traces, six-moment Gram compatibility, and
   conservation on every matched trial, including regressions. Primary
   test: complete the six native PT and ten radial six-moment
   equal-share integrations while keeping all eight cold passes.
   Report four-moment controls and all other arms separately. Native
   PT and the end projections already have bad extrapolated traces.
   Their numerical survival would not establish physical eligibility.
2. **Growth:** use the unchanged fixed-k cell-mean electron-density
   amplitude gain, signed complex-vector similarity, y-odd density
   and potential, including both z ends. Require 74–295 NT or
   16.6–66 PT at Ny=24 and factor-two agreement to each reference
   at Ny=48. Require both step sizes, ≤10% gain difference relative
   to finer and strict screens throughout. Retain all rejections.
   No endpoint credit for a prefix. Do not pool cold and seeded runs.
3. **Common early clocks:** repeat the six-moment measured-slope,
   three-average rule and flat comparison at step 50 of 2,000 (≈50 ns)
   and steps 50/1,000 and 100/2,000 (≈100 ns). Report availability
   and flags. Compare absolute log distances to the measured-slope
   **fluid** result separately from the native endpoint test.
4. **Budget:** report particle residuals, injection and losses,
   physical energy discrepancy, measured field nonreciprocity and
   residual after accounting for it. No exact conservation claim for
   the one-sided field projection. No inference of turbulence,
   transport, minimum velocity order or speedup from this short panel.

Credit: Antoine C. D. Hoffmann and the Gkeyll TCV team.
[Dataset](https://doi.org/10.5281/zenodo.20146930) ·
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
