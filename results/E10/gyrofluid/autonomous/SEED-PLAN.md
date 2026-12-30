# What breaks binormal symmetry?

The unperturbed published deck is uniform in y. There is one concrete
candidate for a deterministic numerical seed. At both ends of periodic y,
Gkeyll's Cartesian-map face stencil changes from centred to one-sided.
In the pinned startup revision see [sampling](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/zero/gk_geometry_mapc2p.c#L228-L255),
[metrics](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/zero/calc_metric.c#L1438-L1464)
and [flux](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/ker/gk_collisionless_flux/gk_collisionless_flux_surfy_3x2v_ser_p1.c#L65-L76).
The mapping rotates at fixed x,z. For a finite difference increment
h = 0.01 × 2π / 72 radians, the tangential derivative of a circle at an end
has ratio 2 − cos(h) to the centred one, an excess of 3.81 × 10⁻⁷.
That is **not** a prediction of density amplitude. Differential geometry
terms may cancel, and twist or parallel interpolation could dominate.

## Archive check before inspecting y locations

Use the [same twelve](ONSET.md) already studied. At the first evolved frame
(about 2 µs), measure the fraction of total nonzonal potential, electron and
ion density power in y cells 23 and 0, and separately in the two innermost
radial cells restricted to that y pair relative to all y at those radii.
Compare with 2/24, and rank among all 24 circular adjacent pairs. Report
the fraction projected onto the antisymmetric seam dipole (independently
per x,z). Use the same statistics for each of the first five outputs.
Inspect unresolved density fluctuations explicitly; report zero power as
no rank. Do not select a different seam after looking. Spatial coincidence
does not identify the cause of the seed or its subsequent amplification.

## Kinetic test

Compare published geometry with **only** the y face end stencils changed
to centred analytic continuation of the same Miller map and field. Both
use the same velocity-space grid, no imposed perturbation. Measure first
accepted step through early growth. Test the potential boundary and a
doubled binormal grid separately. A localized dipole that falls when
the geometry stencil changes supports a seed mechanism, not necessarily
the mechanism selecting k or the instability growth rate. Use native
adaptive timesteps; never condition the trajectories on measured future
fields. A separate [fluid response](DRIVE-PLAN.md) tests attenuation.
