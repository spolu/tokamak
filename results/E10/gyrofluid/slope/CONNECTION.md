# The shifted field is projected, not sampled

[Result](README.md) · [Slope budget](MECHANISM.md) · [Post hoc question](ORIGIN.md) · [Trace comparison](TRACE.md) · [Code](../../../../e1/gyrofluid/slope/connection.py)

**The two fluid connection maps miss a binormal jump that Gkeyll’s field update produces.** On the same measured upper potential trace, a cellwise projection reproduces the lower k11 trace to within 6 × 10⁻⁸ relative error at both clocks. No trajectory here uses that projection. This is a reconstruction of a boundary operation, not a reconstruction of the plasma evolution.

## Why look at the potential?

The D intervention barely moved the fluid slopes. At 10 µs the baseline fluid’s central D rate has RMS 2.12 × 10⁻⁷ per µs, versus 8.72 × 10⁻⁴ when the identical stencil acts on Gkeyll fields. D denotes fluctuating binormal electric drift times y-cell mean density. Rates use density units of 2 × 10¹⁹ m⁻³. [Static stencil](stencil.csv).

For the flux polynomial $q$ let $J_j$ be the left trace in cell $j+1$ minus the right trace in cell $j$, including the periodic join. The central flux is the average of those two values. Its odd rate after adding the volume term is

$$\dot s_j=\frac{\sqrt3}{2\Delta y}(J_{j-1}-J_j).$$

Thus continuous piecewise-linear advection flux gives **zero** central slope rate, even if its volume term is large. This is a property of the fluid stencil, not a statement about kinetic transport. The projected potential can be discontinuous across y faces even though the pre-connection plane solve uses shared nodes. The binormal velocity uses derivatives tangential to these faces.

- In the fluid N endpoint, the D contribution using the even part of the mean density cancels to 4.02 × 10⁻¹⁶ per µs. A small odd part of that mean remains because averaging over y cells at fixed Gauss index need not erase the within-cell slope.
- In the kinetic packet, the even part alone gives 8.72 × 10⁻⁴ per µs. The discrepancy does not require the odd mean density. Over 99.9999% of the squared D slope rate lies in the lower parallel cell z0. This closed-line connection is not a wall.
- At 10 µs the largest absolute potential jump across y faces is **0.14128 V** in x0 and **0.05670 V** in x1, both in z0. Across z1–15 the maximum is below 7 × 10⁻¹⁴ V. The largest jump at the periodic y join is 0.02989 V: the effect is not confined to that join. At 8 µs the maximum is 0.00141 V. [Separate end and interior measurements](seams.csv).

## Upstream operation

We checked the original startup revision `75c25360e3de`, not the later revision in the long archives.

1. Gkeyll [projects charge, solves the perpendicular field and then enforces the parallel boundary](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/apps/gk_field.c#L643-L668). It [copies the upper field to the lower ghost region, applies twist-and-shift, then matches the lower skin face](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/apps/gk_field.c#L69-L115). The [skin kernel](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/core/ker/skin_surf_from_ghost/skin_surf_from_ghost_3x_ser_p1.c#L131-L149) keeps the opposite face of that cell fixed.
2. The shift [defaults to the basis order](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/zero/bc_twistshift.c#L1735-L1737), here one. The updater [projects the shift](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/zero/bc_twistshift.c#L1785-L1801) and [integrates donor overlaps](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/zero/bc_twistshift.c#L1370-L1455). This is not interpolation at shared receiver nodes.
3. The [writer](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/apps/gyrokinetic.c#L1207-L1229) reads `phi_smooth`. Our [packet reader](../../../../e1/gyrofluid/kinetic/measure.py) checks clock, revision and P1 basis and scales all eight coefficients. We evaluate those polynomials directly. We do not interpolate saved cell means to infer jumps.

## Static reconstruction

For each of the first two radial cells use the [deck shift in cell units](../../../../e1/gyrofluid/twist/reference.py). The shifts at x nodes 0, 1, 2 are 77.60545, 78.82207 and 80.05983, modulo 24 y cells. Let the shift vary linearly between radial nodes. At each point of a receiving x,y cell, evaluate the donor polynomial at the same x and at y plus that shift. Project onto the receiving cell’s four orthogonal bilinear basis functions. Split the integral at each integer shift and each donor change. Three Gauss sites in x and two in y integrate the resulting pieces exactly for that linear shift. A separate calculation clips the receiver square into donor polygons and integrates triangles. No fitted shift, sign or scale.

Compare this projection (P) with cell-centered shifts (C) and shared-radial-node shifts (N). Both C and N sample a periodic linear interpolant at y nodes; **both enforce y continuity**. Their difference in radial continuity was the subject of the earlier [k4 test](../twist/README.md). In all three cases change only the lower trace of the first two rings. Keep the opposite face and other parallel cells. We use measured density in every D calculation.

![Lower potential and central D errors with two upper traces and three connection maps](connection.png)

| Upper field supplied at 10 µs | Map | Lower k11 error | k11 jump error | D rate error |
|---|---|---:|---:|---:|
| Gkeyll packet | C | 106.27% | 100% | ≈100% |
| Gkeyll packet | N | 89.26% | 100% | ≈100% |
| Gkeyll packet | P | 5.23 × 10⁻⁸ | 5.70 × 10⁻⁸ | 9.33 × 10⁻⁸ |
| Fluid solve of Gkeyll charge | C | 111.04% | 100% | ≈100% |
| Fluid solve of Gkeyll charge | N | 95.10% | 100% | ≈100% |
| Fluid solve of Gkeyll charge | P | 23.43% | 23.21% | 22.70% |

Errors are relative complex norms. Small numbers in scientific notation are ratios, not percentages. The first three rows isolate remapping with the supplied upper trace and all other native values fixed. At 8 µs P gives 5.22 × 10⁻⁸ lower k11 error, versus 90.36% for N. In the last three rows the entire pre-connection field comes from an independent physical-space solve of the measured charge. P then gives a lower k11 cosine of .99992 at 10 µs but retains an amplitude discrepancy. [All comparisons](mapping.csv).

**Limit:** z0 accounts for just 2.82% of the squared full slope error in the original N run. That is a location, not a causal bound: changing the connection could affect the rest of the domain. The projection explains the missing potential jump and local stencil response. It does not show that the jump is physical, that it caused the radial error, or that a projected field map would improve autonomous growth. A dynamic test must also check self-consistent field work, physical screens and the earlier k4 failure.
