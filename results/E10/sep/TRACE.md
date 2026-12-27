# E10-SEP · Which points does the solver connect?

**The archived potential follows the published boundary callback. The callback shifts by half the distance implied by matching the two ends of the coordinate map, before periodic reduction.** This is a distinction between the simulated coupling and one geometric identification, not proof of a bug or an explanation of the [transport crossover](../replication/README.md).

[E10-SEP overview](README.md) · [Boundary figure](boundary.png) · [Cell-mean plan](PLAN.md) · [Native-face check, specified after the cell results](CONNECTION.md) · [Independent projection](../../../e10/sep_trace.py) · [Field correlations](connections.csv) · [Face residuals](faces.csv) · [Geometry audit](geometry.csv)

## What the factor of two means

Inside the separatrix, a field line leaving one end of the parallel domain connects to a shifted position at the other end. The [published input](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c#L1055-L1150) defines the toroidal angle as

$$\Phi(y,z)=-\frac{2\pi}{3}\frac{y}{L_y}-\alpha(r,z,0),\qquad \alpha(r,\pm\pi,0)=\mp\pi q(r).$$

Here q is the safety factor, the toroidal winding in turns per poloidal turn. The two half-turn integrals have opposite signs by up/down symmetry. For a target y on the lower face and a donor $y+sL_y$ on the upper face, the angular difference is $2\pi q-(2\pi/3)s$. Matching the same physical position modulo the 120° sector thus requires **s = 3q modulo 1**. The coordinate map and [winding integral](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c#L940-L990) specify that comparison.

The lower callback instead returns $-L_y\,1.5q$ to leading accuracy. The [donor lookup](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/zero/bc_twistshift.c#L211-L225) subtracts that value. Hence **s ≈ +1.5q**, not −1.5q. The upper callback has the opposite sign; the two callbacks apply at different edges and are not composed for one crossing.

At the last closed cell center, q = 2.57980. In a 24-cell period, the upper donor is **3.13 cells back** under the deck and **6.25 cells back** under same-position matching. They differ by 15.64° toroidally, modulo the sector. The difference varies with radius; no single rotation of the whole grid removes it. At the LCFS itself q=2.6, but the limiter corner has a separate potential constraint. Do not use the corner value as evidence for one shift.

## Three independent checks

**1 · Coordinates.** We integrated the Miller map, averaged the eight P1 corners per cell and checked the archived Cartesian coordinates for all 60 shapes. With high-order quadrature, the largest component discrepancy was 61.6 µm (6.8 µm at the end cells). A follow-up calculation using the [deck quadrature stopping rule](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/core/zero/math.c#L22-L78) reduced the maximum to 0.060 µm, consistent with float32 rounding. The resulting full-turn shift differs from 3q by at most 0.0000045 periods. Numerical integration cannot account for the factor of two.

**2 · Cell means.** For each run, correlate the two end cells after subtracting their instantaneous binormal means. Pool the 200 matched frames and y samples at each radius, then average the 11 closed radii equally within each run. Of five fixed translations, the deck ranked first in **232/232 simulations for both fields**. This does not hold at every radius. Neighbor columns compare the first two or last two z cells without any shift.

| Mean correlation · closed | +1.5q | +3q | −1.5q | −3q | No shift | Lower neighbor | Upper neighbor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Potential | **0.756** | 0.120 | 0.032 | −0.104 | 0.206 | 0.919 | 0.888 |
| Ion density | **0.400** | 0.058 | 0.046 | −0.066 | 0.148 | 0.610 | 0.812 |

Across the 23 open radii, no shift ranked first in 232/232 for potential and 230/232 for density. There the ends terminate on the limiter; this correlation does not imply a periodic boundary.

**3 · Native faces, one run.** The [existing E0 pilot cache](../../E0-noise-floor/README.md) contains 132 native potential snapshots for `00193` (κ=1.7, δ=−0.60, 0.5 MW). We checked each file against the original manifest, timestamps and solver revisions, and every cell mean against the verified core export. No new solver run. The two z faces are distinct from the cell centers. The [field path](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gk_field_2x3x.c#L16-L78) projects the shifted upper potential onto the lower face in the closed region. We computed that projection independently:

- Evaluate the complete archived P1 polynomial on each face. Retain all four x,y coefficients. Use all **12** closed cells for this boundary check, including the innermost cell; the transport study uses only 11 interior closed cells.
- Interpolate the shift linearly between radial cell edges. Integrate the translated donor against the target basis, splitting at every donor-cell crossing. Four- and six-point Gauss rules agree. Do not translate a collapsed cell mean or fit the shift to data.
- Remove only the binormal mean, keeping within-cell y slopes. Divide the L² error of the projected upper trace by the L² norm of the measured lower trace. Pool the squared norms across closed cells and snapshots before taking the square root. Require relative error below 10⁻⁶ separately in each evolved snapshot for the pass count.

| Archived solver | Evolved snapshots | +1.5q | +3q | No shift | Replayed callback¹ | +1.5q passes |
|---|---:|---:|---:|---:|---:|---:|
| `75c25360e3de` | 58 | 4.43×10⁻⁸ | 1.364 | 1.382 | 1.06×10⁻¹² | 58/58 |
| `6362e2a19fa5` | 73 | 4.75×10⁻⁸ | 1.296 | 1.315 | 1.26×10⁻¹² | 73/73 |

¹ Post-hoc numerical check using the actual angular integral rather than the ideal symmetric limit. Doubling the numerical callback gave the same large errors as +3q to the precision shown. No +3q case passed. The +1.5q residuals on the **open** control region were 1.315 and 1.275. The initial frame had only 10⁻¹² V RMS on the closed face; it is tabulated separately, not counted as evolved evidence. The 131 snapshots are repeated observations from **one simulation**.

## What this establishes

The solver faithfully applied the specified shift on this archived potential. The [species code](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gk_species.c#L837-L919) also takes the deck callbacks, but we did not test distribution-function traces. On open lines the solver uses sheath conditions. The [zero-bias constraint](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/zero/deflated_fem_poisson.c#L135-L151) applies at the LCFS on the **extremal z planes**, not on the entire shell.

**Ask the authors whether the half-turn identification is intentional.** A model can impose a connection different from pointwise toroidal continuity. A change in the diagnostic derivative cannot test how changing that condition would alter the evolving plasma. Both triangularities have the same q profile, so the shift by itself does not predict an NT − PT difference. [Next diagnostic: does the connection select modes away from the seam?](PARITY.md)

[Hoffmann et al., Appendix A.3, Eq. A10](https://doi.org/10.1088/1741-4326/ae4eff) · [Gkeyll TCV scan](https://doi.org/10.5281/zenodo.20146930). Research notes; no author endorsement implied.
