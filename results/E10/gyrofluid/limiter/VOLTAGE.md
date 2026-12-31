# E10 · Recovering the potential drop inside a limiter cell

**A correct voltage at the face is not enough.** At the first
open field line (x12) the executed field solver reproduced the upper
limiter face potential to ≈2.5% relative L2 on the five growth starts.
Yet it missed **67% of the potential difference between the two
parallel Gauss points** there. On NT it even got the sign wrong at
one of the two radial points. Reconstructing the variation of the
static geometry reduced the upper-end error to 1.6%.

We checked another 27 saved snapshots. [The prediction](DROP-PLAN.md)
passed on **all eight** shape/grid/end combinations. These are
additional clocks from the same two training pilots, not new geometries
or independent realizations. We did not change any evolution or feed
measured potentials into the solver.

![Potential difference toward each limiter](voltage.png)

## Test

At each end of the field line, take the electron and ion DG densities
at the **same instant**. Use their difference with no pressure,
temperature, velocity or target potential input. Compute the zonal
potential (mean over y) and measure, at both radial Gauss points,

$$\Delta\phi=\phi_{\rm wall\text{-}side\ Gauss}
                  -\phi_{\rm interior\ Gauss}.$$

This is the oriented drop over a distance of Δz/√3 in the parallel
coordinate. It is not the sheath potential, the integral along the
full field line, or the binormal derivative in the
[earlier spatial comparison](../hierarchy/SPATIAL.md). Work across
the internal z interface uses the **local** nodal jump. Here we
measure its y-averaged component. Acceleration also depends on the
local parallel derivative. The field is trilinear inside each cell.

Five frames identified the discrepancy: NT 4 on both grids, PT 6 on
both grids and PT 5 on the finer grid. The design-stage check used
one y Gauss branch averaged over all y cells. The ring-mean y-odd
potential coefficients are below 5.2 × 10⁻¹⁶ V at these points. Using
both branches changes the reference drops by less than 5 × 10⁻¹⁴ V.

We froze the estimator and scored all remaining nonzero frames
through frame 8, including both radial
Gauss points regardless of temperature. Seven further snapshots in
each group except PT 48, which has six. Compute unweighted relative L2
over all times and both points within each group. All quantities below
are **errors in percent** on the additional clocks.

| Shape | Ny | End | Cell constant | J load only | Metric only | Both |
|---|---:|---|---:|---:|---:|---:|
| NT | 24 | Lower | 18.36 | 7.28 | 24.62 | **2.17** |
| NT | 24 | Upper | 87.66 | 12.52 | 98.03 | **1.70** |
| NT | 48 | Lower | 17.94 | 7.17 | 24.07 | **2.16** |
| NT | 48 | Upper | 87.48 | 12.50 | 97.84 | **1.69** |
| PT | 24 | Lower | 15.52 | 4.36 | 13.91 | **2.88** |
| PT | 24 | Upper | 49.37 | 2.49 | 47.59 | **1.57** |
| PT | 48 | Lower | 15.62 | 4.38 | 13.96 | **2.83** |
| PT | 48 | Upper | 49.26 | 2.49 | 47.50 | **1.60** |

The upper-end drop had the wrong sign on **14/54** additional points
before reconstruction, **0/54** after. Neither solver reversed the
lower-end sign. The measured RMS drop spans 62–78 V. This is not a
division by a nearly zero reference. Frame 0 is separate: the
[plan](DROP-PLAN.md) called the charge zero; the native double-precision
residual is ≤6.7 × 10⁻¹⁵ in density units. Corresponding reference drops
are order 10⁻¹² V. We retain those values but draw no relative conclusion.

## Why geometry matters

The polarization equation uses J(nᵢ−nₑ), not just charge at the middle
of a cell. In particular, a z-odd charge coefficient times a z-odd
Jacobian coefficient contributes to the **mean** load. Dropping one
can matter even at kᵧ=0. The coefficient multiplying the radial gradient
is also spatially variable: J gˣˣ times the constant polarization scale.
The old solve used one J per cell and an average of neighboring
polarization coefficients at interior parallel faces.

The Miller geometry repeats after a poloidal turn even on an **open**
line. The plasma and potential do not. Reconstruct nodes of a continuous
linear **static geometry** from its 16 cell means by solving

$$\bar a_j=(a_j+a_{j+1})/2,\qquad a_{16}=a_0.$$

For Fourier index k this divides by (1+exp(2πik/16))/2. Take the
minimum-norm solution: set the undetermined alternating mode to zero
and project out any incompatible alternating component of the means.
No inverse on the Nyquist mode. This is an approximation to geometry,
not recovery of unique exact native coefficients.

* **J load:** estimate the odd z coefficient from neighboring recovered
  J nodes divided by 2√3 after differencing. Estimate x and xz
  coefficients from radial differences of the mean and z slope. Keep
  measured means. Multiply the eight charge coefficients by this
  within-cell J at tensor Gauss quadrature. Then apply the original
  free-end consistent parallel mass projection.
* **Metric:** apply the same nodal reconstruction to the **product**
  of the constant scale and exported cell means J and gˣˣ. Use the
  recovered values in the radial elliptic operator on each z plane.
  No transverse metric term survives the y average. The two radial
  boundaries and the limiter corner (x node 12 on both end planes)
  remain grounded. The open end planes are neither grounded everywhere
  nor joined periodically.

At the upper NT end the metric-only change makes the error **worse**
(≈88% → 98%). Changing just the Jacobian load helps (≈13%).
Using both brings the drop error below 2%. No fitted coefficients.

## What this does not establish

* **Face voltage:** on the other 27 snapshots, the change worsens NT
  face errors from 2.7–2.8% to 3.6% and improves PT from 2.3–2.6%
  to 1.6%. The benefit here is the **within-cell gradient**, not
  uniformly better face values.
* **Beyond x12:** on x13–35 the combined drop error is 19–33%,
  versus 51–498% before. In PT the load-only ablation wins there.
  Do not generalize the first-cell accuracy to the whole open region.
* **Sensitivity:** jointly adding the missing alternating mode to J
  and the metric at ±0.1% of each ring mean gives 0.9–3.3% drop error
  across groups. At ±1% this rises as high as 9.5%. These are
  illustrative perturbations, not measured uncertainty bounds.
* **Autonomy:** this test uses instantaneous measured densities.
  It cannot show that evolved density or temperature improves. A new
  field operator would also require a compatible energy budget and
  new stability tests.

## Verification

A separate solver reconstructs nodes by real least squares, evaluates
products in Gauss space, assembles bilinear hat integrals, and integrates
the radial flux recurrence between grounded points. Maximum disagreement
with the primary zonal solver: 3.1 × 10⁻¹² V over 36 frames and four
geometry choices.

* [All x12 points](voltage.csv) · [group scores, including x13–35](by_group.csv)
  · [sensitivity](nyquist.csv) · [design-stage controls](drop.csv)
* [Estimator](../../../../e1/gyrofluid/limiter/drop.py)
  · [additional-clock check](../../../../e1/gyrofluid/limiter/voltage.py)
  · [independent real-space check](../../../../e1/gyrofluid/limiter/real.py)
  · [plot](voltage_plot.py)
* Diagnostic plan and estimator frozen locally before the additional-clock
  test, not pushed until after it. To reproduce the estimator hash,
  remove the single blank line after the NumPy import added by the
  project formatter. SHA-256 for the plan and initial estimator:
  `9c4db11cb10b9afccf2ef57f862e4d84338e01bd8bf52e7d9d6a0e95ed465f66`
  and `5a73f1575c0fdd4632633c2c235b802a7e1e070ba692d73f1198ed9ecbfa6a9a`.
