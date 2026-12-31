# The field is not enough: a radial density slope controls part of the drive

[Question](PLAN.md) · [equations](METHOD.md) · [input screen](ADMISSION.md) ·
[exploratory rule](EDGE-PLAN.md) · [rate components](components.csv) ·
[signed drive](drive.csv) · [stencil comparison](edge.csv).

**Changing only the background cuts one contribution to the initial
density growth rate by more than half, even with identical charge
and initial perturbations.** The relevant information is almost entirely the
radial density slope in the innermost two cells. A two-cell
reconstruction using three successive cell averages recovers 87–96%
of that loss at the six specified start modes. This is not a
prediction of the total rate or of subsequent growth.

![Radial reconstruction](edge.png)

## Isolating a term

Let n̂ be the nonzero y mode of electron density **cell means** as a
complex x,z vector. In the numerical density budget, project each
contribution f to ∂ₜn onto the observed perturbation:

$$g(f)=\operatorname{Re}(\hat n^*\hat f)/\|\hat n\|^2.$$

Sum all terms to get the instantaneous logarithmic amplitude rate in
µs⁻¹. This is an exact projection of the DG right-hand side, not a
linear eigenmode. Do not equate it with the native log gain divided by
the measured interval. The latter is a finite-time average.

Both orders have the same initial electron number flux, including its
penalty. The saved third-moment lift and its subsequent evolution do
not enter this instantaneous number equation. Separate the central
flux of J-weighted E×B velocity A times density n into ring-mean
velocity times density, fluctuating velocity times ring-mean density
and the product of the two fluctuations. Average at fixed **local
Gauss index**, not after collapsing the spatial modes. Keep the
Rusanov term, streaming, magnetic drifts and external losses separate.
The sources are uniform in y.

[Independent C++ decomposition](../../../../e1/gyrofluid/spatial/tendency.cpp)
sums face contributions against the solver's complex number rate.
Largest relative discrepancy 1.77 × 10⁻¹¹ over the nine admitted
growth origin/mode conditions. [All terms](tendency.csv):

| Shape, grid, frame, k | Background | A′ × mean n | Zonal flow | Streaming | Penalty | Total |
|---|---|---:|---:|---:|---:|---:|
| NT 24, 4, 11 | Modified | 1.61 | −1.30 | −0.77 | −2.07 | −2.49 |
| NT 48, 4, 11 | Modified | 1.10 | −0.15 | −0.79 | −1.12 | −0.96 |
| NT 48, 4, 22 | Modified | 2.69 | −2.62 | −0.98 | −3.43 | −4.27 |
| PT 24, 6, 7 | Native | 2.00 | −0.22 | −0.37 | −1.38 | +0.008 |
| PT 24, 6, 7 | Modified | 0.89 | −0.22 | −0.37 | −1.38 | −1.10 |
| PT 48, 5, 22 | Native | 7.51 | −5.40 | −0.82 | −4.09 | −2.76 |
| PT 48, 5, 22 | Modified | 3.13 | −5.40 | −0.82 | −4.61 | −7.65 |
| PT 48, 6, 7 | Native | 1.97 | −0.007 | −0.71 | −1.12 | +0.23 |
| PT 48, 6, 7 | Modified | 0.86 | −0.007 | −0.71 | −1.34 | −1.11 |

Totals also include the product, magnetic drifts and losses. Large
radial and binormal terms partly cancel. For example, PT at k22
with the native background has x,y,z contributions +43.05, −44.74,
−1.07 µs⁻¹. The penalty is not the only opposing term; removing
it would also change the subsequent state.

## Keep the entire field fixed

We can compute the **A′ × mean n** term even for NT because this term
requires no temperature, primitive trace or higher moment. No integration
from failed origins. The [background contrast](ADMISSION.md) preserves
all eight charge coefficients and every nonzero y mode. It changes the
common density background but neither the field nor the measured
perturbation. The correction to this term is exactly linear in the
removed background. Decompose it into the seven nonconstant spatial
basis functions.

| Shape | Ny | k | Native A′ × mean n | Modified | Restore x only | Two-cell rule |
|---|---:|---:|---:|---:|---:|---:|
| NT | 24 | 11 | 3.484 | 1.613 | 3.487 | 3.276 |
| NT | 48 | 11 | 2.363 | 1.099 | 2.363 | 2.223 |
| NT | 48 | 22 | 5.742 | 2.688 | 5.749 | 5.348 |
| PT | 24 | 7 | 1.996 | 0.886 | 1.996 | 1.918 |
| PT | 48 | 22 | 7.508 | 3.133 | 7.516 | 7.340 |
| PT | 48 | 7 | 1.973 | 0.857 | 1.972 | 1.912 |

The modified term is smaller by **2.14–2.40×**. In the six comparisons,
adding just the measured common x coefficient recovers **99.94–100.25%**
of the gap. A contribution can exceed 100% because other changes oppose
it. Computing the same term with the measured native potential *only
in this offline diagnostic* also gives a factor 2.13–2.62. This is
not an artifact of solving the field twice. The direct changes of the
other six basis terms are tiny for this projection; they could matter
for other observables.

## Why ordinary slopes miss it

At the original-grid growth origins, the common density m = (nᵢ+nₑ)/2
peaks in the second radial cell when averaged over y,z. The inner
cell slopes steeply up. The next slopes down *inside* the cell,
even where a centered stencil would still slope up. The usual minmod
construction sets both the boundary slope and the slope at a local
maximum to zero. Averaged over z:

| In n₀ units | m₀ | m₁ | m₂ | measured h₀ | measured h₁ |
|---|---:|---:|---:|---:|---:|
| NT | 2.295 | 2.620 | 2.463 | +0.607 | −0.154 |
| PT | 2.215 | 2.682 | 2.471 | +0.805 | −0.213 |

Here h is the center-to-outer-face increment. Try a simple rule:
approximate the outer trace of cell 1 by the mean of cell 2 and
share the cell 0/1 interface. At each z, using y means only,

$$h_1=m_2-m_1,\qquad h_0=m_1-m_0-h_1.$$

Add h/√3 to the normalized radial P1 coefficient of both densities,
only in those two cells. This is not a zero boundary condition or
a physical derivation of the absorbing layer. A continuity rule cannot
exactly match discontinuous traces. In particular it underestimates
the mean h₀ in both original cases.

Compare the absolute drive error divided by the absolute difference
between full and modified backgrounds. A value of 1 means no improvement.

| Reconstruction | Median, six original modes | Median, 12 more snapshots/modes |
|---|---:|---:|
| Minmod, zero at boundaries | 1.003 | 1.002 |
| Centered, first-order at boundary | 0.875 | 0.868 |
| Centered, second-order at boundary | 0.741 | 0.717 |
| **Two-cell rule** | **0.091** | **0.097** |
| Measured x only | 0.0011 | 0.0011 |

The two-cell rule beats all three mean-only stencils in **18/18**
comparisons. It overshoots twice on the later fine-grid PT state,
by 8% and 18% of the gap. The three standard stencils apply everywhere;
the two-cell rule only reconstructs x0–1. [Cell contributions](sites.csv)
show the first cell alone accounts for 66–70% of the missing term
with measured x. A separate direct Fourier face summation reproduces
all 54 full, modified and two-cell drive rates within 1.46 × 10⁻¹⁰ µs⁻¹.

**Limits.** This rule came from inspecting the two original profiles,
not a new validation set. The extra frames are correlated and also
from these two replays. The reconstruction uses only cell means for
the common radial slope, but the electric field still needs subcell
charge. Other moments, penalty, pressure positivity, later times and
transport remain untested by this rule. Near-Nyquist onset may depend
on the kinetic grid and the absorbing inner boundary. These are
properties of the reduced numerical operator, not proof of a physical
instability or an identified kinetic growth mechanism.
