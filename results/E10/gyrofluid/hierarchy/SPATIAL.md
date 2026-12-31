# E10 · The field solve needs spatial information inside cells

**At twice the binormal resolution, measured in-plane charge structure
cut the error in the k22 potential gradient by 12.3× NT and 13.4× PT.**
Same field operator, same instant, same velocity moment: density. The
change was which **spatial coefficients** of ion minus electron density
entered that operator.

This [prediction](FIELD-PLAN.md) passed for both shapes. It did **not**
generalize to every later wavelength. At 16 µs, the same in-plane model
missed the leading refined NT gradient by **95.5%**. Resolving charge
along the field line as well brought this down to **12.8%** in a
separate post hoc check.

[![Errors in eight gradient comparisons](spatial.png)](spatial.png)

**Scope.** Diagnostic inversion of a single snapshot, not an evolution
experiment. No measured potential input; the last three columns use
measured spatial density coefficients unavailable to the autonomous
[4/6/9/12-moment solvers](README.md). Nothing here establishes that a
reduced solver can evolve these coefficients, recover instability or
reproduce turbulent transport. The two shapes are training pilots, not a
new holdout.

## What we predicted

Use two existing [Gkeyll controls](../autonomous/STARTUP.md) at 48 y cells
on the same sector. Both have a broad onset peak at k22. The
[pre-comparison commit](https://github.com/spolu/tokamak/commit/8b0b002b088f74f014da278df55cd1ead6e03a86)
included the **24-cell** charge experiment, plus the 24- and 48-cell
potential derivative diagnostics. The **48-cell charge-to-field**
scores below were not known. No fitted parameters, new runs or grid
interpolation. Hold the axisymmetric x,z geometry fixed; halve Δy and
recompute the twist in grid cells.

Target: binormal derivative ∂ᵧφ of the piecewise-linear native field,
averaged within each cell, at the nominated Fourier mode. Compare the
whole complex x,z array including phase, both ends and all 36 radial
cells. Error = ‖model − target‖₂ / ‖target‖₂. One component of the
electric field, **not** the full radial E×B drift, which also includes
∂zφ and metric factors. Each row uses its own native snapshot.

| 48 cells | Mean charge | Mean + measured y | Mean + x, y, xy | Full / mean error |
|---|---:|---:|---:|---:|
| NT, 10.003 µs, k22 | 98.05% | 21.03% | **7.99%** | .0815 |
| PT, 12.001 µs, k22 | 96.12% | 20.31% | **7.18%** | .0747 |
| NT, 16 µs, k3 | 146.82% | 149.13% | **95.51%** | .651 |
| PT, 16 µs, k7 | 37.75% | 35.05% | **29.09%** | .771 |

Only the first two rows had decision thresholds. The four-coefficient
errors had to fall below 30% and below half the mean-only errors.
Adding only y also had to improve both shapes. The 16 µs rows show why
the result should not be extrapolated to longer wavelengths. In NT the y
slope alone **worsened** the later result. [Full precision](refined.csv) ·
[24-cell diagnostics](load.csv).

## Why a centred difference fails even with the right potential

For a field continuous and linear in y within each cell, the cell
mean is the average of its two face values. Its within-cell derivative
is their difference divided by Δy. For mode k on N cells take
a = πk/N. Then

$$
\widehat{\partial_y\phi}_{\rm linear}
=\frac{2i\tan a}{\Delta y}\widehat{\bar\phi},\qquad
\frac{\widehat{\partial_y\phi}_{\rm centred}}
{\widehat{\partial_y\phi}_{\rm linear}}=\cos^2 a.
$$

This ratio compares **two discrete representations**. It is not the
sinc response to a continuum sinusoid. At Nyquist the cell mean cannot
determine the slope; we never invert that mode. Near Nyquist the inverse
amplifies errors in the mean, so it is not a stand-alone repair.

[![Gradient response to exact potential means](derivative.png)](derivative.png)

Use actual native φ **only for this derivative diagnostic**, not for
charge inversion. The centred difference retains **1.71%** of the
measured gradient amplitude at k11/24 NT, **37.2%** at k7/24 PT, and
**1.70%** at k22/48 in both shapes. Across eight comparisons the linear
identity predicts the measured gradient with 0.10–5.65% error. The
residual squared error is concentrated at z=0 (over 99.99%); that is
where Gkeyll remaps the lower skin. All rows include that layer.
[Derivative checks](derivative.csv).

The same identity does **not** apply to discontinuous charge. For
example, imposing it directly on charge gives 195% and 265% gradient
error at k22. Projecting one smooth Fourier wave gives 100% and 102%.
Even a complex multiplier fitted to the true gradient separately at each
k22 snapshot cannot get the bilinear mean-only result below **81.3% NT
or 52.1% PT**. This bound allows any amplitude and phase common to x,z:
for input b and target t, project t onto the single complex vector b.
It does not exclude richer models with x,z coupling.

### Two distinct errors, not a single correction factor

The autonomous field solver does not receive the correct potential
means. At the 24-cell NT growth origin it overestimates the k11
potential norm by **10.8×**, but with cosine only **.15**. The centred
derivative then retains about 1/59 of the linear-field response.
Together these yield a gradient amplitude ratio **.184**, not .017,
and relative error **.989**. The PT k7 gradient amplitude ratio is
.866 with error .675. Neither is a growth rate.

This is not primarily lost precision in the archive. With the original
field operator on native float64 densities, the all-mode fluctuation
errors in potential are **7.55 NT / 2.28 PT**, close to the archived
7.56 / 2.27. Rounding just those two densities to float32 before
subtracting changes that operator’s k11/k7 potential by **0.47% / 0.14%**
relative to its own unrounded answer. The separate archive and native
replay have slightly different clocks. [Field table](field.csv).

## Why the low-mode exception matters

The four-coefficient model left **67.7% NT and 56.9% PT** of the
refined 16 µs squared gradient error in the first and last z cells.
Those cells held only 13.5% and 7.6% of target power. We therefore
separated the effects of parallel projection, twist and missing z
coefficients. The following comparisons are **post hoc**, not part of
the k22 prediction.

| Charge and parallel treatment | 16 µs NT k3 | 16 µs PT k7 |
|---|---:|---:|
| 1,x,y,xy; shared end load and lumped mass | .955 | .291 |
| Same; twist after solving, no shared end load | .722 | .254 |
| Same; consistent parallel mass matrix | .596 | .209 |
| Same; estimate all z slopes by finite differences | .409 | .127 |
| Measured 1,x,y,xy,z; omit xz,yz,xyz | .433 | .184 |
| Measured **all eight spatial coefficients** | **.128** | **.107** |

These eight are **not eight velocity moments**. They are the tensor P1
coefficients 1,x,y,z,xy,xz,yz,xyz of a **single scalar charge field**.
All-eight gradient errors ranged from .057 to .128 across the eight
snapshots; minimum cosine .9918. This improved the longer waves but
slightly worsened two short-wave cases versus the original in-plane
solve. Relative L2 on the **entire potential**, including its mean, fell
from .726–1.154 to .135–.161. Approximating J slopes as well gave
.115–.146, not exact agreement. [All controls](parallel.csv).

## Method and verification

* Read verified native DG diagnostics on the original Miller charts.
  Gkeyll stores spatial P1 coefficients in an orthonormal basis. Divide
  by √8 so the constant coefficient is a mean. For each nonzero,
  sub-Nyquist k, the normalized y coefficient (index 2) equals Δy times the cell-average ∂ᵧφ divided by 2√3. The
  derivative comparison uses this common scaling. At 24 cells use the
  fixed growth-challenge k at both times; at 48 cells use the reported
  density peaks at onset and 16 µs. Do not equate different frame times
  or determine the peaks again from the gradient.
* [Bilinear solve](../../../../e1/gyrofluid/ladder/bilinear.py): continuous
  nodal products of linear functions in x,y. Integrate the four in-plane
  coefficients of the J-weighted load against the nodal basis. Keep the
  same cell-constant polarization tensor, radial grounds, limiter corner
  and lumped parallel connection as the fluid control. Solve each y mode
  by a tridiagonal system in x; project the nodal potential onto cell
  means. Use the linear identity for its derivative. The first column
  of the figure instead uses the original finite-volume solve and centred
  derivative. No measured potential or later frame enters either solve.
* [Parallel controls](../../../../e1/gyrofluid/ladder/parallel.py):
  follow the order of operations in Gkeyll revision `75c25360e3de`,
  `gyrokinetic/apps/gk_field.c` (3D ES_IWL): project charge with free
  z ends, solve perpendicular planes, then apply the lower twist.
  Retain the reduced model’s overlap interpolation, not the native
  sheared DG remap. Consistent projection assembles the 1D element mass
  matrix [[2,1],[1,2]]/6 instead of lumping. Use cell-average J except
  in `jac8`, which uses finite-difference x,z,xz slopes at tensor Gauss
  nodes. The controls do not implement a time-dependent, energy-compatible
  replacement for the existing operator.
* [Tests](../../../../e1/tests/test_ladder_field.py) compare the Fourier
  implementation to direct periodic real-space finite elements with
  Gauss quadrature. An independent real-space check of 136 planes,
  including the grounded corner, used least squares on the z quadrature
  nodes. All-eight potential means agreed within 1.3 × 10⁻¹¹ V. The
  spatial diagnostics reproduced the published coarse tables byte for
  byte when extended to the finer mesh.
* With verified private controls, run the modules
  [field](../../../../e1/gyrofluid/ladder/field.py),
  [slope](../../../../e1/gyrofluid/ladder/slope.py) and
  [parallel](../../../../e1/gyrofluid/ladder/parallel.py) as
  `python -m gyrofluid.ladder.MODULE "$PRIVATE" "$PACKETS" "$REPORT_SHA" "$OUT"`
  with `PYTHONPATH=e1:.` and fresh output directories. Public plots:
  `python spatial_plot.py /tmp/hierarchy` from this folder, with the
  destination directory already present.

**Next test:** evolve the spatial density coefficients rather than reading
them. Hold velocity order fixed, verify the charge-to-potential map and
its discrete work balance, then repeat the same growth intervals. The
present experiment cannot tell whether the short waves themselves are a
physical instability or a grid-sensitive Gkeyll effect.

Credit: Antoine C. D. Hoffmann and the Gkeyll TCV team.
[Dataset](https://doi.org/10.5281/zenodo.20146930) ·
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
