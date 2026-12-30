# The fluid discretization filters out the wavelengths that appear first in Gkeyll

**One cause of the gap is numerical.** At fixed 24-cell grid, reducing
only the binormal numerical penalty to a quarter leaves **127×** more
amplitude in mode 11 on negative triangularity and **16.2×** more in
mode 7 on positive triangularity. These are the [early kinetic peaks](ONSET.md).
Weakening the other directions by the same amount does not reproduce this.

**Not a cure:** on all three grids both disturbances end smaller than
they started. No comparison shows autonomous recovery of kinetic growth.
These are mode-by-mode probes, not the [cold benchmark](VARIANTS.md).
This first set deliberately retains the original solver's **low target**:
one sixth of the [deck setting](POWER.md). The [separate target test](DRIVE-POWER.md)
changes only that convention.

![Injected-mode amplitude ratios](sector.png)

## Same sector and physical wavelength, more binormal cells

Start from each pilot's frame-zero ring means. Give both species the
same small relative density wave concentrated near the inner boundary;
keep velocity and temperature, hence no initial charge wave. Each mode
runs separately. Gain = electron-density RMS in the injected mode at
14 µs / initial RMS in that mode, over the whole domain. One means no
net change. Initial RMS is 2.8623 × 10⁻⁷ of reference density.

| Shape | k | 24 cells | 48 | 96 | 96 / 24 | 24 with ¼ y penalty |
|---|---:|---:|---:|---:|---:|---:|
| NT | 2 | .3349 | .3835 | .3955 | 1.18× | .3831 |
| NT | 7 | .00689 | .0568 | .2395 | 34.8× | .0739 |
| **NT** | **11** | **.000395** | **.00599** | **.2981** | **754×** | **.0503** |
| PT | 2 | .2855 | .3188 | .3268 | 1.14× | .3172 |
| **PT** | **7** | **.00532** | **.0474** | **.1494** | **28.1×** | **.0862** |
| PT | 11 | .00108 | .00155 | .0401 | 37.2× | .0564 |

Both κ = 1.7; δ = −0.6 (NT, 00194) and +0.6 (PT, 00222).
**The order of 7 vs 11 flips on NT.** With 24 cells mode 7 retains
17.4 times the fraction retained by 11. With 96 cells 11 retains 1.24
times that of 7. PT still favors 7 over 11 by 3.72× on 96 cells. At
96 cells the NT mode 11 trace even rises from .209 at 10 µs to .298
at 14 µs. But k=2 ends higher than either in both geometries. This is
a two-mode ordering in separate experiments, **not** a prediction that
a broadband seed will select those modes. Neither resolution nor initial
perturbation family is demonstrated converged.

## Controls

* Keep the original 24 cells and reduce the radial or parallel penalty
  instead. For NT k=11 the amplitude ratios relative to the original are
  **0.56× / 0.97×**, for PT k=7 **0.84× / 1.37×**. Quarter y penalty
  changes the longer k=2 by only **1.14× / 1.11×** (NT/PT). So the
  sensitivity is both directional and wavelength dependent.
* Moving the source 15 mm into the domain **reduces** the two matched
  short-wave amplitudes to 6.1% and 14.7% of baseline. Blocking both
  inner absorption and its particle return, while keeping thermal power,
  reduces them to 5.5% and 14.4%. This implicates the boundary layer
  in supporting the short waves, not necessarily driving the instability.
  These controls change the background too.
* Across all six baseline density probes, a 100× smaller input changes
  gain by <0.0012%; halving the timestep changes it by <0.038%.
  The unperturbed controls stay below 7 × 10⁻¹⁶ RMS. An electron flow
  perturbation instead of neutral density leaves normalized density
  amplitudes of 1.53 × 10⁻⁶ and 3.79 × 10⁻⁵ relative to injected electron
  momentum for the two matched modes. That is a different transfer, not
  damping of a density seed.
* All 68 runs completed 14 µs with positive moments and no clipping.
  All 66 seeded responses above the predeclared amplitude threshold.
  Worst particle and energy budget errors 4.2 × 10⁻¹³ and 4.81 × 10⁻⁷.
  Absolute numerical energy redistribution up to 2.54% of initial energy.
  Realized fluid core heating 0.1667 MW per species throughout in the
  integrated budget. No inference about Gkeyll's physical dissipation.

## Why these modes are numerically vulnerable

At fixed radius and poloidal angle, let cⱼ = cos[(j+½)θ], θ = 2πk/Ny,
dⱼ = cⱼ₊₁ − cⱼ and sⱼ = minmod(dⱼ₋₁,dⱼ). The slope-limited jump at
face j+½ is Jⱼ = dⱼ − (sⱼ+sⱼ₊₁)/2. At t=0 the seeded velocity and
temperature are uniform in y, so the Rusanov speed a is constant on each
ring. Project just the jump term in the density derivative onto c:

$$-\frac{\langle c,\dot c\rangle_{\rm jump}}{\langle c,c\rangle}
=\frac{a}{2\Delta y}\frac{\sum_j d_j J_j}{\sum_j c_j^2}.$$

Here a includes the physical speed normalization and division by the
metric Jacobian. Weight each ring by its squared initial density
perturbation. With 24 cells, this single term damps the electron
density amplitude at **0.322 µs⁻¹** for NT k=11 and **0.125 µs⁻¹**
for PT k=7. For k=2 the rates are only 0.0051 and 0.0037 µs⁻¹.
At 96 cells, the first two rates become **0.0529 and 0.0092 µs⁻¹**.
Direct differences between the whole C++ right-hand sides with full
and quarter y penalty reproduce all 36 analytic projections (two species,
two shapes, three resolutions and three modes) to within 1.3 × 10⁻⁸
relative. This is an instantaneous projection, not a constant exponential
damping law or a prediction of the nonlinear trajectory.

Resolution also changes the centred derivative used for radial E×B drift.
Its response relative to the exact derivative on a sinusoid is sin(θ)/θ.
For k=11 this rises from **9.0% to 91.6%** between 24 and 96 cells; for
k=7 it rises from 52.7% to 96.5%. The discrete polarization Laplacian
has a different symbol. Refinement is therefore **not** equivalent to
changing one penalty. It changes what the electric field can do to the
wave, the twist interpolation and other spatial errors too.

[Symbols and rates](penalty.csv) · [derivation in code](../../../../e1/gyrofluid/penalty.py)
· [operator checks](../../../../e1/tests/test_gyrofluid_drive.py).

[Plan](DRIVE-PLAN.md) · [all gains and budgets](sector/gain.csv) ·
[response samples](sector/response.csv) · [integrator](../../../../e1/gyrofluid/drive.cpp)
· [scorer](../../../../e1/gyrofluid/response.py) · [plot](response_plot.py).
Job `drive01`, revision `766a0b6`. Two independent reductions from the
verified archive matched byte for byte; direct per-mode CSV ratios also
reproduced the gains. The higher-resolution grids resolve the initial
binormal mean, not new kinetic information.
[Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff) ·
[dataset](https://doi.org/10.5281/zenodo.20146930).
