# E10 · Mean-advection controls at the origin

[Plan](PLAN.md) · [Prior input construction](../flux/START.md) · [Operator](../../../../e1/gyrofluid/drift/operator.py)

All eight variants use the original NT radial input, metric and clock file.
We authenticated all three against the prior worker archives. The driver
uses only the first two native times. A zero-duration call for each arm
evaluated one RHS, accepted zero steps and left all ten integral bins
empty. The initial density, potential, inner states and midplane cuts
matched the archived N origin within the preflight tolerance. All full
and active face and corner screens passed.

- The potential from a separate physical-space plane solve agreed to
  3.1 × 10⁻¹² V. The largest disagreement between the sum of the 50
  density terms and the independently sampled RHS was 2.85 × 10⁻¹⁴.
- A separate nodal reconstruction of radial and binormal fluxes agreed
  within 2.0 × 10⁻¹⁴. Only the expected density contribution changed:
  mean y advection or x1/x2 fluctuating drift on mean density. The
  initial penalty remained fixed. L/H and R/T changes were equal and
  opposite, and Z−N equaled (C−N)+(S−N) within 2 × 10⁻¹¹.
- The relative work check was below 2.7 × 10⁻¹⁵. The sum of the
  four split y rates matched the direct lift within 1.86 × 10⁻¹⁴
  scaled error. The independent k11 symbol agreed within 1.15 × 10⁻¹⁵.
  Rates here use solver units.

For either velocity part multiply by electron density at each y
Gauss site. Write the product as even value E (average) plus or minus
odd value O (half difference). The centered face operator on the cell
mean, with θ = 2πk/24 and the negative Fourier exponent, gives

$$-\left[i\sin(\theta) \widehat E+
\sqrt 3(1-\cos(\theta))\widehat O\right]/\Delta y.$$

Average over the four remaining node pairs. This is the symbol of the
fluid central flux, **not** of the numerical penalty, volume evolution
of the slopes, or native kinetic flux. At k11 the coefficients have
magnitudes 0.259 and 3.405 before division by Δy. A small odd component
can matter; the size of the coefficient alone does not establish that it does.
