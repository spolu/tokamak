# E10 spatial DG · admission before evolution

The [planned](PLAN.md) cell means pass. Their full native spatial
polynomials do not. At NT frame 4 the parallel electron temperature is
nonpositive at 96 (Ny 24) and 192 (Ny 48) of the eight-point tensor Gauss
samples. They are at x12, z0 and z15. Minima about −13 eV. Counting
each location once even when both species fail:

| Origin | Invalid means | Invalid Gauss points | Invalid one-sided face points | Invalid corners |
|---|---:|---:|---:|---:|
| NT 24, frame 4 | 0 | 96 | 864 | 528 |
| NT 48, frame 4 | 0 | 192 | 1,728 | 1,056 |
| PT 24, frame 6 | 0 | 0 | 768 | 672 |
| PT 48, frame 5 | 0 | 0 | 1,536 | 1,344 |
| PT 48, frame 6 | 0 | 0 | 1,526 | 1,344 |

**Do not change these trials.** Reject eight NT attempts without
integration. Attempt the twelve PT cases for diagnosis only. A successful
time integration cannot erase an invalid initial trace. Numerical fluxes
use Gauss states, not temperatures evaluated by dividing extrapolated
face moments. Use the nearest interior Gauss state for absorbing and
sheath losses and evaluate the barrier along its path to the field
trace. Keep all eight cold trials unchanged. No test can make the
original joint physical criterion pass.

## Separate controlled background change

Add a second, explicitly modified panel of 20 growth attempts at the
**same** frames and steps. Let a be any of the eight supplied lower
moment fields. For each of its seven nonconstant spatial basis
coefficients subtract its y-ring mean at fixed x,z. For the two
densities subtract the **same** value: the arithmetic mean of their two
coefficient ring means. Do not modify the constant coefficient. This
linear transformation is uniform across all cells and both grids.
No clipping, density mask, changed times or local choice of reconstruction.

* All cell averages of the eight fields remain identical.
* Every nonzero binormal Fourier mode of **every** coefficient remains
  identical up to roundoff. In particular both slope and mean amplitudes
  in each nominated mode are unchanged.
* The complete ion minus electron density, including k0 and all internal
  coefficients, and hence the computed initial potential, remain identical
  to roundoff. No native potential enters the evolution.
* The binormally uniform subcell background of the other moments,
  including the common part of density, changes. So can nonlinear terms,
  including the third-moment lift. These are **not** faithful native
  initializations. A gain in this panel does not replace a failed primary
  measurement.

All five modified origins pass means, Gauss, face and corner input
screens. Apply the same stage and endpoint tests and the same gain bands
as planned. Stop on invalid means or Gauss states, even if a later stage
might recover. Report any observed trace and corner violations separately.
This amendment precedes any spatial DG trajectory results.
