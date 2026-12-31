# E10 · Can spatial DG recover the measured instability?

Freeze before evolution. [The cell-average hierarchy](../hierarchy/README.md)
damped the measured modes at all four velocity orders. [Supplying charge
structure](../hierarchy/SPATIAL.md) recovered much of the instantaneous
field, not the dynamics. Test whether a 3D solver **evolving** spatial
coefficients can reproduce the rapid growth. No new kinetic run or fit.

## Conditions

Two inspected 1 MW training shapes, κ = 1.7: 00194 (NT) and 00222 (PT).
Use the same [original native replays](../autonomous/STARTUP.md) throughout
each comparison, not ratios between archive and replay. Use full P1
spatial coefficients from the authenticated DG diagnostics, 36 × Ny × 16,
same 120° sector, both resolutions. Use the actual time between native
outputs. Target power 1 MW per species. No temperature or density floors,
deleted cells, reset, artificial seed or measured feedback. Exclude no
failed run. No neural input. Compute potential from ion minus electron
density including slopes at every Runge–Kutta stage.

**Primary: six velocity moments per species. Control: four.** Both evolve
all eight tensor P1 spatial coefficients of each moment. The archived
nine-channel DG diagnostics supply density, parallel momentum, parallel
second moment and perpendicular second moment per species. They do
**not** supply full spatial coefficients of M3. Use a matched initial
bi-Maxwellian third-moment lift with zero central heat flux at the eight
Gauss nodes. Let six evolve the thirds; four retains the algebraic
zero-central-third closure. Neither is the older four-moment gradient
closure. We compare these two models at fixed spatial treatment, not a
pure spatial intervention against the earlier hierarchy. Never pass
measured φ to either model.

## Attempts and targets

For each of the five distinct starts below, run both orders and 1,000
and 2,000 equal SSPRK3 steps per native interval (≈2 and ≈1 ns). Score
both listed modes from a single NT fine trajectory. No selecting the
best time step or fitting a mode.

| Shape | Ny | Frames | Nominal µs | Sector k | Known native gain |
|---|---:|---|---|---|---:|
| NT | 24 | 4→5 | 8→10 | 11 | 147.90 |
| PT | 24 | 6→7 | 12→14 | 7 | 33.07 |
| NT | 48 | 4→5 | 8→10 | 11, 22 | 206.20, 289.73 |
| PT | 48 | 6→7 | 12→14 | 7 | 18.82 |
| PT | 48 | 5→6 | 10→12 | 22 | 183.54 |

20 perturbed attempts. Also run **eight separate symmetry checks**,
frame 0→1 with both orders on both grids at 1,000 steps. No artificial
seed. A missing startup perturbation is not evidence about the gain
of an existing one. These short checks do not measure transport.

## Readout

* Gain = endpoint / initial RMS amplitude in the indicated Fourier mode
  of electron density **cell means**, equal weights over x,z. Compare
  complex mode evolution and total fluctuation norms as well as gain.
  Record undefined ratios as such. Also check the native y-odd density
  coefficient and the binormal potential gradient separately.
* On the original grid use the requested growth bands **74–295 NT,
  16.6–66 PT**. Require both time steps in band, physically admissible,
  and gains within 10% of the finer-step result. On the refined grid
  check the same physical k over the same numbered frames and the k22
  onset mode separately against their **own** reference, within a factor
  two and the same step robustness. Do not equate growth with a correct
  phase, a grid-converged physical instability or autonomous turbulence.
* Screen all cell means and all eight evolved quadrature nodes at
  initialization and every stage. Stop at the first nonfinite or
  nonpositive density or temperature. Count face and corner violations
  separately at input and output; report an inadmissible trace rather
  than calling it a physical success. Check the implied fourth-moment
  Gram test separately for six. Retain all rejections and stops.
* Check the field at initialization against the independent spatial
  inversion and against native diagnostics. Track particle and energy
  budgets including field energy, recycling, loss, source, numerical
  work and any non-reciprocal polarization work. Report the full energy
  discrepancy, not just a residual after subtracting known work.
  No claim of exact energy conservation from a non-adjoint map.
* Keep the [earlier field ablations](../hierarchy/SPATIAL.md) descriptive.
  Distinguish low starting field error, positive integration, instability
  gain, and future transport. No advancing to a longer run here.

Credit: Antoine C. D. Hoffmann and the Gkeyll TCV team.
[Dataset](https://doi.org/10.5281/zenodo.20146930) ·
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
