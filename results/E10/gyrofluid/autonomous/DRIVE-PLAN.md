# What suppresses the early modes? · controls before results

[The observation](ONSET.md) is not causal. Test **numerical attenuation**
separately from **mode selection by the kinetic calculation**. Use training
pilots 00194 and 00222 only (κ = 1.7, δ = −0.6 and +0.6, 1 MW), no neural
input. No diagnostic intervention counts as a cold benchmark pass.

## A. Fluid response at fixed physical wavelength

Use the path-sheath discretization `b13171a` with 8 ns SSPRK3 steps and the
same 120° sector. Vary only the stated terms. The reference target is the
**growth** seen by 10–14 µs, not the phase of a particular realization.

* Initialize the binormal mean of the genuine frame-zero conserved fields;
  only the roundoff-scale velocity structure is lost. No finite seed in
  the benchmark. In these **separate** controls multiply all moments of
  both species by 1 + ε exp(−x²/(2σ²)) cos(2πky/Ly) with σ = 3.6 mm,
  x measured from the inner absorbing face, y from the periodic seam,
  ε = 10⁻⁶. Use the same cell-centre convention at each resolution. This
  leaves no charge perturbation and preserves velocity and temperature.
  k = 7 and 11 are the observed modes; k = 2 is a longer-wave control.
  An independent velocity probe adds the same normalized flow perturbation
  to **electrons only**, preserving internal temperatures. This separates
  a neutral disturbance from a parallel-current disturbance.
* Report electron and ion density RMS in the injected Fourier mode, plus
  potential, over the whole domain and the first two cells. Record all
  other modes, failures and budgets. Primary gain: whole-domain nₑ amplitude
  at 14 µs divided by its own initial amplitude (velocity probe: divide by
  initial normalized electron momentum amplitude). Give selected times and
  peak too. Do not equate finite-time gain with an eigenvalue. No inference
  from a component below 10⁻¹³ of reference density. Keep that value visible.
* For density seeds: 24, 48, 96 binormal cells at fixed sector length;
  unchanged x, z, y-independent geometry, total input and physical k. Also
  on 24 cells independently reduce the Rusanov penalty to one quarter in
  y, x or z. These are numerical probes, not endorsed replacement fluxes.
* On the original 24-cell grid shift the core return and heating profile
  off the wall (centre x = 15 mm at fixed width and volume normalization),
  or block inner losses and their adaptive particle return together while
  retaining direct thermal power with the original profile. The latter is
  **coupled boundary and return removal**, not a pure boundary effect.
  Repeat native-resolution density probes at ε = 10⁻⁸ and half timestep.
* Compare geometric and numerical effects on the same initial disturbance.
  Growth of 7 or 11 relative to 2 with refinement implicates resolution;
  a large change under viscosity reduction at fixed grid localizes a
  discretization effect more specifically. Neither establishes the origin
  of kinetic growth. Include both reciprocal mode/shape combinations.

## B. Kinetic control

Use the original Gkeyll startup revision, not the later revision or a fluid
restart. Reconstruct the deck's kinetic Maxwellian, geometry and 1 MW inputs.
First verify the unmodified physical setup and that the early inner-cell
localization and modes recur. Use the same initial-value problem for y
refinement and inner-boundary/source interventions. Record actual solver
clocks and initial-state mismatches. If a changed processor or solver path
cannot reproduce the baseline phenomenon, do not claim a kinetic cause from
that comparison. Document the executable, precision, interventions and
admission checks before dispatch. No reuse of an old compute lease.
