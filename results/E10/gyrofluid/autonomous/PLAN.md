# E10 · Autonomous gyrofluid benchmark

30 December 2026. **No neural network, no measured future fields, no resets.**
The earlier [one-step tests](../README.md) do not answer this question.

## A · TCV Miller initial-value problem

Test a four-moment-per-species gyrofluid reduction on the original 36 × 24 × 16
grid with deuterium, electrons and self-consistent electrostatic potential.
Start with the exact archived frame-zero moments, chart and power. Evolve
number, parallel momentum, parallel energy and perpendicular pressure for
each species. Solve the reference-density polarization equation from both
densities. Follow the long-wavelength, electrostatic limit appropriate to
[the scan](https://arxiv.org/abs/2605.01117); compare to the
[Wiesenberger–Held four-moment equations](https://doi.org/10.1088/1742-6596/2397/1/012015),
including their fourth-moment and parallel-heat closures. List every
approximation to the kinetic deck and differences from the published
electromagnetic, finite-Larmor-radius system. No claim to run that full
electromagnetic model.

1. Development on the training pair 00194/00222 (κ 1.7, δ ∓0.6, 1 MW).
   Check field recovery, conservation including boundaries, nonpositive
   moments, timestep refinement and computational cost. The initial density
   and pressure fields are nearly axisymmetric. Do not silently add an
   artificial perturbation. Measure whether turbulence actually develops.
2. Target 1,000 outputs at 2 µs intervals to 2 ms. Compare with each
   matched kinetic age **only where reference frames exist**. Stop and
   preserve the first failing state for any numerical/physical failure.
   No clipping or replacing a failed run. Check fluxes and profiles at
   common ages, native end and 2 ms separately. A steady but laminar result
   is not turbulence recovery. A solver crash is not a closure rejection.
3. Freeze after engineering checks, then compare the four locally available
   1 MW validation cases (00046, 00050, 00226, 00254). No sealed tests.
   Further powers and closure variants depend on these checks. Report
   n, Tₑ, Tᵢ, turbulent particle flux and both signed conductive heat fluxes
   at z=8 over 100-frame windows using the original E0 diagnostics. Include
   time-to-solution and validity. Do not extrapolate a speedup from steps.

## B · Independent upstream implementations

Build and exercise **actual release executables**, not reimplementations:

* [FELTOR v8.3.1](https://github.com/feltor-dev/feltor/tree/2aec34b39722ce6ae8c8b363981ae1ad4cb95589):
  thermal six moments per species (alpha) vs isothermal on a common 3D
  toroidal problem. Seek a like-for-like initialization, boundary,
  discretization and time comparison. The distributed TCV geometry is
  a cylindrical equilibrium, **not** the Miller limiter chart. Report
  physical and numerical mismatches. No invented isothermal heat signal.
* [BOUT++ v5.2.0 gyro-gem](https://github.com/boutproject/BOUT-dev/tree/650bfc6d0b952dc567fca625b2721b7ee543a608/examples/gyro-gem):
  independent six-moment Scott GEM implementation. Check the upstream
  Cyclone problem before any port. Different geometry, perturbative
  formulation and boundary assumptions; cannot score as a TCV replication.

Confirm time advancement, output dimensions, nonzero dynamics, finite
fields and timestep sensitivity. Separate build/smoke tests from physical
results. Do not rank unmatched machines, plasma problems or solver clocks
as if they were the same prediction. Keep third-party sources and raw
outputs outside Git. Save inputs, checksums and compact aggregate results.
