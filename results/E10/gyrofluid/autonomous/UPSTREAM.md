# What did the upstream solvers actually simulate?

**Neither upstream problem reproduces the Miller scan.** We built CPU release
executables and tested field evolution on their native problems. FELTOR
isolates the effect of evolving temperature and heat flux on a TCV pulse.
BOUT++ exposes a clock issue in the example's fixed-step integrator. Only
the [separate four-moment run](BASELINE.md) starts from the scan's initial
conditions and uses its chart, power and physical clock.

## FELTOR v8.3.1 · same code, thermal vs isothermal

**Most of the apparent difference happens without the pulse.** At time 20,
the global RMS gap in the change of potential falls from 0.02867 to 0.000103
when we subtract matched no-pulse controls. That is a factor of **278**.
The residual is 0.94% of the thermal potential response to the pulse. The
electron parallel flow is more sensitive (5.34%). This is an early transient,
not evidence for or against isothermal closures in developed turbulence.

![Time-20 FELTOR pulse controls](controls.png)

For each field and mode, let D be the final field minus its own initial field.
Run with and without the pulse. The response is S = D(pulse) − D(no pulse).
Compute **differences of fields first**, then volume-weighted RMS using the
release's `vol2d` weights and uniform toroidal grid. Left: ‖Sₜ − Sᵢ‖ /
‖Dₜ(pulse) − Dᵢ(pulse)‖. Right: ‖Sₜ − Sᵢ‖ / ‖Sₜ‖. Subscripts t and i mean
thermal and isothermal. These are ratios of norms, not fractions of variance.

| Field | Raw gap | After subtraction | Relative to thermal signal | Interior only |
|---|---:|---:|---:|---:|
| Electron density | 3.84e−5 | 4.80e−7 | 0.045% | 2.06% |
| Ion density | 2.38e−5 | 5.38e−8 | 0.005% | 0.50% |
| Electron parallel flow | 4.97e−3 | 9.14e−5 | 5.34% | 5.93% |
| Ion parallel flow | 1.58e−3 | 1.87e−7 | 0.145% | 0.128% |
| Potential | 2.87e−2 | 1.03e−4 | 0.94% | 0.96% |
| Vector potential diagnostic | 8.51e−2 | 3.77e−4 | 0.63% | 0.62% |

Interior requires both wall and sheath masks zero (58.9% of volume). The
density denominator changes substantially: the thermal pulse-induced change
in electron density has RMS 0.001075 globally but only 0.0000296 inside.
The flow and potential contrasts depend less on this choice. Zero initial
velocity does not equilibrate the insulating sheath. Subtracting the
background retains nonlinear interactions with that transient. We have
not isolated an individual heat-flux term or shown that the sheath alone
caused the transient.

**Setup.** [Thermal alpha-1](https://github.com/feltor-dev/feltor/tree/2aec34b39722ce6ae8c8b363981ae1ad4cb95589/src/thermal),
same binary and input except for `isothermal`. Six moments/species vs
T⊥ = T∥ = 1 and zero heat flux. Two species at physical mass ratio,
β = 10⁻⁴, collisionality 3.43 × 10⁻⁶, qlandau = 3. Initial density and both
pressures have unit background plus a Gaussian of amplitude 0.1, width
0.15a at R₀ + 0.72a, Z = 0, toroidal width π/4. Zero initial flow and heat
flux. The two controls change only amplitude to 0. No external source.
Fixed wall, insulating sheath, flutemode, FCI. Release cylindrical TCV
equilibrium. The coarse 24 × 40 × 8 grid resolves one toroidal standard
deviation with one plane spacing.

TVB-3-3 steps 1/16 and 1/32 in code time, samples 0, 5, 10, 15, 20.
The global potential gap relative to pulse response changes from 0.940% to
0.941%; electron parallel flow from 5.338% to 5.338%. The following *unweighted*
timestep check uses the pulse only. Error = ‖fine − coarse‖ at the end divided
by ‖fine end − fine initial‖, same executable for each pair.

| Executable / mode | Δnₑ RMS, fine | nₑ error | φ error | Fine wall s |
|---|---:|---:|---:|---:|
| Thermal, six moments | .0031311 | 3.04e−5 | 5.14e−4 | 45.9 |
| Thermal, isothermal flag | .0031647 | 2.90e−5 | 3.89e−4 | 44.9 |
| Standalone FELTOR | .0027188 | 1.16e−6 | 5.74e−5 | 32.1 |

Thermal T∥ RMS changes: e .005414, i .005903; both exactly zero under
the flag. `e-u` is flow; `e-upara` is a heat-flux velocity, not heat flux.
The standalone executable uses different transport coefficients and
vector-potential convention. Its zero-pulse pair aborted with a nonfinite
dot product; **no** standalone background-subtracted result. Other failed
setup attempts: no-sheath initialization, an elliptic failure and nonintegral
output intervals. Wall times are concurrent single-process runs, not a
performance ranking.

### Doubling all three spatial resolutions

Repeated all four thermal/flag × pulse/background runs at **48 × 80 × 16**,
same 1/32 step. All four reached time 20 in 423–425 s each. The potential
gap still shrank by **238×** after subtraction (0.03191 → 0.000134).
Relative to the thermal pulse signal:

| Field | Original grid | Doubled grid | Doubled, interior |
|---|---:|---:|---:|
| Electron density | 0.045% | 0.152% | 5.95% |
| Ion density | 0.005% | 0.005% | 0.34% |
| Electron parallel flow | 5.34% | 9.65% | 13.67% |
| Ion parallel flow | 0.145% | 0.165% | 0.160% |
| Potential | 0.94% | 1.20% | 1.12% |
| Vector potential diagnostic | 0.63% | 0.87% | 0.88% |

Background dominance survives refinement. **The response magnitudes are
not spatially converged**, especially electron flow and density. These
are within-grid contrasts; we do not interpolate one grid onto the other.

## BOUT++ v5.2.0 · gyro-GEM, Cyclone

The [shipped example](https://github.com/boutproject/BOUT-dev/tree/650bfc6d0b952dc567fca625b2721b7ee543a608/examples/gyro-gem)
requested off-centre fields with staggered grids disabled. Enabling them
exposed mixed CELL_CENTRE/CELL_YLOW operations. We built a **modified,
collocated variant**: exactly 20 CELL_YLOW → CELL_CENTRE substitutions,
no edits to the library. Six perturbation moments each for electrons
and ions, Landau option 1, electromagnetic fields, shipped Cyclone
equilibrium, 64 × 32 × 32 interior. Drop only the specified two guard cells
at each x and y end for metrics. No match to the limiter, sources or chart
above. This is a short execution and refinement check, not validation of the
modified discretization. In particular, the initial ion density perturbation
peaks near 0.001; its RMS change over the run is only 2.86e−8.

**The first apparent 2.44% ion density discrepancy was a clock mismatch.**
At nominal time 2 × 10⁻⁵ the 5 × 10⁻⁷ run took 20 + 21 steps, not 20 + 20.
The [fixed-step SplitRK branch](https://github.com/boutproject/BOUT-dev/blob/650bfc6d0b952dc567fca625b2721b7ee543a608/src/solver/impls/split-rk/split-rk.cxx#L161-L185)
shortens the last clock increment but calls `take_step` with the full
timestep. A floating-point remainder can therefore add a full state update.
We reconstructed steps independently from both RHS counters (3 and 20
evaluations per step, plus 1 each per sample). The state advanced through
2.05 × 10⁻⁵. We retain the row, leave its error blank and do not rescale it.

| Compared steps | Output time | Actual steps by output | nᵢ error | φ error | Electron q∥ error |
|---|---:|---|---:|---:|---:|
| 2e−6 vs 1e−6 | 2e−5 | 5+5 vs 10+10 | 1.59e−10 | 1.68e−8 | 1.26e−5 |
| 1e−6 vs 5e−7 | 1e−5 | 10 vs 20 | 3.15e−10 | 5.15e−9 | 6.79e−6 |

Same error definition as above. The three jobs took 42.6, 83.5 and 171.7 s.
These are **solver units**, not seconds of TCV plasma time.

## Evidence and reproduction

[Build](../../../../e1/gyrofluid/upstream/build.sh) · [collocation](../../../../e1/gyrofluid/upstream/collocate.py)
· [decks and run checks](../../../../e1/gyrofluid/upstream/run.py)
· [analysis](../../../../e1/gyrofluid/upstream/evaluate.py) · [plot](controls.py).
[FELTOR pulse controls](feltor-pulse.csv) · [timestep checks](feltor-steps.csv)
· [GEM and clock audit](gem.csv).

Build with `build.sh feltor` and `build.sh gem` in a scratch directory,
then run `collocate.py` in `bout/build/examples/gyro-gem`. From the E1
environment use `python -m gyrofluid.upstream.run BUILD DEST MODES ...`.
For FELTOR use `thermal isothermal feltor --outputs 4 --end 20`, both
`--dt 0.0625` and `--dt 0.03125`, both `--amplitude 0.1` and
`--amplitude 0`. For spatial refinement use `thermal isothermal --size 2
--outputs 4 --end 20 --dt 0.03125` at each amplitude. For GEM use `gem --outputs 2 --gem-dt D` for
D = 2.00002e−6, 1.00001e−6, 5.00005e−7. The small excess avoids rounding
across a ceiling in SplitRK initialization; the actual steps are the values
in the table. The postprocessor verifies output hashes, clocks, binary
identity and controls. It uses netCDF4 1.7.2. Private output groups
`pulse04` and `pulse05` contain pulse and background (`coarse`, `fine`);
`pulse06/step5` and `pulse03/{coarse,fine}` supply the three GEM runs.
`pulse07/{pulse,control}` supplies the doubled grid; use `--refined` in
the analysis. No Gkeyll data or neural inference in this test.
