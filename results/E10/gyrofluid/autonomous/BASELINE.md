# Primary 2 ms comparison · freeze

30 December 2026. Solver source `154f1fd` (`four.hpp`, `four.cpp`, `check.cpp`,
`solve.py`). The adapter checks binormal symmetry on every chart component
used; it no longer checks unused xz (one float32 ULP in two rings of 00046).
Pilot packets unchanged. All six initial states passed the same checks.

* One cold run each for training 00194/00222 and validation 00046/00050/00226/00254.
  1 MW, deuterium + electrons, prescribed chart, full 36 × 24 × 16 domain.
  No fitting. Start with the eight E0 moments; zero charge implies zero
  potential. Keep the tiny archived parallel moment variations as is.
* Use the continuous parallel potential, conservative face work, SSPRK3,
  250 substeps/output (8 ns), 0.5 m heat-length cap. No retries inside the
  integrator. Log first loss of positive density, parallel or perpendicular
  temperature; preserve the failed attempt. Measure worst cumulative particle
  and energy defects relative to initial totals including field energy, after
  accounting for sources and losses. Flag a budget error above 10⁻⁴.
* Engineering gate: both pilots through 124 µs at 8 and 10 ns; both through
  44 µs at 4 ns. At 8 vs 4 ns require relative L2 <1% on midplane density,
  temperature and potential across the first 44 µs. This checks startup, not
  long-time convergence. The 16 ns probe already failed on both shapes.
* Save the full available traces. Report nominal frame IDs 400–499 and the
  last 100 common frames ending at the last available kinetic frame (IDs
  659, 534, 999, 972, 607, 558 respectively). Keep native times and revision
  changes. Report fluid IDs 901–1000 separately: **none** of these six
  kinetic archives reaches frame 1000. No extrapolation. Report unavailable
  windows explicitly on failure.
* Primary outputs: midplane nₑ, Tₑ, Tᵢ, turbulent E×B flux, signed Qₑ and Qᵢ.
  Compare absolute-error sums divided by absolute-reference sums on the 34
  interior radii. Keep signed separatrix values at x=12 and sampling flags.
  Separate binormal fluctuation RMS from changes in the binormal mean: even
  an axisymmetric transient can have nonzero time-window covariance. No
  transport recovery claim from profiles or stability alone.

Both pilots passed the **startup** gate. The 8 vs 4 ns relative L2 over
0–44 µs uses archived float32 midplane samples (both species pooled; φ
includes both neighboring planes). The budget and fluctuation columns use
float64 whole-grid diagnostics at 8 ns. Density RMS subtracts each ring's
own instantaneous mean, in units of 2 × 10¹⁹ m⁻³.

| Pilot | n | T | φ | Max energy defect to 124 µs | Density RMS at 124 µs |
|---|---:|---:|---:|---:|---:|
| 00194 | 5.49e−7 | 8.37e−7 | 1.99e−5 | 2.58e−7 | 1.19e−14 |
| 00222 | 7.81e−7 | 1.02e−6 | 2.70e−4 | 3.07e−7 | 3.86e−15 |

**Early turbulence missing.** At the matching native frame 62, Gkeyll's
binormal RMS is 0.167 and 0.119, respectively. The fluid solver starts with
parallel moment variations of order 10⁻¹⁵; density and pressure are exactly
uniform in y at frame zero. No finite seed added. The original discontinuous
plane solve lost positive parallel electron temperature at 9.384 and 9.154 µs
(4 and 2 ns) on 00194. The revised 16 ns probe failed at 0.848 and 0.224 µs
on the two shapes. Failure times denote the start of the failing RK step.

The initial discontinuous plane solve and zero-heat probes remain diagnostics.
Later changes are separate experiments, not replacements of this baseline.
