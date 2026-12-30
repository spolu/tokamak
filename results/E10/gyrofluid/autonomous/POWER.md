# Correction: the deck and fluid heating targets differ by a factor of six

**The first three autonomous variants did not match the deck's input
power convention.** The fluid used the paper's total-power interpretation:
1 MW divided between the species and multiplied by the 1/3 simulated
toroidal fraction, or 0.1667 MW per species. The published scan command
sets the core **target** in this sector to **1 MW per species**. Both
pilot archives independently support the latter. Neither target is the
actual energy deposited.

## Evidence

* The [input deck](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c)
  computes a sector-scaled **default** (lines 138–151), then overwrites it
  with the command-line `energy_srcCORE` (265–266) and sets both
  `total_kin_energy` entries to that value (316, 436). The parameter table
  labels both 00194 and 00222 as 1000000.0. No second division by six.
  The adaptive source [adds lost kinetic power before computing source
  temperature](https://github.com/gkeyllorg/gkeyll/blob/75c25360e3deae1c3209b9c8ba1b8a197560d170/gyrokinetic/apps/gk_species_source.c#L314-L348).
* Check the target against recorded diagnostic streams, **not** a fit
  to profiles. Take 1.5 × core particle rate × core source temperature
  (joules) minus the inner boundary Hamiltonian loss rate (φ=0 at the
  wall). This is an approximate recovery because adaptive feedback and
  recorded losses need not be simultaneous. No temperature limit active:
  observed source range 705–1,206 eV, limits 10–5,000 eV.
* All 799 samples per stream on the latest branch at 0 < t < 16 µs.
  All 3,196 estimates lie in 0.9989–1.0011 MW. No future measurements
  enter any integrator. Inputs are the two training pilots only.

| Run | Species | Recovered target, median MW | Nominal gross incl. return, mean MW | Measured source H minus inner H loss, mean MW |
|---|---|---:|---:|---:|
| 00194 | electrons | 1.00012 | 1.907 | 0.410 |
| 00194 | ions | 1.00003 | 2.011 | 0.436 |
| 00222 | electrons | 1.00010 | 1.778 | 0.455 |
| 00222 | ions | 1.00002 | 2.044 | 0.471 |

The last column is **not** a measurement of net core kinetic power:
it includes both sources and electrostatic energy, and excludes outer
wall and sheath losses. Projecting a Maxwellian onto a finite velocity
grid need not realize the requested energy. Do not infer a 6× change
in realized heating or blame the missed instability on this mismatch.

## Consequences

Keep [primary](PRIMARY.md), shared-work, sheath and [original response
controls](DRIVE-PLAN.md) at the settings actually used. Do not call them
power-matched. The external labels and previous data-trained predictors
do not change. Test the deck target separately on the same initial states,
with the same numerical probes and no measured forcing.

[Archive audit](power-audit.csv) · [code](../../../../e1/gyrofluid/seed.py).
Reproduce both tables: `python -m gyrofluid.seed PRIVATE MONITORS DEST`,
with the marker-verified E0 `extended/series` NPZs for each pilot at
`MONITORS/SID/`. The two reductions agreed byte for byte.
[Dataset](https://doi.org/10.5281/zenodo.20146930) ·
[Hoffmann et al., §§III and Appendix A](https://doi.org/10.1088/1741-4326/ae4eff).
