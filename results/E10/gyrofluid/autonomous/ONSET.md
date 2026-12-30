# The first resolved Gkeyll disturbance sits at the inner boundary

**12/12 cases:** the first two radial cells contain **99.78–99.98%** of
the binormal electron-density fluctuation power when the whole-domain RMS
first exceeds 10⁻⁴ of reference density. These cells span only 6.7 mm at the
inner edge of the domain, 33–40 mm **inside** the separatrix. The first
open strip reaches 1% RMS **28–62 µs after** the inner strip.

This is the earliest clear discrepancy to investigate in the
[four-moment comparison](PRIMARY.md). It appears well before that solver
loses positive temperature. Matching the turbulence in the outer plasma
may first require understanding what excites this short-wavelength signal.

![Radial onset in six matched 1 MW simulations](early.png)

Cyan markers show the first sampled 1% crossings in two **strips**, not
individual cells. Each pixel is an instantaneous RMS over y and z at one
radius after removing each ring's y mean. The color scale extends below
0.001% in its darkest color. The horizontal axis uses nominal 2 µs frame
spacing; [native times](timing.csv) differ slightly.

| 1 MW run | κ | δ | Early mode k | Power in k | Inner / shoulder / open at 1% (µs) |
|---|---:|---:|---:|---:|---:|
| 00046 | 1.2 | −0.15 | 11 | 62.0% | 10 / 34 / 38 |
| 00050 | 1.2 | +0.15 | 11 | 64.3% | 10 / 38 / 42 |
| 00194 | 1.7 | −0.60 | 11 | 73.2% | 12 / 46 / 52 |
| 00222 | 1.7 | +0.60 | 7 | 85.2% | 16 / 66 / 74 |
| 00226 | 1.8 | −0.60 | 11 | 71.6% | 12 / 52 / 60 |
| 00254 | 1.8 | +0.60 | 7 | 95.0% | 16 / 70 / 78 |

**Power control.** At κ = 1.7, the negative-triangularity shape selects
k = 11 at all four powers (0.1, 0.5, 1, 5 MW); the positive shape selects
k = 7 at all four. Inner-to-open lags are 44/46/40/38 µs vs 56/54/58/56 µs.
At κ = 1.2, |δ| = 0.15 both signs give k = 11. The sector covers 120°:
these are absolute toroidal numbers 33 and 21, only **2.18 and 3.43 y
cells per wavelength**. The first is one Fourier bin below Nyquist.
Neither mode is established as a physical instability or a numerical
artifact. A y-resolution and boundary/source intervention would distinguish
alternatives better than another fit to late-time transport.

## Checks and limitations

* [Specified after the two pilots](ONSET-PLAN.md), before the other four
  spatial spectra and six power controls. Twelve simulations but only six
  geometries. Prior validation use; not a blind test. E0 cell means from
  [Hoffmann et al.](https://doi.org/10.5281/zenodo.20146930); no neural
  predictions, intervention or additional kinetic simulation.
* For every x,z and frame subtract the instantaneous mean of the 24 y cells.
  Sum nonzero one-sided Fourier power (Nyquist counted once). Scale density
  by 2 × 10¹⁹ m⁻³. Equal cell weights; using J for the power fractions leaves
  **99.75–99.98%** in the inner pair. The first cell alone is a majority in
  11/12; the pair is a majority in all 12.
* At the same frames, inner-pair shares are 98.42–99.86% for ion density and
  85.77–96.92% for potential. All three diagnostics select the same k in
  every case. The largest potential variance is always in the second cell.
  The species densities and φ are coupled, not independent confirmations.
* Move the domain threshold from 10⁻⁴ to 10⁻⁵ or 10⁻³: exact same dominant
  k for every run. Minimum two-cell shares 99.78% and 99.36%, respectively.
  The four 1 MW validation cases pass the same inner-pair and time-ordering
  checks as the exploratory pilots. Inner x=0–1 precedes shoulder x=8–11
  precedes open x=12–15 in all 12. RMS normalization uses reference density,
  **not** local density. Different growth rates can produce ordered threshold
  crossings without any radial propagation.
* The source and absorbing boundary are close together. These observations
  do not identify which causes the signal, whether it seeds later turbulence
  or what portion of the fluid discrepancy it explains. The first 2 µs
  sampling interval already hides substep evolution.

[Crossings and fractions](crossing.csv) · [times](timing.csv) ·
[reduction](../../../../e1/gyrofluid/onset.py) · [plot](early.py).
Two reductions were byte-identical. Direct sine/cosine sums on E0 core
densities independently reproduced all 60 field/threshold rows and all
strip times. Reproduce with `python -m gyrofluid.onset PRIVATE OUT`, then
`python early.py OUT early.png`. No raw fields in the report.
