# Native Gkeyll startup: the seed changes the clock, the grid changes the peak

**Reducing the numerical seed did not remove rapid amplification.** In the
positive-triangularity run, mode 7 grew **33.1×** over the 12–14 µs interval
with the original geometry stencil and **32.3×** with the centred stencil.
Yet at 14 µs the original mode amplitude was **141,000×** larger. A late
threshold crossing need not mean slow growth.

**The early wavelength was not robust to resolution.** Doubling the number
of binormal cells changed the leading onset mode from 11 to 22 in negative
triangularity and from 7 to 22 in positive triangularity. By 16 µs the two
grids agreed on the leading mode in each shape, but not the amplitude. Both
runs with a modified radial potential boundary became nonphysical and aborted.

[![Native density growth and spectra at onset](startup.png)](startup.png)

## What the two original runs reproduced

Eight single-rank, full-f 3x2v Gkeyll cold starts. Two **training** shapes:
00194 (NT, δ = −0.60) and 00222 (PT, δ = +0.60), both κ = 1.7. Same
120° sector, Maxwellian initialization, [1 MW target per species](POWER.md)
and adaptive stepping. No imposed perturbation, restart, neural input or
measured feedback. Each intervention changes one aspect of the original;
none combines the centred stencil with the finer grid.

**Onset** here means the first regular output with whole-domain electron
density fluctuation RMS strictly above 10⁻⁴ of n₀ = 2 × 10¹⁹ m⁻³. Subtract
the instantaneous y mean from each x,z ring of DG cell means. Use equal
cell weights, sum one-sided Fourier power and count Nyquist once. Mode k
counts wavelengths in the sector. A peak's percentage is its share of
nonuniform power, not amplitude. The inner pair is x = 0,1, the first 6.7 mm
at the absorbing inner edge, not the separatrix.

| Shape | First frame | Archive / new time (µs) | Peak k | Archive / new peak power | New inner-pair power |
|---|---:|---:|---:|---:|---:|
| NT | 5 | 10.0010 / 10.0012 | 11 | 73.22% / 73.25% | 99.972% |
| PT | 7 | 14.0017 / 14.0016 | 7 | 85.21% / 85.16% | 99.807% |

Both complete original runs passed the [predeclared check](STARTUP-GPU.md):
the [archived peak](crossing.csv) at the first qualifying frame and more
than half the power in the inner pair. The RMS values at those frames
also matched the archive within 0.8%. This reproduces the startup pattern,
not the full MPI trajectory.

## Smaller seed versus slower growth

The `seam` arm replaces the one-sided geometry derivative at both ends of
periodic y with the interior centred stencil on the analytic chart. The
first accepted step had **916×** less electron fluctuation RMS in NT and
**740×** less in PT, consistent with the [independent CPU test](FIRST.md).
The first signal in the original runs favors [k = 11 on both shapes](BIAS.md).

| Shape | Stencil | First RMS > 10⁻⁴ / > 1% (µs) | Peak at onset | RMS at 16 µs | Peak at 16 µs |
|---|---|---:|---:|---:|---:|
| NT | original | 10 / 12 | 11 | 1.33% | 3 |
| NT | centred | 14 / 16 | 11 | 2.02% | 11 |
| PT | original | 14 / 16 | 7 | 3.02% | 7 |
| PT | centred | neither reached | — | 4.23 × 10⁻⁷ of n₀ | 7 |

Times here and below are nominal frame times. Actual output overshoots
were at most 3.08 ns. The 4 µs shift in NT is two saved frames, not a
sub-frame estimate. In centred PT, mode 7 accounted for **91.7%** of a
still tiny signal at the endpoint. Its amplitude grew **50.4×** in the last
interval. No threshold crossing by 16 µs does not imply stability.

**Post hoc timing check.** Fix k to the archived peak. Compare the same
numbered intervals ending at or just before the original onset. Within
each run the gain is √[Pₖ(end)/Pₖ(start)], where Pₖ is the mode's
contribution to mean square. The last column instead compares the two
amplitudes at the same end frame.

| Shape, k | Interval (µs) | Original gain | Centred gain | Original / centred amplitude at end |
|---|---:|---:|---:|---:|
| NT, 11 | 6–8 | 41.9× | 41.4× | 93,595× |
| NT, 11 | 8–10 | 147.9× | 163.9× | 84,459× |
| PT, 7 | 10–12 | 20.6× | 20.6× | 137,570× |
| PT, 7 | 12–14 | 33.1× | 32.3× | 140,970× |

The large separation was already present **before** these crossings.
Similar gains do not hold for every interval: at 12–14 µs NT mode 11
fell to 0.87× in the original but grew 566× in the centred run. These
are finite-time observations, not fitted eigenvalues. The stencil changes
geometry throughout the run, not just at initialization. The first-step
RMS ratio alone cannot explain the entire later amplitude ratio.
[All 14 intervals](startup/gains.csv) · [calculation](gains.py).

## Twice the binormal resolution

The `y48` arm retains the original stencil and doubles 24 → 48 y cells
at fixed physical extent. It leaves the radial, parallel and velocity
grids unchanged. Both refined runs first favored k = 23 after one step,
then k = 22 at onset. At onset the inner pair still held **99.88%** (NT)
and **99.85%** (PT) of the power.

| Shape | Onset, 24 → 48 cells (µs) | Peak k, 24 → 48 | Share in fine peak | Predeclared classification | First 1% on fine grid (µs) |
|---|---:|---:|---:|---|---:|
| NT | 10 → 10 | 11 → 22 | 17.4% | doubled k | 12 |
| PT | 14 → 12 | 7 → 22 | 18.6% | other, neither 7 nor 14 | 14 |

NT keeps **2.18 cells per wavelength**, not a fixed physical wavelength.
PT does not follow a simple doubling rule. Both fine peaks are broad:
k = 20 alone carries 13.5% and 16.5% respectively. At 14 µs k = 3 leads
on both refined grids. At 16 µs the peak agrees across resolutions within
each shape:

| Shape | k at 16 µs | Peak share, 24 / 48 | RMS / n₀, 24 / 48 | Fine / original RMS |
|---|---:|---:|---:|---:|
| NT | 3 | 28.4% / 36.6% | 1.33% / 0.718% | 0.54 |
| PT | 7 | 86.8% / 69.5% | 3.02% / 2.34% | 0.78 |

One matching peak at one time is not convergence. In particular, NT mode
7 is a close second on the coarse grid (23.4%).

[![How the refined spectrum changes over the eight frames](bands.png)](bands.png)

**Post hoc band split.** Modes k > 12 cannot be separately resolved by
24 binormal cell means. On the fine grid they contain **91.9% / 80.8%**
of NT / PT power at onset, versus **20.4% / 8.7%** at 16 µs. A falling
share is not necessarily damping: in PT the high-band RMS **increased**
from 0.00296 to 0.00692 of n₀ between those frames while the lower band
grew from 0.00144 to 0.0224. This split is neither a downsampled solution
nor a measurement of nonlinear energy transfer. It describes cell means,
not the subcell DG slopes. [Band data](startup/bands.csv) · [plot](bands.py).

## The modified radial boundary failed on both shapes

`wall` replaces the inner grounded potential with a zero normal derivative,
retaining absorption, the outer ground and the limiter. Both runs first
crossed 10⁻⁴ with peak k = 12, the 24-cell Nyquist mode. **Neither run
qualifies** for a physical onset comparison.

| Shape | First sampled invalid state | Violations across 13,824 cells | Max abs. φ then | Abort time | Accepted steps |
|---|---:|---|---:|---:|---:|
| NT | 6 µs | 1 ion density, 15 electron parallel temperatures | 4,197 V | 6.33523 µs | 14,356 |
| PT | 8 µs | 7 ion densities, 1 ion parallel temperature | 2,157 V | 9.10749 µs | 19,044 |

Both hit the native safety stop: 20 consecutive steps below 0.001 of the
first accepted timestep. Final steps were 4.68 and 4.18 ps. The executables
returned zero but lacked the frame-8 completion marker. **Not a rental
timeout.** The panel is recorded as failed, with six complete trajectories
and both partials retained. Forced abort writes are not regular samples.

The [supplemental physical screen](startup/validity.csv) follows
[E0](../../../../e0/moment9.py): count nonpositive density first; for positive
density require M₀M₂∥ > M₁² and M₂⊥ > 0. No failing cell in the 78 scheduled
packets of the six completed runs. No clipping, masking or interpolation.
This screen cannot certify positivity between outputs or throughout velocity
space.

## Implication for the reduced equations

The [fluid response tests](TARGET.md) lost amplitude by 14 µs even after
raising the heating target and refining y. The kinetic controls show why
copying the seam disturbance is not a sufficient remedy: the centred
kinetic runs still amplify the archived modes rapidly from far smaller
amplitudes. Conversely, fitting a closure to produce k = 11 or 7 at
coarse-grid onset risks fitting a resolution effect. Compare growth at
matched physical k across grids, not only time to a fixed threshold.
The fluid probes used imposed perturbations, so their gains are not
matched kinetic eigenvalues. This test neither identifies the instability
drive nor validates transport over 2 ms.

## Evidence and reproduction

* [Physical plan](KINETIC-PLAN.md) · [decision rules](STARTUP-GPU.md) ·
  [source](../../../../e1/gyrofluid/kinetic). Gkeyll `75c25360e3de`, build
  `a34ac6a`, deployment `20938dc`. One H100 per run. Maximum normalized
  initial discrepancy over the nine fields 1.33 × 10⁻⁷, below 5 × 10⁻⁵;
  compare ring means at 48 cells. Original and centred initial DG diagnostics
  differed by at most 1.45 × 10⁻¹³ in scaled units. One realization per arm;
  no ensemble uncertainty estimate.
* [Runs](startup/runs.csv) · [first crossings](startup/crossing.csv) ·
  [onset decisions](startup/onset.csv) · [time traces](startup/trace.csv) ·
  [all modes](startup/spectrum.csv). Tags 0 and 1–8 denote regular frames;
  10001, 10010, 10050, 10100 denote accepted-step probes. Adding probes
  did not change any threshold crossing. Blank entries mean unsupported,
  unobserved or undefined, not zero.
* Private logical panel `gyrofluid-native-01/panel`. Verified all 108
  objects off-host, including 95 diagnostic packets. Two reductions were
  byte-identical. Direct sine and cosine sums independently checked all
  4,356 power bins, and raw DG moments reproduced all physical flags.
  Direct net charges €145.13 for the GPU panel including its watchdog,
  €147.33 including the earlier CPU laboratory, excluding object storage,
  transfers and tax. Both workers and both watchdogs were deleted.
* With the private verified packet tree, run
  `python -m gyrofluid.kinetic.readout PRIVATE PACKETS REPORT_SHA OUT`
  and `python -m gyrofluid.kinetic.validity PACKETS REPORT_SHA CHECKS`.
  Use the digest from the independent receipt. Combine the two sets of
  CSVs in `startup/`. From this folder, run `python gains.py`,
  `python bands.py` and `python startup_plot.py` to regenerate the derived
  tables and figures from aggregates alone.

Reference: Antoine C. D. Hoffmann and the Gkeyll dataset team,
[dataset](https://doi.org/10.5281/zenodo.20146930) and
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
