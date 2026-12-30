# The seam favors mode 11 on both shapes. That alone cannot explain mode 7.

In the new **single-rank Gkeyll cold starts**, the first density
disturbance has almost the same normalized spectrum for both shapes and
species. An equal and opposite perturbation on the two cells touching
the periodic seam predicts every mode's share to within **0.0052 percentage
points**. Its largest bin is k=11. That fact alone is weak evidence
for a preferred instability wavelength.

In the **archived runs**, by the time the whole-domain electron RMS first
exceeds 10⁻⁴ of reference density, the spectrum is much narrower and
the two shapes disagree. Negative triangularity (NT) favors 11. Positive
triangularity (PT) strongly favors 7, despite 7 starting at a disadvantage
in the CPU controls.

![One-sided power fractions for the two training pilots](bias.png)

| Measurement | Shape | Species | Share k=7 | Share k=11 | Largest / next largest |
|---|---|---|---:|---:|---:|
| Adjacent dipole prediction | either | either | 10.49% | 16.38% | 1.05× |
| CPU first update (~5 ns) | both | both | 10.49% | 16.38–16.39% | 1.05× |
| Archive 10.001 µs | NT | electrons | 0.75% | 73.22% | 4.79× |
| Archive 10.001 µs | NT | ions | 1.44% | 70.45% | 3.88× |
| Archive 14.002 µs | PT | electrons | 85.21% | 4.98% | 8.84× |
| Archive 14.002 µs | PT | ions | 93.07% | 1.63% | 19.23× |

Both simulations use the 1 MW label, κ=1.7, δ=−0.6 (00194) or +0.6
(00222). Each archive row uses the same frame as the electron threshold
for that shape. Fractions use all 36 × 24 × 16 cells, after subtracting
the instantaneous mean on each binormal ring. Equal cell weights.

## Why k=11?

If the last and first cells carry +d and −d, the Fourier amplitude is
proportional to the difference of two unit phases. Squaring gives a
factor of 4 sin²(πk/24). The one-sided spectrum adds the two conjugate
bins, **except at Nyquist**. So k=11 gets more power than k=12, even
though each individual complex coefficient is smaller than the Nyquist
coefficient. The normalized spectrum is independent of d, even if d
varies with radius, poloidal position, species or shape.
[Formula and comparison definition](STARTUP-GPU.md#check-the-initial-spectral-bias-separately).

The [stencil experiment](FIRST.md) identifies how the first signal
arises. This calculation identifies a spectral preference already
present in that signal. Preserving that spectrum and simply multiplying
its amplitude cannot produce either archived spectrum. The remaining
possibilities include selective amplification, damping, a different
seed on the archived execution path, or continued forcing. **These
are separate runs**, not a measurement of gain over time. In particular
this does not establish that the k=11 instability is numerical. The
[matched kinetic comparison](KINETIC-PLAN.md) is still needed.

## Checks

Two reductions matched byte for byte. Direct sine and cosine sums on
raw CPU DG cell-mean coefficients and a separate archive export reproduced
the 96 shares to within 1.6 × 10⁻⁷ and 9 × 10⁻¹⁵ in fractional units,
respectively. The first-step signals are small enough that scaling
before or after centring affects the last digits. For the archive,
allow each float32 density value a rounding error of half the larger
adjacent spacing. If the total RMS uncertainty is ε, then the RMS in
any projected mode and the total nonuniform RMS can each differ by at
most ε. Bound their ratio before squaring. Even the widest bound on
these four dominant shares spans less than 0.18 percentage points.
This covers final storage rounding only, not solver or sampling error.

[All bins and rounding bounds](bias.csv) · [analysis](../../../../e1/gyrofluid/kinetic/bias.py)
· [plot](bias_plot.py) · [archived crossings](crossing.csv).
Reference: [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff)
· [dataset](https://doi.org/10.5281/zenodo.20146930).
