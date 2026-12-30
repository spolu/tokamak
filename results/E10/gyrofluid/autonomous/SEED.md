# The earliest density signal is aligned with the periodic y seam

**12/12 for electrons and 12/12 for ions.** In the first saved Gkeyll
frame after initialization (~2 µs), the adjacent pair straddling the
periodic seam has more density fluctuation power than any other pair.
The same is true at ~4 µs. At 2 µs the two cells hold **73–86%** of
electron and **78–88%** of ion power across all radii. Two out of 24
would hold 8.3% if the power were uniform.

![Seam fraction versus amplitude](seam.png)

The **amplitude is tiny**: at 2 µs the whole-domain electron RMS is
1.90–2.58 × 10⁻⁸ of reference density. Individual cell differences can
be a single float32 rounding step. These are stored cell means, not
evidence for the same percentages in the full-precision distribution.
Uniform values would round identically; rounding can still change
the shape and apparent relative power of a small nonuniform signal.
Potential has a weaker preference. The seam leads in only 7/12 at
2 µs and 1/12 at 4 µs, and in neither frame in the inner pair alone.

| Frame ~2 µs | Median fraction at seam | Median in seam dipole | Inner strip: seam fraction, median | Inner strip: rank 1 |
|---|---:|---:|---:|---:|
| nₑ | 83.1% | 56.7% | 87.3% | 12/12 |
| nᵢ | 85.6% | 62.1% | 85.1% | 12/12 |
| φ | 33.5% | 8.8% | 30.0% | 0/12 |

This finding and the [later localization at the inner boundary](ONSET.md)
have **different clocks and axes**. The first is a position in the
periodic direction near the precision limit. The second is a position in
radius when the domain RMS exceeds 10⁻⁴. By 10 µs the seam leads for nₑ
in only 4/12. The data are compatible with a small deterministic numerical
seed followed by amplification and advection. They do not prove the
mechanism of amplification, that modes 7 and 11 are artifacts, or that
the seam causes the later turbulence.

## Test

For each instantaneous field subtract each (x,z) ring's y mean. Rank the
fixed seam among all 24 circular adjacent pairs by summed squared deviation.
The dipole statistic uses half the summed squared difference of the two
seam cells divided by total fluctuation power. Inner-strip statistics use
only x=0,1 in numerator and denominator. Equal cell weights; real E0 times,
all 12 runs, no selected phase. Six geometries, not 12 independent shapes.

[Predeclared location and geometry-stencil intervention](SEED-PLAN.md) ·
[all 360 rows](seam.csv) · [reduction](../../../../e1/gyrofluid/seed.py) ·
[plot](seam_plot.py). A second calculation on the core exports reproduced
all 360 ranks, fractions and amplitudes (long-double mean subtraction).
The associated [source audit](POWER.md) concerns
the magnitude of the axisymmetric drive, not a direct binormal forcing.
Reference: [Hoffmann et al., Gkeyll TCV scan](https://doi.org/10.5281/zenodo.20146930).
