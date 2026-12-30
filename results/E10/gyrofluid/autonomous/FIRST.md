# Native Gkeyll: changing the geometry stencil removes most of the initial seed

**After one update, over 99.999% of the density fluctuation power lies in
the two cells touching the periodic y seam.** This holds for both species
in both training geometries. Using the interior centred derivative at
the seam instead reduces electron RMS by 740–917× and ion RMS by roughly
20,000–29,000×. No imposed noise. This identifies a numerical source of
the **first perturbation**, not the origin of the instability amplifying it.

![Whole-domain mean-density perturbation at the first update](first.png)

## Paired intervention

Four cold starts from the original Maxwellian, Gkeyll revision
`75c25360e3de`, full 3x2v, 36 × 24 × 16 × 12 × 8 cells, single CPU rank,
double precision. The code normally uses one-sided differences for
the y derivative of the geometry at the ends of the sector. We changed
only those endpoints in the map and metric calculation. The centred
version evaluates the analytic chart beyond each end. Same executable,
different libraries; no change to DG fluxes, boundaries on the distribution,
sources, or time-step selection. Both use the deck's 1 MW target per species.

Within each pair, **all eight DG coefficients of all nine initial
diagnostics match exactly**. The largest initial cell-mean RMS discrepancy
from the archived macroscopic start was 1.33 × 10⁻⁷ or less in the
[specified units](KINETIC-PLAN.md), below the 5 × 10⁻⁵ limit. First accepted
steps agree to floating-point precision: 5.03991 ns for 00194 (NT) and
4.75050 ns for 00222 (PT). Both have κ = 1.7 and |δ| = 0.6.

| Shape | Field | Original RMS / n₀ | Centred RMS / n₀ | Original seam power | Centred seam power |
|---|---|---:|---:|---:|---:|
| NT | nₑ | 2.20 × 10⁻¹¹ | 2.40 × 10⁻¹⁴ | 99.99963% | 7.75% |
| NT | nᵢ | 1.86 × 10⁻¹¹ | 6.37 × 10⁻¹⁶ | 99.99980% | 7.86% |
| PT | nₑ | 1.70 × 10⁻¹¹ | 2.29 × 10⁻¹⁴ | 99.99926% | 8.50% |
| PT | nᵢ | 1.15 × 10⁻¹¹ | 5.72 × 10⁻¹⁶ | 99.99974% | 8.23% |

Subtract the instantaneous y mean on every x,z ring, then take RMS over
all cells. n₀ = 2 × 10¹⁹ m⁻³. The seam is y = 23,0; uniform power would
put 8.33% there. All four pass the [predeclared test](KINETIC-PLAN.md):
more than 50% of original power at the seam and more than a tenfold
reduction in RMS. The ion residuals approach roundoff. Removing the mean
**before** scaling the raw DG coefficients gives reductions of 917× / 740×
for electrons and 29,365× / 20,475× for ions (NT / PT). Do not interpret
the last digits of these large factors.

The y slope coefficient also changes: the original seam pair contains
91.67% of nonuniform density-slope power in all four cases. Centring cuts
slope RMS by 1,555× / 1,278× for electrons and about 47,690× / 34,793×
for ions. The potential response is less local: the seam holds 31.4% /
27.1% of the original cell-mean fluctuation power; domain RMS falls
115× / 28×. These are coupled diagnostics, not independent trials.

## The signed magnetic-drift prediction missed one case

The [no-fit prediction](SEED-SIGN.md) uses initial moments and geometry
to predict the signed last-minus-first cell contrast of the density rate.
We compared the difference between original and centred runs over all
576 x,z sites, without adjusting scale or sign. The scale below is the
projection of the observed contrast onto the prediction divided by the
prediction's squared norm.

| Shape | Species | Cosine | Scale | Relative L2 error |
|---|---|---:|---:|---:|
| NT | electrons | .921 | .977 | .413 |
| NT | ions | .929 | 1.029 | .410 |
| PT | electrons | .937 | 1.106 | .425 |
| PT | ions | **.814** | .813 | .610 |

**The joint prediction failed:** all four scales were in [0.5, 2], but
PT ions missed the required cosine >0.9. The stencil intervention has
strong support. The proposed magnetic-drift term alone does not fully
account for its spatial effect.

## Limit

This is a single-rank first-step result. The [archived runs](SEED.md)
first sample at ~2 µs and use a different execution path. These controls
do not establish that the seam determines mode 7 or 11, onset time,
late transport, or whether the underlying instability is physical. The
next test must first reproduce the archived mode selection with the
original stencil, then compare growth after centring.

[All means and slopes](first.csv) · [contrasts](dipole.csv) ·
[stencil change](../../../../e1/gyrofluid/kinetic/variant.py) ·
[measurement](../../../../e1/gyrofluid/kinetic/measure.py) · [plot](first_plot.py).
Job `kincpu01`, revision `9efa14b`. Both reductions of the verified
archive matched byte for byte. [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff)
· [dataset](https://doi.org/10.5281/zenodo.20146930).
