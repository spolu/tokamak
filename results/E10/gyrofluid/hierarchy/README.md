# E10 · Four to twelve moments: where did the instability go?

**All four models damped the modes that Gkeyll amplified.** Over one
≈2 µs interval, Gkeyll amplified the measured electron-density mode by
**148×** at negative triangularity (NT) and **33×** at positive
triangularity (PT). The reduced models retained only **2.9–4.2%** and
**9.2–10.2%** of their respective initial amplitudes. Even the measured
initial perturbation did not rescue growth.

**The first large error precedes the first time step.** All four orders
use the same spatial charge representation. An offline calculation on
native snapshots cut the error in the relevant potential gradient from
**99% to 6%** (NT) and **68% to 11%** (PT) by changing the spatial solve
and supplying charge variation inside the cells. This is a field test,
not restored instability. It points to a different experiment from adding
another velocity order. [Spatial comparison](#charge-inside-a-cell).

**[The prediction held at twice the resolution](SPATIAL.md).** At k22,
in-plane charge structure reduced the gradient errors from 98% to 8% NT
and 96% to 7% PT. A later, longer wave required parallel structure too.
[See all eight snapshots](spatial.png).

[![Measured and modelled density gains](growth.png)](growth.png)

[Plan](PLAN.md) · [admission](ADMISSION.md) · [equations](METHOD.md) ·
[correction](WORK.md) · [all endpoint scores](comparison.csv) ·
[native projection](PROJECTION.md) · [neural-history test](RESIDUAL.md)

## What ran

Two previously inspected **training** simulations by Hoffmann et al.:
00194 and 00222, κ = 1.7, δ = −0.60 and +0.60. Original 36 × 24 × 16
grid, 120° sector. Target **1 MW per species**. Net fluid core deposition
was 1 MW per species in every recorded interval, not necessarily equal
to kinetic deposition. No network, artificial seed, resets, clipping or
measured feedback. All variants solve for φ from charge.

| Per species | 3D fields including φ | What evolves |
|---:|---:|---|
| 4 | 9 | density, parallel momentum, total kinetic energy, perpendicular pressure |
| 6 | 13 | plus both third moments, hence dynamic heat fluxes |
| 9 | 19 | plus all three fourth moments |
| 12 | 25 | plus all three fifth moments |

These are nested **3D** systems. Only moments through degree three were
measured at initialization. The higher orders start with zero unmeasured
Hermite–Laguerre averages, not zero raw moments. Going from four to six
also replaces an instantaneous gradient heat model.

* **48/48 admitted trials completed** and passed the sampled checks:
  two shapes × three starts × four orders × two time steps. Separate
  250- and 500-step integrations per output. No density or temperature
  failure at any Runge–Kutta stage. No violation of the [necessary Gram checks](ADMISSION.md)
  at saved outputs, including the implied fourth moments at order six.
  This does not certify realizability between samples or positivity of a distribution.
* **16/64 intended trials rejected** before launch. Both 200 µs origins
  had nonpositive ion density (3 and 5 cells), with 86 and 204 cells
  failing any density or temperature check. No candidate can satisfy the
  planned developed-state criterion. We kept these [rejections](first/runs.csv)
  and added a separate interval at 16 µs. It cannot measure developed transport.
* Review found a [mixed fourth-moment omission](WORK.md) in the numerical
  pressure split. We kept the first results and ran **24/24 changed trials**
  to completion. The correction changed the 16 nonzero-start gains by at
  most **2.85 × 10⁻⁷ in relative terms**. [Paired effect](work_change.csv).
  Results below use original 4/6 and corrected 9/12. The second table
  repeats eight ineligible rows for alignment, not eight new rejections.

## Cold starts and measured perturbations

**Cold, 0–16 µs.** The largest saved whole-domain RMS of electron density
about each instantaneous y mean was **8.49 × 10⁻¹⁶ n₀ or less** across
both releases. No model crossed 10⁻⁴ or 1%. At frame 8 Gkeyll reached
1.33% NT and 3.02% PT. These essentially symmetric cold states cannot
separate a missing seed from missing amplification. Peaks in roundoff
are not interpretable. [Native seed and grid tests](../autonomous/STARTUP.md).

**Growth, from actual perturbed states.** Use the last archived state
before the 10⁻⁴ crossing. Impose its measured moments **once**, not the
potential. The reconstructed potential already has relative fluctuation
errors **7.56 NT / 2.27 PT** at the origin. Interpret the following as a
test of the *whole reduction*, not of velocity order alone. Gain is the
ratio of endpoint to starting RMS in the fixed electron mode, not a rate.
One-sided spectrum, equal weights over x,z. Exact native elapsed times.
Each pair below shows ≈8 ns / ≈4 ns steps.

| Geometry | Gkeyll | 4 | 6 | 9 | 12 |
|---|---:|---:|---:|---:|---:|
| NT, k11, 8→10 µs | 147.54 | .04137 / .04129 | .02925 / .02920 | .03741 / .03733 | .03198 / .03192 |
| PT, k7, 12→14 µs | 33.13 | .10176 / .10112 | .09260 / .09233 | .10022 / .09985 | .09448 / .09421 |

All higher orders lost to four on absolute log gain error in both
geometries at both steps. **Even persistence (gain 1) beat every model**
on that metric. The gains changed by ≤0.64% with time step. This is
not spatial convergence. Across attempts, median relative fluctuation
L2 over the nine shared fields was .9997–1.0011, close to predicting
zero fluctuations. Median error divided by persistence error was
1.007 NT and .977–.978 PT. For the four **central** third moments
(heat fluxes, not raw thirds) the analogous ratios at orders ≥6 were
1.005–1.006 and .982–.983. No large improvement was hiding in heat flow.

**Early, 16→18 µs.** Now k11 decays in NT and k7 grows in PT. All four
models still over-damp both. At ≈4 ns steps:

| Shape | Quantity | Gkeyll | 4 | 6 | 9 | 12 |
|---|---|---:|---:|---:|---:|---:|
| NT | k11 gain | .419 | .0543 | .0606 | .0546 | .0615 |
| PT | k7 gain | 1.350 | .0695 | .0559 | .0653 | .0584 |
| NT | nine-field fluctuation L2 | — | .873 | .869 | .881 | .872 |
| PT | nine-field fluctuation L2 | — | 1.002 | .992 | 1.000 | .995 |
| NT | instantaneous Γ / 10¹⁵ m⁻²s⁻¹ | −.096 | −2.604 | −2.639 | −1.687 | −2.228 |
| PT | instantaneous Γ / 10¹⁵ m⁻²s⁻¹ | −2.365 | +.319 | −.143 | −.054 | −.097 |

Median fluctuation error relative to persistence did improve to .85–.87
NT and .71–.73 PT, and .83–.86 / .77–.80 on central heat fluxes. This
can reflect predicting decorrelation, not recovering the mode. Γ is the
weighted covariance of nₑ and radial E×B velocity at x12,z8 using the
same [midplane diagnostic](../../../../e1/freerun/radial.py) for both
sources. Single early snapshots; **not** a transport estimate.

## Charge inside a cell

At the same growth origins, use the [native replay](../autonomous/STARTUP.md)
with unrounded DG densities and potential. Compute the instantaneous
field from the ion minus electron density. Evaluate the **complex**
binormal derivative at k11 NT or k7 PT over all x,z, compared to the
true y-odd coefficient of the native potential. No time evolution or
fitted coefficient. Relative L2:

| Input and field operation | NT | PT |
|---|---:|---:|
| Original reduced polarization and centred derivative | .989 | .675 |
| Bilinear perpendicular solve, mean charge only | .980 | .518 |
| Same plus **measured y slope** of charge | .285 | .335 |
| Same plus **all three in-plane terms** x, y, xy | **.062** | **.109** |

Even granting the mean-only bilinear model an arbitrary complex scalar
per mode and snapshot, fitted against truth, its errors cannot go below
.856 NT and .469 PT. A rescaling or common phase shift cannot compensate
for the missing spatial structure. Errors with all in-plane terms at
16 µs are .110 NT and .097 PT. The **total** potential still has large
errors: this does not solve all scales. [Field scores](field.csv) ·
[gradient controls](load.csv) · [resolution prediction](FIELD-PLAN.md) ·
[resolution result](SPATIAL.md) · [derivative response](derivative.png).

## Does velocity information help anywhere?

**Yes, for some simultaneous moment estimates.** Separate 0.5 MW
training case 00193. Project full native hybrid DG snapshots. Predict
v∥⁵ fluctuations from measured lower moments by setting omitted polynomial
averages to zero. Relative L2, smaller is better:

| Species, frame | Four-field Maxwellian | Measured six | Measured nine |
|---|---:|---:|---:|
| Electron 25 | .528 | .186 | .182 |
| Electron 125 | .601 | .207 | .203 |
| Electron 550 | 1.113 | .386 | .397 |
| Ion 25 | .648 | .229 | .242 |

The third moments matter here. Adding the measured fourth moments does
not reliably improve v∥⁵, though it does improve electron v∥w² in all
three snapshots. This Maxwellian comparison is **not** the autonomous
four-moment gradient closure. We rejected both other ion snapshots
(60 and 48 bad cells) rather than deleting cells. [All 90 comparisons and
rejections](closure.csv) · [projection checks and limitations](PROJECTION.md).
In a separate [neural diagnostic](RESIDUAL.md), history improved
one-step forecasts but did not reliably recover the measured missing
perpendicular heat-flow term.

## Checks and reproducibility

* Across all 72 integrations, maximum sampled conservation defects
  relative to initial totals: particles 1.05 × 10⁻¹³, energy including
  polarization 1.10 × 10⁻⁵. Absolute numerical pressure redistribution
  reached **1.54%** of initial energy. The first release recorded net
  heating and absolute redistribution, not separate signed and boundary
  contributions. The corrected release adds those terms. Its source,
  loss and charge-work integrals reproduce the energy residual. No 2 ms,
  speedup, minimum moment count or converged turbulence claim.
* [First release](https://github.com/spolu/tokamak/commit/fab602735f21792a282945e71efda3345cea9740):
  [runs](first/runs.csv), [samples](first/samples.csv), [modes](first/modes.csv),
  [errors](first/errors.csv), [step check](first/refine.csv).
  [Corrected release](https://github.com/spolu/tokamak/commit/534f2b579163c93835547d9dd7941af87a9986f8):
  [runs](corrected/runs.csv), [samples](corrected/samples.csv), [modes](corrected/modes.csv),
  [errors](corrected/errors.csv), [step check](corrected/refine.csv).
  Empty ratios mean undefined or not applicable. Mode powers are in n₀².
  For each field subtract the y mean at each x,z separately before the
  fluctuation norm. Divide by the true endpoint fluctuation norm or by
  the error of persisting the measured origin. Aggregate by median across
  fields **after** division. Step errors use the finer result as denominator.
* [Code](../../../../e1/gyrofluid/ladder). From the repository root with
  the E1 environment, run `PYTHONPATH=e1:. python -m pytest e1/tests/test_ladder*.py`.
  [Inputs](../../../../e1/gyrofluid/ladder/cases.py) require verified
  training exports. [Scoring](../../../../e1/gyrofluid/ladder/score.py)
  requires the authorized private jobs and their receipts. Two runs of
  the reduction per release agreed byte-for-byte. Direct trigonometric
  projections verified 3,744 model/reference power pairs. A second field
  implementation agreed with every model's initial φ within 6 × 10⁻¹² V.
  To regenerate the public summary and plot, run
  `python detail.py . /tmp/hierarchy` and
  `python growth_plot.py /tmp/hierarchy/growth.png` here with a fresh target.

Data: Antoine C. D. Hoffmann, Manaure Francisquez, Tess N. Bernard,
Ammar Hakim, Gregory W. Hammett and the Gkeyll team.
[Dataset](https://doi.org/10.5281/zenodo.20146930) ·
[paper](https://doi.org/10.1088/1741-4326/ae4eff). Scientific,
non-commercial analysis of previously inspected cases, not a blind test.
