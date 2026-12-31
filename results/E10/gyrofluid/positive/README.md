# E10 · Four moments amplify the NT wave, but miss the refined pattern

[Plan](PLAN.md) · [equations and limiter](METHOD.md) · [compiler preflight](BUILD.md) ·
[reproduction](REPRODUCE.md) · [source](../../../../e1/gyrofluid/positive) ·
[previous comparison](../geometric/README.md)

**All 104 seeded integrations reached 2 µs, up from zero. Only 32
passed the physical screen.** Four moments with measured inner density
slopes passed the prescribed k11 amplitude test for negative triangularity
(NT) on both grids. These were the only two hits in 66 planned mode
comparisons. Neither was an unmodified native start.

The more informative result is the difference between **amplification**
and **the pattern being amplified**. On the original grid, four
moments put 70% of electron-density fluctuation power in the correct
mode, k11. On the finer grid the same k11 gained 189× versus 206× in
Gkeyll, but carried just **0.063% of Gkeyll’s density fluctuation
power**. The dominant kinetic wave was k22. The fluid peaked at k17.

## Matched trials

Two previously inspected training pilots: 00194 (NT), 00222 (positive
triangularity, PT), κ=1.7, |δ|=.60 and **1 MW per species**. These
are correlated tests of short-time growth, not new holdouts. We used
the actual elapsed time between native diagnostic packets, about
2 µs. The reduced model computed its own electric potential at every
stage. No neural or later kinetic data entered evolution.

We kept all starts, clocks, work splits and references from the
[geometric solver](../geometric/PLAN.md). Four moments evolve
density, parallel momentum, total kinetic energy and perpendicular
pressure per species. Six also evolve two raw thirds, initialized
at zero **central** heat flux. The new operator redistributes energy
after each Runge–Kutta proposal; in six moments it also contracts
incompatible heat fluxes. It never changes nodal density. See
[the method](METHOD.md) for all fallback constraints.

**Numerical survival passed**: all 20 equal-share measured-slope
integrations reached their target, and all eight cold controls passed.
The full roster comprised 120 dispositions, 112 integrations and
164,000 complete steps.

| Start / electric work | Completed | Physical passes |
|---|---:|---:|
| Native NT | 0 (8 rejected before stepping) | 0 |
| Native PT, both work splits | 24 | 0 |
| End projections, both splits | 30 | 0 |
| Flat background, six | 10 | 10 |
| Measured slopes, four | 10 | 4 |
| Measured slopes, six | 10 | 4 |
| Measured slopes, six, pressure split | 10 | 4 |
| Three-average rule, six | 10 | 10 |
| Cold, both orders | 8 | 8 |

- Native NT failed **initial Gauss positivity**. Native PT and end
  projections already had invalid traces in all 54 integrations.
  We did not change those initial screens.
- Of 50 initially clean seeded trials, 18 lost trace positivity.
  All 18 were PT with measured slopes. The first active trace flag
  always involved **ions at x0,z5**, in the inner growth layer, not
  the limiter at x12. In four moments a full-polynomial corner
  flag at x12 appeared earlier; that x,z extrapolation is inactive
  in the hybrid scheme. Full and active screens gave the same
  final pass counts. No corrected Gauss state failed.
- Cold density fluctuations stayed below 2.70 × 10⁻¹³ n₀, against
  2.97 × 10⁻⁹ to 1.83 × 10⁻⁸ n₀ in Gkeyll. No correction acted in
  those controls. Amplifying a supplied perturbation does not
  demonstrate spontaneous startup.

[Admission](admission.csv) · [runs](runs.csv) · [arms](arms.csv) ·
[first events](first.csv) · [survival](survival.csv) · [matched clocks](matched.csv)

## Only two amplitude hits

The measured-slope arm removes the zonal background of nonconstant
spatial coefficients, restoring the original radial density slopes
at x0–1. It retains cell means, nonzero binormal modes and charge,
not all original subcell structure. It is an initial-value contrast,
not a repair of the rejected native trajectory.

Gain is final / initial RMS of the chosen nonzero electron-density
cell-mean Fourier mode over x,z. Values below are coarse / fine
steps (about 2 / 1 ns). NT: frames 4→5. PT k7: 6→7. PT k22: 5→6.
The last column is the finer-step signed cosine of the model's
complex mode vector with the native endpoint, four / six.

| Shape | Ny | k | Gkeyll | Four | Six | Cosine |
|---|---:|---:|---:|---:|---:|---:|
| NT | 24 | 11 | 147.90 | **100.62 / 100.64** | 8.80 / 8.79 | .715 / .883 |
| NT | 48 | 11 | 206.20 | **189.28 / 188.99** | 16.25 / 16.25 | −.285 / −.194 |
| NT | 48 | 22 | 289.73 | 89.17 / 89.17 | 11.94 / 11.93 | .519 / .294 |
| PT† | 24 | 7 | 33.07 | 4.71 / 4.71 | 2.96 / 2.96 | .840 / .892 |
| PT† | 48 | 7 | 18.82 | 7.24 / 7.24 | 6.70 / 6.70 | .708 / .869 |
| PT† | 48 | 22 | 183.54 | 10.92 / 10.92 | 2.45 / 2.45 | .950 / .634 |

† Diagnostic only: invalid traces. Both time steps had to pass the
physical screen, land inside the [predeclared intervals](PLAN.md)
and agree within 10%. Six comparisons could not start, 39 other
pairs failed the physical screen, and 19 physical pairs missed
the gain band. All 60 completed pairs agreed within 1.12% on gain.
This checks time steps, not spatial convergence. The NT48 k11 and
k22 rows use the **same trajectory**.

![Amplitude and signed mode alignment](growth.png)

On the original NT grid four moments reduced the full fluctuation
relative L2 error from .993 (persistence) to .767. On the refined
grid they **increased** it from .997 to 1.120. Even within x0–1,
the signed projection of the predicted k11 vector onto the kinetic
one was +.487 on Ny24 and −.262 on Ny48. The refined mismatch is
not just contamination from the wall region.

[Every pair](paired_gains.csv) · [endpoint gains](gains.csv) ·
[per-field phase](phase.csv) · [regional projections](regions.csv) ·
[fields](fields.csv) · [plot code](growth.py)

## What changes with six moments?

At the finer time step the NT k11 gain is lower by factors **11.4
and 11.6** with six moments. The difference develops over time.
On Ny24 the gains at 0.5, 1, 1.5 and 2 µs were 2.22, 8.72,
34.88, 100.64 for four versus 1.56, 2.91, 5.17, 8.79 for six.
Six improved the Ny24 mode cosine and normalized spectrum while
badly missing amplitude. They did not recover refined k22.

The six-moment heat-flux cap never acted at **any x0–10 node**
across the entire panel. Nor did the pressure correction modify
that region. This rules out direct limiting of the growing waves
there, not indirect feedback through transport or potential.
Switching the penalty work split changed six-moment measured-slope
gains by at most 0.38%. We did not independently switch off the
heat-flux cap. This comparison cannot isolate a physical damping
term or determine a minimum velocity order.

[Time series](observations.csv) · [work pairs](work.csv) ·
[stage accounting](stages.csv) · [activity](activity.csv)

## Full spectrum and displacement

An [exploratory spectrum check](SPECTRUM-NOTE.md) separated large
gains from large contributions to total power. We included all
nonzero modes, counting Nyquist once. For example, on refined NT
the four-moment k7 ratio exceeded 6,500×, starting at only
7.42 × 10⁻⁸ n₀. It ended with 2.37% of fluid fluctuation power.
The k22 shares were 7.17% fluid and 17.41% kinetic. Neither the
largest gain nor the preselected k11 identifies the dominant wave.

![All nonzero modes, measured slopes](waves.png)

**Post hoc phase test.** At the reported endpoints we rolled the
model density fluctuation by each integer shift in y and compared
it to the unshifted kinetic endpoint. This tests shape, not amplitude.
We verified all 4,032 cosines by both Fourier summation and direct
real-space rolls. No alignment entered the solver or scores.

Every physically admissible NT run (20/20) had the same unique
best roll, **−2 cells**. Yet even after selecting the best roll
separately, **all 20 patterns were worse than the unchanged start**
on this cosine metric. The initial fluctuation already resembled the kinetic endpoint
but lacked the growth.

| NT grid | Unshifted fluid | Best integer shift | Unchanged start |
|---|---:|---:|---:|
| Ny24, 10 admissible | .644–.837 | .811–.902 | .929 |
| Ny48, 10 admissible | −.059–.034 | .556–.665 | .789 |

These are repeated observations from **two kinetic start/end pairs**.
The shift is not universal: all 12 flagged NT contrasts preferred zero,
and the 12 admissible PT runs preferred +7, −2 or +1. Two cells
span different physical distances on the two grids. Near Nyquist,
rolling by two cells is also close to one wavelength. For k11/24
and k22/48 it corresponds to a phase rotation of only −30° modulo
a turn. This does not measure a unique phase velocity. On refined NT
even arbitrary independent rotations per mode could raise four-moment
measured-slope cosine only to .733 at the finer step.

![Shifted cosine and unmodified persistence](shifts.png)

[Spectrum](spectrum.csv) · [totals](sectors.csv) ·
[all shifts](shifts.csv) · [bounds](alignment.csv) ·
[phase angles](target_phase.csv) · [wave plot](waves.py) · [shift plot](shifts.py)

## The slope rule helps early, not at the endpoint

Compare the six-moment measured-slope arm with a flat background
and the [three-average rule](../spatial/EDGE.md), using mean absolute
log distance in gain. The reference here is **the other fluid run**,
not Gkeyll. These are shared finer-step clocks.

| Time | Flat gap | Rule gap | Rule closer | Clean triples |
|---|---:|---:|---:|---:|
| 50 ns | .131 | .013 | 6/6 | 6/6 |
| 100 ns | .241 | .027 | 6/6 | 6/6 |
| 1 µs | .443 | .106 | 5/6 | 6/6 |
| 2 µs | .146 | .252 | 1/6 | 3/6 |

At the endpoint the rule was closer only on PT48 k7, where the
measured-slope reference was already flagged. It lost on all three
clean NT modes. The coarser step gave the same ranking. The rule
itself and the flat arm each passed the physical screen 10/10 but
neither produced a paired kinetic amplitude hit.

[Matched prefixes](prefix_scores.csv) · [summary](prefix_summary.csv) ·
[slope endpoints](slope.csv) · [earlier fluid comparison](early.csv)

## What did the limiter cost?

Every seeded run required more than a mixed x,z correction. None
supports the stronger claim that both J-weighted energy marginals
suffice throughout evolution. In the four passing four-moment NT
runs, the first correction acted at x12,z15 around 74–75 ns,
**before** any raw Gauss temperature failure. Enforcing the
extrapolated corners changed the trajectory. The new runs never
generated a negative Gauss proposal in that arm. The last common
saved pre-intervention amplitudes matched the previous solver
exactly on all 120 admitted seeded mode rows.

| Accepted seeded stages | Four | Six |
|---|---:|---:|
| Integrations | 32 | 72 |
| Low-moment corrections, % of species-cell proposals | .378% | .321% |
| Mixed-only share of these corrections | 53.5% | 59.6% |
| Runs also requiring joint velocity/pressure contraction | 32 | 56 |
| Runs changing integrated perpendicular pressure | 18 | 0 |
| Median displaced H / initial total energy | .0853% | .0644% |
| Maximum displaced H / initial total energy | .0920% | .1323% |

The 18 exchange cases all failed the physical screen. In six,
62,660,458 node proposals (0.0543%) required a third-moment cap. These are repeated operations, not distinct nodes. Some caps
follow pressure adjustment: the raw Gram count is not the number
of applied caps. The strongest contraction retained only 0.0433%
of the central thirds. A small global redistribution does not
guarantee a small local perturbation. Minimum positive T∥ in the
flagged four-moment set fell to about 4 × 10⁻¹⁰ eV.

Over 3,616 saved states the maximum absolute relative particle
residual was 9.70 × 10⁻¹³, raw total energy discrepancy
5.45 × 10⁻⁵, integrated field nonreciprocity 5.43 × 10⁻⁵
and compensated residual 3.05 × 10⁻⁶. Local low-moment balance
residuals were below 2.1 × 10⁻¹⁶ in the specified normalization.
Net core heat stayed within 2.2 × 10⁻¹³ MW of 1 MW per species
over 3,504 saved intervals. The energy discrepancy and the amount
moved are different: redistribution can conserve the total exactly.

[Balance](trace.csv) · [inventory](inventory.csv) · [first contact](contact.csv) ·
[correction witnesses](examples.csv) · [location plan](LOCATION-PLAN.md)

**Next discriminating test:** compare the complex density response
and its phase relative to potential in the two inner cells at short,
common clocks. Measure whether the phase error precedes the
four-versus-six growth split. A final amplitude alone cannot decide
between wrong drift, source or boundary dynamics and heat-flux closure.

No developed-turbulence, shaping-map, speedup or 2 ms claim.
Credit: Antoine C. D. Hoffmann and the Gkeyll TCV team.
[Dataset](https://doi.org/10.5281/zenodo.20146930) ·
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
