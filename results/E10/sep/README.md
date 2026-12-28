# E10-SEP · Triangularity and the separatrix scale crossover

**The change of scale survives without the original Fourier bands. The simulation also shows a strong signature of the way Gkeyll connects the two ends of the domain.** In a [matched 32 µs intervention](phase/README.md) the winding preference for coherence reversed while the regional scale change survived. Its strength and exact location changed.

- **108/116 matched pairs** show the regional sign change when we sample ion density and radial drift 20 mm apart. A smooth separation of longer and shorter waves gives **109/116**. The original two bands gave 102/116.
- **232/232 individual simulations** show the predicted even–odd pattern in potential, ion density and turbulent ion transport, measured away from the boundary. The pattern distinguishes closed from open field lines. It is not a 232/232 result about triangularity.
- The **negative-minus-positive triangularity difference** in the transport pattern is positive and larger on closed lines in **80/116 pairs**. The pattern affects both shapes. Whether it causes their different transport remains open.

[Scale tests](scales.png) · [Boundary check](boundary.png) · [Even–odd prediction](parity.png) · [Native potential traces](TRACE.md) · [Methods and reproduction](../../../e10/SEP.md) · [Control design](CONTROL.md) · [E10-SEP-B · matched kinetic results](phase/README.md) · [E10-SEP-T · window sensitivity](time/README.md) · [Restart checks](phase/START.md) · [Readout](../../../e10/PHASE.md)

## Why the parallel boundary matters

The [original finding](../replication/README.md) concerns *which spatial scales change most* when comparing negative (NT) with positive triangularity (PT). In the 120° simulated sector, binormal modes 3–5 account for more of the mean difference in outward turbulent ion transport inside the separatrix, and longer modes 1–2 outside. The separatrix is also where Gkeyll switches from reconnecting field lines to letting them end on the limiter.

Following a closed line through one poloidal turn changes its toroidal angle. To match the same physical position, the simulation's coordinate map would shift the binormal coordinate by **3q periods**. Here q is the safety factor. The [published input deck](TRACE.md#what-the-factor-of-two-means) prescribes approximately **1.5q periods** instead. Compare the shifts modulo a period. At the last closed cell center the two candidate positions are about **three grid cells apart**.

We checked what the simulation actually did, not just what the code appears to say. In one pilot we reconstructed the electrostatic potential on the exact boundary faces from the archived polynomial coefficients. **All 131 evolved snapshots** matched the imposed shift within a relative error of 10⁻⁶; none matched the full-turn alternative. Both solver revisions agree. In all 232 simulations the closed-region cell correlations favor the imposed shift over the four alternatives tested.

![Two donor locations, cell correlations, exact potential face test and interior transport comparison](boundary.png)

This confirms the numerical connection. It does **not** establish that the choice was accidental, that the model requires pointwise toroidal continuity, or that a different connection would erase the crossover.

## A prediction from that shift

Consider a wave with k cycles around the simulated sector. At radii where **m = 3kq** is an integer, a full-turn connection returns the wave to the same phase. Under the imposed shift, its phase advances by **πm**. Even m returns the same phase; odd m reverses it. A fluctuation nearly constant along the field can satisfy the even condition more easily.

We [specified a test](PARITY.md) after seeing the boundary results and the individual-mode transport differences, but **before measuring interior coherence**. For each of modes 3, 4 and 5, find the sampled radii nearest successive integer windings. Compare each interior point to a straight line between its two neighbors. Count a peak at an even winding or a dip at an odd winding positively. Average within each mode, then across modes. The comparison uses the 12 middle poloidal cells, excluding both end cells and their immediate neighbors. Apply the same rule to the first 11 open radii, where the model imposes no such connection.

![Transport and potential coherence by mode on closed and open lines. Markers identify predicted even and odd winding locations.](parity.png)

**Example: mode 4.** At the sampled radii nearest m = 27, 28, 29 and 30, the portion of potential power constant along the 12 cells is **51% → 83% → 61% → 75%**. The corresponding turbulent ion rates are **−0.07 → 11.09 → 7.76 → 26.94** in 10²⁰ ions/s. The profile rises overall, but dips at the odd winding between the two even ones. Not every individual peak falls exactly on the nearest sampled radius.

| Mean preference for even windings | Closed | Open control | Positive and stronger on closed lines |
|---|---:|---:|---:|
| Potential coherence | +16.57 pp | −1.78 pp | 232/232 |
| Ion density coherence | +19.88 pp | −0.63 pp | 232/232 |
| Turbulent ion rate, 10²⁰ ions/s | **+8.84** | **+0.04** | **232/232** |

These are signed deviations from local trends, **not absolute levels or percentages of transport explained**. The pair-average test passed in 116/116 pairs and each time half. Checking each simulation separately gave 232/232 in each half as well. In the 400 µs window the smallest closed transport score (+3.37) exceeded the largest open score (+2.19). Removing the one comparison that touches the innermost sampled cell left +9.42 versus +0.04. [Scores](parity.csv) · [Radial profiles](parity-radii.csv) · [Pairs](parity-pairs.csv) · [Sampled positions](nodes.csv)

### Does the pattern differ between shapes?

For closed-line **transport**, the preference for even windings averaged +9.59 in NT and +8.08 in PT. The paired difference was positive in 91/116 pairs, and both positive and larger than its open-side counterpart in **80/116** (73/116 and 75/116 in the two halves). By mode, the joint counts were 56/116, 79/116 and 102/116 for k=3,4,5. The corresponding preference in **coherence** was actually weaker in NT on average: −3.17 percentage points for potential, −2.46 for density. Coherence alone does not explain the transport difference.

## Does the original crossover survive different measurements?

Yes. We kept the same 116 pairs, 30 geometry groups, powers, ages and 400 µs windows. We integrated the signed covariance of ion density and radial E×B drift around each shell. For each statistic we subtracted PT from NT, then averaged the profile inside and outside separately. A negative-to-positive change in a scale statistic does **not** mean the net particle flux reversed.

| Statistic · NT − PT, 10²⁰ ions/s | Closed mean | Open mean | Both regional signs | Excluding pilot |
|---|---:|---:|---:|---:|
| Original: modes 1–2 minus 3–5 | −11.14 | +14.79 | 102/116 | 93/104 |
| Density and drift 20 mm apart | **−7.00** | **+8.82** | **108/116** | 97/104 |
| Smooth split at 80 mm | **−5.16** | **+8.97** | **109/116** | 98/104 |
| Original, middle 12 poloidal cells only | −8.94 | +13.08 | 100/116 | 91/104 |
| Original, no mode 1 contribution | −11.68 | +7.75 | 93/116 | 86/104 |
| Original, no mode 2 contribution | −12.19 | +6.40 | 91/116 | 83/104 |

The 20 mm separation is a **local projection perpendicular to the field**, not a universal eddy size. We averaged positive and negative separations. The second test uses Gaussian smoothing rather than a hard dividing line. The choices are related: an 80 mm wave has zero symmetric contribution at a quarter wavelength. For both tests **all 87 pairs at |δ| ≥ 0.30** showed the regional signs. This grouping came from the previous study, not independent evidence for a threshold. At |δ|=0.15 the counts were 21/29 and 22/29. [Groups](groups.csv) · [Methods](../../../e10/SEP.md)

![The three scale statistics, wavelength sensitivity, and contributions to the change across adjacent shells](scales.png)

- **Location:** Both new statistics reproduce the 11 negative and 23 positive mean signs, including each time half and a spectral derivative. Across the four checks the smooth test succeeds regionally at every sampled split from **62 to 142 mm**, changes sign within ±5 mm at 66–124 mm, and matches all 34 signs only at 78–94 mm. Omitting either long mode moves the first crossing one cell outward and adds another at the far edge. The exact position depends on the measurement.
- **Geometry:** The projected wavelength of a given mode differs between shapes. At the first open cell the smooth contrast of +5.61 includes +4.07 from changed wavelength labels and +1.54 from changed modal rates in an exact midpoint split. Holding labels common to the pair still gives the regional signs in 106/116. Neither the 20 mm statistic nor the smooth split simulates a wider domain.
- **Boundary cells:** Of the +17.08 change in the original band statistic between the last closed and first open cells, **+0.33** came from the two ends, **+2.83** from their neighbors and **+13.91** from the remaining 12 cells. The step was positive in 108/116 pairs but the largest positive step in only 34/116. Setting the four radii nearest the separatrix aside still gives both regional signs in 103/116. Direct contributions from end cells cannot explain the whole change; the boundary can still affect the interior dynamics.

[Scale plan](PLAN.md) · [Scores](scores.csv) · [All cutoffs](sweep.csv) · [Profiles](profiles.csv) · [Angular contributions](angles.csv) · [Pair data](series.csv) · [Audit](audit.csv)

## The first intervention

**[E10-SEP-B](phase/README.md) changed the phase of the connection without changing its radial shear.** In both shapes, the mean of modes 3 and 5 switched from favoring even windings to favoring odd ones for potential and ion density coherence. The ion-transport preference fell in both but reversed only in NT in the prescribed late window. All three regional scale comparisons retained the crossover. At the last closed cell, all three changed sign. [Preferences](phase/preference.png) · [Crossover](phase/crossover.png) · [Other controls](CONTROL.md)

**[A short window is not a long average](time/README.md).** Under the original connection the ensemble mean shows a crossover at every 32 µs offset. Individual pairs show it in 61.5% of windows. The pair used for the intervention shows it in 91.9%, fifth highest of 116. Its short-term retention in B is not proof of long-term independence.

The original 232 simulations share one safety-factor profile, grid, sector width and boundary prescription. These comparisons reuse development data, not a blind sample of alternative solvers. Open and closed regions also differ in background gradients and magnetic topology. This is a result about simulated turbulent ion transport, not mode-to-mode energy transfer, confinement, or net exhaust.

**Resources for the original 232-run analysis:** offline CPU only, with no new downloads, solver runs, training, cloud expenditure or test access. The [separate phase experiment](phase/README.md) uses new GPU continuations. [Hoffmann et al., Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff) · [Gkeyll TCV scan](https://doi.org/10.5281/zenodo.20146930). Publication and co-authorship approval outstanding.
