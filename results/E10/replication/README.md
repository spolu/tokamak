# E10 · The triangularity contrast changes scale near the separatrix

**[E10-SEP follow-up](../sep/README.md)** · [Projected scales](../sep/scales.png) · [Parallel boundary](../sep/TRACE.md) · [Even–odd pattern](../sep/parity.png).

**The [12-pair pilot](../surface/README.md) replicated.** In 104 additional Gkeyll pairs, modes 3–5 carried more of the mean negative-minus-positive triangularity difference at **all 11 sampled closed radii**. Modes 1–2 carried more at **all 23 sampled open radii**. The two bands exchanged roles between the cells straddling the last closed surface. The **total** difference in turbulent ion transport barely changed there.

**93/104 pairs** showed both regional signs, **102/116** including the pilot. Only 5/104 matched all 34 signs individually. This is a reproducible regional pattern in this simulation family, not a sharp transition in every run or evidence of improved global confinement.

[Plan frozen before new fields](https://github.com/spolu/tokamak/commit/4b70c70e0da4e834015138532fa26a31d23904bf) · [Plan with implementation note](PLAN.md) · [Methods and reproducibility](../../../e10/REPLICATION.md) · [Decision table](tests.csv)

![Integrated turbulent ion transport difference by radius, individual pair changes and pilot comparison](crossover.png)

## What changed?

We matched 232 simulations into 116 pairs at fixed elongation κ, absolute triangularity, heating power, simulation age and solver revision. NT and PT denote negative and positive triangularity. The primary panel contains **104 pairs from 27 geometry groups** not used in the pilot. Their outboard data were familiar; their whole-shell results were not. Four other runs lacked partners. No test cases were opened.

At each radius we integrated the signed covariance of ion density and radial E×B velocity around the shell. Modes 1–2 are the longest nonconstant binormal variations in the 120° simulated sector. Modes 3–5 represent shorter scales. These are not global toroidal mode numbers. Δ means **NT − PT**, averaged over the 104 pairs. Units: 10²⁰ ions/s, assuming three identical sectors.

| Shell | Δ all modes | Δ modes 1–2 | Δ modes 3–5 | Δ remaining | NT higher overall |
|---|---:|---:|---:|---:|---:|
| Edge, x=5 | +7.87 | +1.10 | +5.25 | +1.52 | 94/104 |
| Last closed, x=11 | **+25.19** | +8.12 | **+18.05** | −0.99 | 102/104 |
| First open, x=12 | **+25.15** | **+15.68** | +9.14 | +0.33 | 102/104 |
| Outer scrape-off layer (SOL), x=26 | +11.51 | **+13.72** | −1.94 | −0.26 | 97/104 |

Across the two adjacent cells the mean low-band difference nearly doubled and the middle-band difference nearly halved. Modes 1–2 accounted for **32% inside and 62% outside** of the mean signed contrast. At x=26 the other modes partly canceled it. The [earlier 91%](../channels/README.md#what-did-replicate) described one outboard location, not an integral.

**A difference between shapes is not a spectrum of the transport itself.** In the first open cell, modes 3–5 still carried more flux on average in each shape: 57.55 vs 46.26 for NT, 48.41 vs 30.59 for PT. But changing shape changed the longer scales more. Nor is the near equality of the total contrasts a conservation result: the median absolute change between adjacent cells was 2.78 per pair, versus 0.04 between the two panel means. [Profiles](profiles.csv) · [Means and signs](means.csv)

## How often did the switch occur?

Let D be the NT − PT difference in modes 1–2 minus the NT − PT difference in modes 3–5. Negative D means the shorter band shows the larger increase. Average D over closed cells and open cells separately in each pair. The [frozen test](PLAN.md#decisions) required the mean to go from negative to positive, with an increase in most pairs, in the primary window **and both halves**. It passed. The mean also changed sign within the prescribed ±5 mm bracket under every required check.

| 400 µs common ages | Pairs | Mean closed D | Mean open D | D increased | Both regional signs |
|---|---:|---:|---:|---:|---:|
| Additional | 104 | −10.62 | +14.56 | **102/104** | **93/104** |
| Original pilot, now matched for 400 µs | 12 | −15.63 | +16.85 | 11/12 | 9/12 |
| All | 116 | −11.14 | +14.79 | **113/116** | **102/116** |

In the 104 additional pairs, 101 had negative closed D and 96 had positive open D. 88 had both signs at x=10 and 13, 64 at the two immediately adjacent cells and only **5** at every sampled radius. The regions, powers and nearby radial cells are not independent replicates. [Per-pair scores](pairs.csv) · [Localization counts](locations.csv)

### Shaping strength

| Absolute triangularity | Additional pairs | Mean closed D | Mean open D | Both signs, additional | Both signs, all |
|---|---:|---:|---:|---:|---:|
| 0.15 | 25 | −4.22 | +4.17 | 14/25 | 15/29 |
| 0.30 | 27 | −11.93 | +12.68 | 27/27 | 27/27 |
| 0.45 | 28 | −12.80 | +20.28 | 28/28 | 28/28 |
| 0.60 | 24 | −13.28 | +20.81 | 24/24 | 32/32 |

All 11 misses in the new panel were at the weakest shaping. Pooling the three larger magnitudes **after seeing the result** gives 79/79 new pairs and 87/87 overall. That is not evidence for a critical threshold at 0.30. In the first and second 200 µs separately, 76/79 and 73/79 had both signs. With a spectral binormal derivative, 78/79 did.

The grouped means had the regional signs at every heating power, with both signs individually in 25/27, 23/26, 23/26 and 22/25 new pairs at 0.1, 0.5, 1 and 5 MW. Of 27 new geometry groups, 26 had both regional signs; κ=1.8 at absolute δ=0.15 had negative D in both regions. Only nine groups reproduced all 34 signs. Omitting any one geometry group preserved the full aggregate pattern. Equal geometry weighting gave −10.43 and +14.22.

![Time and derivative controls, shaping strength, low-mode share and amplitude–phase split](checks.png)

## What explains the low-band difference?

**It is not just more transport at every scale.** In every one of the 208 additional simulations, the fraction of turbulent flux carried by modes 1–2 rose from the edge to the outer SOL. The average rose from 19.7% to 67.1% for NT and from 20.4% to 52.0% for PT. The rise was larger in NT in **94/104** pairs, 103/116 overall. This whole-shell measurement confirms the direction of the earlier local observation. [Shares](shares.csv)

A post-hoc check separates the change in overall rate from the change in band composition. Holding each pair's mean composition fixed, the larger NT rate alone would have given **D = −3.69** at the first open cell. The changed composition contributed **+10.23**, bringing D to **+6.54**. This exact midpoint split is not a simulation with the spectrum held fixed. [Composition](composition.csv)

### Alignment near the separatrix, velocity amplitude farther out

We decomposed the low-band change per mode and poloidal position, then summed the contributions. Phase measures how closely density fluctuations align with radial velocity fluctuations, weighted by amplitude. Overlap measures whether their amplitudes are large at the same time. Weight is the geometric integration factor.

| Δ modes 1–2 · 10²⁰ ions/s | Density RMS | Velocity RMS | Overlap | Phase | Weight | Sum |
|---|---:|---:|---:|---:|---:|---:|
| Last closed | +1.58 | +1.29 | −0.18 | **+3.55** | +1.88 | +8.12 |
| First open | +2.33 | +3.35 | −0.41 | **+6.70** | +3.71 | +15.68 |
| Outer SOL | +3.43 | **+7.69** | −0.10 | +1.40 | +1.30 | +13.72 |

Phase was the largest single contribution on both adjacent shells, about 43% of the low-band change. At the outer SOL the velocity amplitude term was positive in 99/104 pairs. Phase there was positive in 72/104, unlike the slightly negative mean in the original short pilot. Averaging over all orders of replacing factors gave +3.52 and +6.65 for the two adjacent phase terms. [Factor summaries](accounting.csv)

**Geometry also converts potential gradients into drift.** An alternative calculation cancels the Jacobian analytically and separates the remaining coefficient from the density–potential covariance with the binormal derivative. In the first open cell, of the +25.15 total difference, +16.36 came from this coefficient, +8.97 from the fields and −0.18 from the z derivative. But the coefficient alone favors modes 3–5 there: for D the contributions were −2.33, +8.95 and −0.08 respectively. The fields change the sign. These are alternative descriptions at fixed simulation coordinates; do not add them to the table above or interpret them as controlled plasma interventions. [Shell-by-shell decomposition](mechanism.csv)

## Robustness and limits

- **Time:** first and last 200 µs gave both regional signs in 91/104 and 87/104 pairs. Matching ages across every magnitude and power within each κ gave 100/104. The pilot's terminal-tail intersection would have left 20 pairs with <60 common frames. The primary analysis kept all pairs using complete verified time support.
- **Grid:** the common mean switched between x=11 and 12 under both time halves, the spectral y derivative and two alternate treatments of the parallel seam. Normalizing every rate by its own shell measure before subtraction retained all 34 mean signs and both regional signs in 89/104 pairs. These checks do **not** change the solver grid, timestep, sector width or boundary physics.
- **Signed quantities:** all four tabulated radii have outward G in both shapes. At the innermost sampled cell G was inward in every run. A positive Δ there means less inward transport. We retained every cell, including 21,777 nonpositive ion densities among 15,974,400 first-open-cell samples in the new panel. Their additive contribution to the +25.15 contrast was +0.23, with unchanged means. That does not bound indirect effects.
- **Verification:** the original 12 overlap and terminal profiles reproduced to CSV rounding. Independent real-space and spectral rates agreed within 7.4×10⁻¹³. Four pairs showed a one-float32-spacing difference in nominally axisymmetric geometry. The largest change using unaveraged geometry was 3.2×10⁻⁹. [Audit](audit.csv) · [Method](../../../e10/REPLICATION.md)

**Next test:** change sector width at fixed spatial resolution and compare matched physical wavelengths. Also vary resolution and the treatment of the closed-to-open boundary. The crossover sits where the simulated field lines change from reconnecting to ending on the limiter. These data cannot distinguish that imposed change from a more general plasma mechanism. This is a turbulent particle diagnostic, not an energy, exhaust or confinement result.

**Resources.** Local CPU only, no new hosts, fits, storage writes in the cloud or solver runs. The read-only transfer reserved 91.0 GB including retry attempts, about €0.91 at the listed €0.01/GB before tax if all bytes are billable. Not an invoice. No raw archive or kinetic downloads.

[Hoffmann et al., Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff) · [Gkeyll TCV scan](https://doi.org/10.5281/zenodo.20146930). Scientific discussion only; publication and co-authorship approval outstanding.
