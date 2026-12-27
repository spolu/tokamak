# E10 · Which turbulent scales carry the triangularity difference?

**[Replication completed](../replication/README.md).** Both regional signs appeared in 93/104 additional pairs. The new mean profile crossed between the same two cells in both time halves and with the spectral derivative. [Figure](../replication/crossover.png).

**The low-mode signal survives integration around the plasma. Its dominance depends on radius.** Across 12 matched Gkeyll pairs, negative triangularity gave higher turbulent ion particle transport in 11/12 pairs just inside the last closed surface and 11/12 just outside. The **combined** contribution of the two longest binormal modes to the difference was positive in 10/12 on each side.

The surprise is **which scales change**. The total difference barely moves across the boundary. The contribution from modes 1–2 almost doubles, while that from modes 3–5 falls. Farther outside, the larger structures carry essentially the entire mean difference.

[Plan before scoring](https://github.com/spolu/tokamak/commit/4eead93528c8da27ba9dd30fe2a7ee6b693e0a29) · [Additional checks](CHECKS.md) · [Methods and reproduction](../../../e10/SURFACE.md) · [Earlier outboard result](../channels/README.md)

![Radial changes in the two bands, geometry dependence and a separate outboard check](radial.png)

## 1 · What survives integration?

At each radius we measured how much turbulent radial E×B motion carries ions outward. We computed the signed covariance of ion density and velocity at each of 16 poloidal positions, then summed the **fluxes**, with the geometry of each shell. Modes 1–2 mean one and two cycles across the simulated 120° sector, not global toroidal mode numbers 1 and 2. Modes 3–5 describe shorter structures.

All differences are **negative minus positive triangularity** (NT − PT). Pair at fixed elongation κ, magnitude of triangularity, heating power, simulation age and solver revision. Values below are mean radial crossing rates in **10²⁰ ions/s**, scaled to three identical sectors. Positive means more outward transport for NT.

| Sample | All modes ΔG | Modes 1–2 | Modes 3–5 | Remaining | ΔG > 0 | Δ1–2 > 0 |
|---|---:|---:|---:|---:|---:|---:|
| Edge, x=5 | +7.72 | −0.22 | +6.59 | +1.35 | 8/12 | 8/12 |
| Last closed cell, x=11 | **+27.95** | +7.86 | **+22.86** | −2.76 | 11/12 | 10/12 |
| First open cell, x=12 | **+27.52** | **+14.36** | +13.65 | −0.50 | 11/12 | 10/12 |
| Outer scrape-off layer (SOL), x=26 | +12.01 | **+12.49** | −0.22 | −0.25 | 10/12 | 11/12 |

**The previous 91% was local.** It measured the fraction of the *mean signed difference* at one outboard sample in 92 other pairs. Even in these same 12 pairs, at the same ages, the original single-ring calculation gives +0.777 from modes 1–2 out of +0.778 overall. Changing to periodic quadrature and derivatives gives +0.808 out of +0.831 there. Integrating the first open shell gives **52%**, the adjacent closed shell **28%**. The main change comes from sampling the whole circuit. Fractions can exceed 100% when other modes offset the difference. They are not percentages of the transport itself or of its variance.

**Both shells pass the [predefined sign check](PLAN.md#decision).** The total and low-band differences are positive on average, in most pairs and in both time halves. Median paired changes in total / low-band rate are +28.71 / +6.65 inside and +23.62 / +11.35 outside. Omitting any of the three geometry groups keeps both means positive. The turbulent rate was 33% higher in NT just inside and 32% just outside, comparing means. Dividing each rate by its own shell measure reduces those differences to 19% and 18%, respectively; both remain positive. [Paired values](surface.csv) · [Summary by power and geometry](summary.csv)

### Where is the crossover?

The **34-cell sweep is exploratory**. After seeing the four shells, we computed every interior radius independently from density and potential. In the 12-pair mean, modes 3–5 contributed more than modes 1–2 at all 11 sampled closed radii; modes 1–2 contributed more at all 23 sampled open radii. Each run's final 400 µs gave the same ordering. A spectral y derivative instead of centered differences moved the crossing one cell outward (3.33 mm). The first half also moved it one cell outward; the last half reversed the ordering again at the outermost sampled cell.

The first open cell is effectively a tie: the low band leads in only 7/12 pairs, and its median contrast is smaller than the middle band's. The two most strongly shaped groups account for most of the mean pattern. They differ in elongation as well as triangularity from the weakly shaped group. **Near the separatrix** is justified; an exact switch at the boundary, a universal rule or an energy transfer between modes is not. [Radial sweep](radial.csv) · [Stencil controls](controls.csv)

| κ, absolute δ · four powers each | Last closed ΔG | Of which 1–2 | First open ΔG | Of which 1–2 |
|---|---:|---:|---:|---:|
| 1.2, 0.15 | +1.36 | −0.19 | +4.01 | +5.05 |
| 1.7, 0.60 | +32.56 | +12.02 | +28.96 | +10.71 |
| 1.8, 0.60 | +49.94 | +11.75 | +49.59 | +27.33 |

## 2 · Is this just more turbulence at every scale?

No. Divide each run’s low-mode flux by its own turbulent ion flux, not by the NT–PT difference. Compare the increase in that fraction from the edge to the outer SOL. This post-hoc check asks whether the composition changes even after scaling out the total.

| Panel | NT: edge → outer SOL | PT: edge → outer SOL | Larger rise for NT |
|---|---:|---:|---:|
| 12 full shells | 18.6% → 63.6% | 22.3% → 52.9% | **10/12** |
| 92 additional pairs, outboard only | 15.7% → 64.3% | 16.7% → 48.7% | **83/92** |
| 24 original pairs, outboard only | 15.3% → 64.0% | 14.7% → 49.6% | 20/24 |

In the 92 additional pairs, that fraction rose outward in **all 184 simulations**. Its mean increase was 48.6 percentage points in NT versus 32.0 in PT. The larger rise for NT appeared in 20/24, 20/23, 22/23 and 21/22 pairs at 0.1, 0.5, 1 and 5 MW. It held in 81/92 and 74/92 in separate halves and 82/92 using each run's own terminal window. The actual change from middle-band dominance at the edge to low-band dominance in the outer SOL occurred in 58/92 pairs. These are different tests. [Fractions](fractions.csv) · [Three local radii](local-radii.csv)

The 12 full-field pairs are **part of** the 24 original pairs. Only three geometry groups have full fields in this offline cache. The 92 other pairs support the outward trend at one poloidal location, **not** an independent replication of the surface result.

## 3 · Stronger fluctuations or better alignment?

![Exact mode contributions and sensitivity to the angular partition](mechanism.png)

**Both.** For the 92 additional pairs at the original outboard sample, the +1.128 low-mode difference splits into +0.297 from density amplitude, +0.410 from radial velocity amplitude, −0.009 from how often their amplitudes are large together, and +0.430 from relative phase. Units here are 10²⁰ m⁻² s⁻¹. Phase was the largest single term for mode 1, velocity amplitude for mode 2. The two modes contributed +0.594 and +0.534 in total. [Local factors](local.csv)

For the 12 full-shell pairs, the largest contribution to the low-mode contrast near the separatrix is **alignment**: dense structures coincide more closely with outward motion. In the outer SOL, **amplitudes** dominate instead. These are exact accounting terms, not experimental interventions. Phase means the amplitude-weighted cosine of the phase difference, not just an angle.

| Contribution to Δ modes 1–2 · 10²⁰ ions/s | Density amplitude | Velocity amplitude | Amplitude overlap | Phase | Shell weight | Sum |
|---|---:|---:|---:|---:|---:|---:|
| Last closed | +1.38 | +0.64 | −0.24 | **+4.15** | +1.94 | +7.86 |
| First open | +1.34 | +2.40 | −0.58 | **+7.44** | +3.76 | +14.36 |
| Outer SOL | +4.18 | **+8.17** | −0.47 | −0.62 | +1.22 | +12.49 |

Averaging over all orders of replacing the factors gives phase contributions +4.12 and +7.42 on the two adjacent shells. Both results include differences in the underlying geometry: the velocity itself depends on the magnetic configuration. [Amplitude conversion control](potential.csv)

**The geometry matters twice.** It sets the integration weight and converts potential gradients into radial drift. In the dominant binormal derivative term those two factors share a Jacobian that cancels. An alternative calculation at fixed simulation coordinates separates that remaining geometric coefficient from the density–potential fluctuations. Of the **all-mode** +27.52 just outside, +18.03 comes from the coefficient, +9.59 from the changing fields and −0.10 from the z derivative. For **modes 1–2** the corresponding split is +6.75, +7.64 and −0.03. Do not add these terms to the previous table. No equilibrium was physically changed with the fields held fixed.

**The angular location is not settled.** The average low-mode contrast is positive at all 16 angular samples on both adjacent shells. But attributing the total contrast to the inboard or outboard half depends on how one divides a shaped surface. Splitting at z = ±90° puts +28.48 on the inner side and −0.96 on the outer side of the first open shell. Splitting by physical major radius puts −4.86 inside and +32.38 outside. The two partitions enclose different regions. Their sums agree. [Angular contributions](angles.csv) · [Partition check](halves.csv)

## 4 · Particle transport is not an energy balance

The full signed ion particle diagnostic also increases in **10/12** pairs on each adjacent shell. Mean-flow and grad-B terms partially offset the turbulent difference after integration. The grad-B difference at the first open shell is **negative**, unlike the large positive difference at the [outboard sample](../channels/README.md#why-the-sampled-position-matters).

| Mean NT − PT · 10²⁰ particles/s | Turbulent E×B | Mean E×B | Grad-B | Total |
|---|---:|---:|---:|---:|
| Ion, last closed | +27.95 | −1.94 | −2.83 | +23.19 |
| Ion, first open | +27.52 | −3.55 | −3.52 | +20.45 |
| Electron, last closed | +24.73 | −1.54 | +0.68 | +23.86 |
| Electron, first open | +25.71 | −3.06 | +0.74 | +23.39 |

We can compute the E×B transport of kinetic energy from second moments without dividing by density. Its mean difference inside / outside was +50 / +39 kW for ions and +66 / +76 kW for electrons. This includes parallel flow energy, omits magnetic and other transport terms and is **not** total heat loss.

**The native ion thermal diagnostic fails a credibility check.** Only four pilot pairs have native temperatures across the full poloidal domain locally. In one 1 MW run, one flagged cell at one time contributes 17.63 MW of an 18.02 MW first-open-shell average, mostly through the magnetic term. The archived fields reproduce this pathology. We retained the values and draw no thermal-transport conclusion from them. In contrast, the signed contributions from all cells with nonpositive moment-derived ion density or directional temperature account for −0.47 of +27.52 in the turbulent particle difference there. This does not rule out indirect numerical effects. [Energy and particle terms](transport.csv) · [Cell contributions](leverage.csv) · [Violations](validity.csv)

**Next test:** replicate the radial crossover on the larger full-field training panel, then vary sector width and resolution. A radial drift calculation on cell averages is not a solver face flux, a parallel limiter-loss budget, a confinement time or a causal explanation. No solver restart or new model was used.

[Methods, support and checks](../../../e10/SURFACE.md) · [Hoffmann et al., Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff) · [Gkeyll TCV scan](https://doi.org/10.5281/zenodo.20146930). Scientific discussion only; publication and co-authorship approval outstanding.
