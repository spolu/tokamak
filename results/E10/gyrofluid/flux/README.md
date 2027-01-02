# E10 · Why k11 peaks in the wrong radial cell

**The first radial interface controls much of the growth. The phase of a much smaller part of the wave determines which cell wins.** Changing how the solver multiplies two quantities at that interface raised k11 gain from **101× to 1,001×** in 2 µs. Gkeyll gave **148×**. None of the eight variants put the peak in the right cell at either timestep.

[Plan](PLAN.md) · [Starting state](START.md) · [Scores](scores.csv) · [Flux accounting](BUDGET.md) · [Reproduce](REPRODUCE.md)

## It is mostly a shortfall in the first cell

We returned to the first measured interval of the [shared-node experiment](../node/README.md). In this negative-triangularity training case, the innermost cell x0 and its neighbor x1 start with the same electron density wave in the fluid and kinetic models. At 10 µs the baseline fluid reaches **45% of Gkeyll’s k11 amplitude in x0** and **87% in x1**. The second cell wins even though both amplitudes are too small.

The radial flux is not weak. At x0 it supplies **+7.95** times the observed kinetic change along that change’s direction. Binormal transport contributes **−7.58** and parallel transport **−0.066**. Only **+0.31** remains, compared with **+0.69** in x1. The fluctuating electric field actually gives x0 a larger push. Advection by the mean electric drift more than cancels that advantage; the numerical penalty widens the gap. These are integrated **fluid** contributions measured against the kinetic change, not measured Gkeyll fluxes. [Signed budget](BUDGET.md).

![Radial and binormal cancellation and the time when x0 loses its majority](balance.png)

## The first interface is unusually sensitive

The original fluid solver multiplies the electric drift and a conserved quantity inside the cell, then extrapolates the product to the boundary. We tested the reverse order: **extrapolate each quantity, then multiply**. The difference depends on both slopes. We applied it to one interface at a time, keeping a single shared transfer and the corresponding energy work. Separate runs halved only the numerical jump penalty. No kinetic fields entered after initialization.

![Growth, inner power fraction and signed cosine at both timesteps in all eight variants](contrast.png)

- **First face only (I):** x0 gained 8.39 percentage points of total k11 power. The amplitude grew 11.59× relative to baseline in x0 **and 9.45× in x1**. The spatial cosine improved from 0.714 to 0.889, but the model overshot Gkeyll’s amplitude by 6.77×. Complex error over the pair rose from 0.695 to 5.873.
- **Second face only (O):** +2.96 points; amplitude gain fell to 94×. The binormal product change alone (Y) moved x0 by less than 0.001 percentage point. Applying both radial changes (X), or adding the binormal change (M), still left x0 below 35% vs 53.7% kinetic.
- **Penalty controls:** halving the radial penalty (D) cut gain to 49×. Halving the binormal penalty (B) raised it to 196×. Neither moved x0 by two percentage points. A penalty can oppose some fluctuations yet support the response to this particular seed.

Both steps gave the same decisions. **0/7 changes** halved the share error while reducing the complex error. **0/8 variants** passed the separate gain and phase test. Holding the starting k11 wave fixed gave a cosine of **0.928**, better than any evolving model. [Decisions](decisions.csv) · [Interactions](interactions.csv).

## How a 2.25% component selects the peak

This [post hoc check](PAIR.md) explains how one shared flux can reinforce both cells. Their k11 waves are nearly opposite: **169° apart in Gkeyll, 153° in the baseline fluid**. Removing particles from one side and adding them to the other can reinforce both disturbances without creating particles.

Write the two complex waves over the 16 parallel positions as $a$ and $b$. The common part is $c=(a+b)/\sqrt{2}$ and the opposite part is $d=(a-b)/\sqrt{2}$. The fraction of **two-cell** power in x0 is

$$S_0=\frac12+\frac{\operatorname{Re}(c^*d)}{\|c\|^2+\|d\|^2}.$$

The opposite part carries **97.75%** of kinetic power in the pair. Alone it gives a tie. What breaks the tie is how the remaining **2.25%** lines up with it. Their signed cosine is **+0.252** in Gkeyll and **−0.780** in the baseline. All 16 fluid endpoints have the wrong sign. Rescaling either part by any positive factor while keeping its pattern cannot change the winner.

![Mixing the common and opposite parts at the endpoint, without further evolution](pair.png)

We exchanged one component at a time **only in the saved endpoint diagnostic**:

| At 10 µs | x0 share within the pair, baseline | Cases with x0 stronger |
|---|---:|---:|
| Fluid only | 23.8% | 0/16 |
| Replace only the dominant opposite part with Gkeyll’s | 31.8% | 0/16 |
| Replace only the smaller common part with Gkeyll’s | 59.2% | **16/16** |
| Gkeyll reference | 53.7% | One reference |

The same ordering holds using Jacobian-weighted densities and using the change since 8 µs instead of the endpoint. The 16 comparisons share one case and one kinetic reference. This is a diagnostic identity, not an autonomous fix. The opposite part still accounts for **83.4% of baseline squared error**: recovering the stronger cell and recovering the full wave are different objectives. [All swaps](pair.csv).

## What to isolate next

The first interface cancels directly in the weighted sum of the two cells. To explain the common wave’s phase, the next test should separate **binormal advection by the mean electric drift** from **electric transport across the second radial interface**. Their signed contributions oppose each other. The present runs changed the product rule and jump penalty, not those two physical terms independently.

All 16 attempts completed with clean full screens and no inner pressure repair. The outer limiter did act. This is a single 8→10 µs interval, k11 near the grid limit, `00194` (κ = 1.7, δ = −0.6, 1 MW per species). No conclusion about later transport, other shapes, a minimum moment count or the physical origin of the kinetic instability.

Data and geometry: Antoine C. D. Hoffmann and the Gkeyll dataset team · [dataset](https://doi.org/10.5281/zenodo.20146930) · [paper](https://doi.org/10.1088/1741-4326/ae4eff).
