# E10 · Which part of the electric drift drives k11?

**The difference in mean drift between neighboring cells sustains the growth.** Give the two innermost cells the same mean binormal velocity and the electron density wave shrinks to **0.35×** its initial amplitude instead of growing **101×**. Keep the difference but remove the shared velocity and it grows **224×**, with the peak back in the right cell. Gkeyll gives **148×**.

This is a result about the four-moment fluid model over one measured interval, not proof of what drives the kinetic instability. The phase improvement is real, but it does not fix the forecast.

[Plan](PLAN.md) · [Starting checks](START.md) · [Scoring](SCORING.md) · [Charge and slopes](MECHANISM.md) · [Reproduce](REPRODUCE.md)

## Removing all mean drift fails the primary test

In the [previous experiment](../flux/README.md), mean electric advection opposed the measured change most strongly in the innermost radial cell, x0. We tested whether suppressing that term would let x0 overtake x1. It did not. **Removing both parts of the mean drift stopped growth** and left x1 stronger.

The two cells move in opposite directions on average. We decomposed their binormal velocities at each stage into a shared velocity and equal, opposite deviations from it. We changed only their contribution to central advection, for both species and all four conserved quantities. We kept the original charge-based field solve, jump-speed formula, pressure treatment and common particle transfers. All 16 runs started from the same measured perturbation. No kinetic measurements entered after initialization.

![Growth with each velocity component and inner-cell power over time](growth.png)

| Mean advection retained | k11 gain | x0 share in pair | Whole k11 phase¹ | Signed cosine | Pair error² |
|---|---:|---:|---:|---:|---:|
| N · both | 100.62× | 23.83% | −31.38° | 0.714 | 0.695 |
| Z · neither | 0.63× | 38.56% | −2.52° | 0.835 | 0.996 |
| C · shared only | 0.35× | 26.53% | −142.37° | −0.518 | 1.001 |
| S · difference only | 223.91× | **50.19%** | **+0.14°** | **0.904** | 0.722 |
| Gkeyll | 147.90× | 53.74% | 0° | 1 | 0 |

¹ Angle of Gkeyll relative to the modeled k11 wave over the full grid. ² Norm of the complex error over x0 and x1 divided by the kinetic norm there. Fine step shown; [both steps](scores.csv) gave the same decisions.

The velocity difference multiplies gain by **289×** with the shared velocity present (N/C), and **354×** without it (S/Z). These are changes to the complete evolving system. They do not measure energy injected by a term. The difference is between like Gauss sites in adjacent radial cells, not every shear within a cell.

## A nearly perfect phase angle hides a large error

The two cells’ k11 waves nearly oppose one another. Their sum and difference, each divided by √2, define the **common** and **opposite** density waves. These are distinct from the velocity components we switched. The signed cosine *q* between the two density waves selects the stronger cell: positive for x0, negative for x1.

- **Difference only (S)** moves *q* from −0.780 to +0.011. Gkeyll is +0.252. The [reconstructed history](history.csv) still favors x1 at 9.80 µs. At 10.00 µs x0 wins by just 0.39 percentage point within the pair. Across the whole grid x0 and x1 hold 49.49% and 49.11% of k11 power. There is no intermediate kinetic measurement.
- The opposite wave holds 97.75% of kinetic power in the pair. Its phase error falls from 30.01° to 0.51°. The smaller common wave still misses by **43.53°**. Its complex error falls from 1.886 to 1.613, but the paired error **rises** from 0.695 to 0.722. The whole wave is **51% too large**.
- The largest signed cosine, 0.904, still trails the unchanged starting wave at 0.928. **0/7 changes passed either radial recovery test. 0/8 variants passed the gain and phase test.** All passed the physical screens. [Decisions](decisions.csv).

## Near the original state, the second interface matters more for location

The full removals interact strongly: Z−C−S+N in *q* is −0.543/−0.542 at the coarse/fine steps. The robust shifts in *q* are Z (+0.428), C (+0.178), S (+0.791) and T (+0.117), using fine-step values. A large change does not tell us how a small correction would act. We also varied mean advection and transport across the **x1/x2** interface separately by ±10%.

![Small mean-advection changes alter gain more, second-face changes move the cell selector more](response.png)

| Fine step | Gain at −10% / +10% | Change in *q* at −10% / +10% | Centered response in *q* | Centered x0 pair share response |
|---|---:|---:|---:|---:|
| Mean binormal advection | 74.71 / 131.43 | +0.00154 / −0.00551 | −0.00352 | −1.46 points |
| Second-face drive | 111.74 / 91.05 | −0.07015 / +0.11707 | +0.09361 | +4.57 points |

The [centered response](responses.csv) is half the high-minus-low difference. The second-face drive changes *q* **26.7×/26.6×** as much as mean advection, but its effect on the actual share is only **3.1×** as large. With stronger second-face drive, x1 amplitude drops from 86.6% to 76.0% of its kinetic value, while x0 barely moves (44.9% to 45.0%). No small change reverses the peak. These fractional responses are not derivatives or estimates of the physical error in either term.

## The next question is about density slopes, not a velocity multiplier

Using measured charge in the fluid field solve reduces the mean velocity error from **25.8% to 3.2%**. But even the measured velocity barely improves the instantaneous common-wave advection rate if it acts on the fluid density. Combining that velocity with the measured binormal density slopes cuts the rate error from **58.9% to 9.9%**. These are [static substitutions](MECHANISM.md), not autonomous predictions.

Next test: track how the solver evolves those within-cell slopes and separate the electric, streaming and numerical contributions to their phase. Do not remove the shared flow as a proposed closure. It varies in space, and removing it only on two rings changes transport relative to the rest of the domain.

**Scope.** `00194`, negative triangularity, κ = 1.7, δ = −0.6, 1 MW per species. Native startup replay 8.00124→10.00120 µs, measured radial-slope contrast, k11 near the Nyquist limit of 24 binormal cells. One training case, not a cold start or holdout. No test of late turbulence, transport, speedup or the physical origin of the instability.

Data and geometry: Antoine C. D. Hoffmann and the Gkeyll dataset team · [dataset](https://doi.org/10.5281/zenodo.20146930) · [paper](https://doi.org/10.1088/1741-4326/ae4eff).
