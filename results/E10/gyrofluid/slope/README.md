# E10 · The fluid loses the wave shape at the first radial interface

[Experiment](PLAN.md) · [Scoring](SCORING.md) · [Mechanism](MECHANISM.md) · [Field connection](CONNECTION.md) · [Reproduction](REPRODUCE.md) · [Previous result](../drift/README.md)

**The fluid starts with the right density slopes but amplifies the wrong combination.** In Gkeyll, the binormal slope is strongest on the two sides of the face between the first two radial cells. The four-moment fluid spreads that slope across both cells. It amplifies the component that concentrates the slope at the face by only **13.45×**, against **143.31×** in Gkeyll.

One inspected negative-triangularity training case, `00194`, κ = 1.7, δ = −0.6, 1 MW per species. Same measured radial-slope start as the [drift test](../drift/README.md), 8.001236 → 10.001199 µs. We compare electron density at binormal mode k11 on 24 cells. This is a short, near-Nyquist growth test, not a cold start or a turbulence benchmark. The fluid computes its potential from evolving charge at every stage. No kinetic measurements enter after initialization.

## Where the error appears

Each cell has its own polynomial. Evaluate the k11 binormal slope on the left and right radial faces of x0 and x1. The two values at the shared face account for **95.4%** of the four squared norms at the start. At 10 µs they account for **96.7% in Gkeyll, 50.4% in the fluid**. Across all nine fluid variants and both timesteps the range is only 49.1–54.8%. This is a post hoc comparison of four traces, not a fraction of plasma energy or a measured flux.

![Two radial cells, four traces. The kinetic slopes peak on both sides of the interface.](radial.png)

Two coefficients explain 88.2% of the baseline squared slope error. The **common y** coefficient is the sum of the cells’ binormal slopes divided by √2. The **opposite xy** coefficient is the difference of their radial variations in that slope, also divided by √2. When they align, the facing values reinforce one another and the far values shrink. The kinetic cosine between these two components stays near +0.98. The fluid ends at +0.24.

| k11 component | Gkeyll gain | Fluid gain | Fluid amplitude / Gkeyll | Share of squared slope error |
|---|---:|---:|---:|---:|
| Common y | 156.42× | 97.04× | 62.0% | 44.8% |
| Opposite xy | 143.31× | 13.45× | 9.4% | 43.4% |
| All four slopes, both cells | 155.19× | 83.20× | 53.6% | 100% |

[Radial structure](radial.csv) · [Face values](faces.csv) · [Components](components.csv) · [Gains](channels.csv). The tables above and below use the 2,000-step runs. All decisions require both 1,000 and 2,000 steps.

## What the interventions changed

We reduced one contribution to the **electron density slope rate** by 10% at x0 and x1. The change moves particles between paired binormal sites inside each cell. It preserves their sum at that instant and compensates electric work. It does not impose a new potential, change the intercell transfer or explicitly alter ions. Subsequent fields and fluxes can change. Each intervention acts on every binormal mode, not just k11.

**0/8 changes passed the recovery test.** We required at least 10% relative improvement in the full slope error, a smaller paired mean error and whole-mode gain within a factor two of Gkeyll. The strongest response went the wrong way. Reducing mean electric drift (A) moved the slope by 19.8% of the kinetic norm but **increased error by 7.6%** relative to baseline. It cut whole-mode growth below half the kinetic gain. Reducing streaming (V) raised growth and gave the best slope error, but improved it by only 1.19% relative.

![Slope movement, slope error and whole k11 gain for each intervention](panel.png)

| Reduced term | Slope movement vs N | Slope error | Paired mean error | Whole gain | Signed cosine |
|---|---:|---:|---:|---:|---:|
| N · none | — | 74.92% | 69.51% | 100.62× | .7136 |
| A · mean binormal drift | 19.775% | 80.62% | 74.26% | 69.43× | .7073 |
| D · fluctuating binormal drift on mean density | 0.00016% | 74.92% | 69.51% | 100.62× | .7136 |
| I · first radial face drive | 2.041% | 74.74% | 69.49% | 100.17× | .7139 |
| O · second radial face drive | 0.372% | 74.92% | 69.57% | 100.73× | .7129 |
| V · parallel streaming | 9.728% | 74.02% | 68.95% | 116.21× | .7195 |
| X · radial penalty | 0.279% | 75.03% | 69.57% | 100.64× | .7129 |
| Y · binormal penalty | 0.873% | 74.85% | 68.85% | 99.96× | .7206 |
| Z · parallel penalty | 0.166% | 74.89% | 69.51% | 100.67× | .7135 |
| Gkeyll | — | 0 | 0 | 147.90× | 1 |

A was the only material response, 2.032× and 2.033× the next largest (V). All 18 fluid endpoints still put the most k11 power in x1, not x0. **0/9 variants** beat the unchanged seed’s signed cosine (.9283). The most accurate paired mean (Y) still missed the radial winner. [Scores](scores.csv) · [Decisions](decisions.csv) · [Response decomposition](response.csv).

## Two leads, not fixes

1. **The slope rate depends on the radial density shape.** Replacing just the radial x coefficient with Gkeyll’s at the endpoint lowers error in the opposite xy mean-drift rate from 94.7% to 20.5%. Replacing just the cell mean instead lowers the common y rate error from 72.3% to 26.0% and barely affects opposite xy. [Static test](MECHANISM.md#which-coefficients-drive-the-rates).
2. **Both fluid field maps miss a feature of Gkeyll’s connection.** Projecting the shifted upper potential onto each receiving polynomial reproduces Gkeyll’s lower k11 trace to within 6 × 10⁻⁸ relative error using the measured upper trace. Shared-node interpolation misses by 89%. Using native charge in the fluid field solve instead leaves 23% error even with projection. The discrepancy is real, but the receiving parallel cell contains only 2.8% of the baseline squared slope error. [Connection test](CONNECTION.md).

Neither diagnostic changed a trajectory. **Next test:** track the radial x coefficient together with xy, and compare the two field maps dynamically without changing the plasma connection. Check the original spurious k4 mode separately. No such run here.

## Reliability

All 18 runs passed full and active screens. All 27,000 steps completed. No inner pressure intervention, retry, refusal or timeout. Outer limiting did occur. Both N controls replicated archived growth to better than 2 × 10⁻¹² relative. Maximum integrated slope discrepancy 3.71 × 10⁻¹² relative. Independent reductions agreed; [checks and limits](REPRODUCE.md). These are repeated numerical contrasts against **one** kinetic reference, not 18 independent cases. They do not establish a physical instability, autonomous recovery, long-time transport or the required number of velocity moments.

Gkeyll TCV scan: Antoine C. D. Hoffmann, Manaure Francisquez, Tess N. Bernard, Ammar Hakim, Gregory W. Hammett and the Gkeyll team. [Dataset](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff).
