# E10 · Removing numerical transfer weakens the wave

**The solver depends on a numerical effect for much of the k11 growth it gets right.** Removing the varying speed × background density jump at the first interior radial face cuts the amplitude gain from **100.4× to 24.2×**. Gkeyll gives **147.9×**. Phase improves by 5.7°, but the wrong radial cell still wins. The two radial coefficients move farther from Gkeyll. A second rule that retains a scalar speed bound gives the same qualitative result.

One inspected NT training case (`00194`, κ 1.7, δ −0.60, 1 MW per species), four moments per species, Ny 24. The 8.001236 → 10.001199 µs forecast starts with the measured radial-slope contrast. No subsequent Gkeyll values or neural predictions enter the solver. This is a startup instability test, not a result on sustained turbulence, shaping or generalization.

[Plan](PLAN.md) · [Preflight](START.md) · [Mechanism](MECHANISM.md) · [Limits and checks](CHECKS.md) · [Reproduce](REPRODUCE.md)

## What the interventions changed

P is the [projected field control](../projected/README.md). X removes only the varying numerical speed acting on the mean density jump. At a fixed state it preserves the mean face flux and the full local damping of wave jumps. M instead takes the maximum speed over y for all four electron components. M removes speed mixing but also changes dissipation and mean transfer. N repeats the shared-node field control. No change to other faces, ion flux, prescribed sources or pressure treatment.

| At 10 µs, fine step | k11 gain | Relative phase | Signed cosine | x0 power share | Joint slope error |
|---|---:|---:|---:|---:|---:|
| Gkeyll | 147.90× | 0° | 1 | 53.72% | 0 |
| N · shared nodes | 100.62× | −31.38° | .714 | 23.43% | 95.64% |
| P · projected | 100.39× | −31.44° | .713 | 23.42% | 95.63% |
| **X · remove transfer** | **24.16×** | **−25.72°** | **.777** | **21.26%** | **100.93%** |
| M · maximum speed | 21.47× | −25.12° | .782 | 21.63% | 100.85% |

Gain, phase, cosine and x0 share use the whole k11 wave of electron **cell means**. Phase is Gkeyll relative to the forecast. Share is the fraction of that wave’s squared norm in the innermost cell. Joint error compares common radial slope A and opposite radial–binormal slope B on the first two cells. A zero prediction would have 100% joint error. No fitted alignment. [Scores](scores.csv) · [Kinetic location](../flux/scores.csv) · [Modes](modes.csv).

![Growth, phase and radial mismatch](response.png)

**Neither change passed the primary test at either timestep.** X moves the joint vector by 14.23% of the Gkeyll norm, but raises the paired-mean error from 69.58% to 87.84% and the full binormal slope error from 75.00% to 90.96%. M raises them to 89.05% and 91.88%. All four variants peak at x1, not x0. None beats simply retaining the initial wave’s signed cosine of .928. The coarse gains are 100.59×, 100.37×, 24.18× and 21.48× respectively. [Paired contrasts](contrasts.csv) · [Decisions](decisions.csv).

## The change begins early

At 8.2 µs the common radial slope has fallen to 47% of its starting amplitude in P, **27% in X and 24% in M**. B still holds 104–107%. At 10 µs the two facing traces carry 96.74% of the squared kinetic binormal slope traces, but only 50.32% in P, 34.68% in X and 35.38% in M. There are no kinetic samples inside the interval. [History](history.csv) · [Radial traces](radial.csv).

![Common radial slope and binormal concentration](timing.png)

X does restore the sign of the instantaneous A→B exchange at the endpoint. Its +0.102/µs is only **4.2%** of +2.413/µs obtained by applying the same fluid stencil to measured Gkeyll fields. P gives −0.767/µs and M −0.141/µs. This is neither a measured kinetic derivative nor recovery of the coupled wave. [Exchange](exchange.csv).

## The numerical mechanism

The first-face penalty adds k11 density power in **every one of ten accepted time bins at both timesteps** in P. It subtracts power in all 20 in X and M. Its direct contribution in P is +16.8% of the model’s increase in the two-cell J-weighted k11 squared norm. That accounting ratio cannot predict the 4.15-fold drop in whole-wave amplitude gain after intervention.

Why? A single face transfer cancels in the continuous electrostatic source. But the drift on the two sides differs. Mean binormal advection converts some of that density pattern into a nonzero electron contribution to the source. By 10 µs **73.1% of the squared X−P density change cannot be represented by any direct first-face lift**. The [mechanism report](MECHANISM.md) derives that distinction and checks the accumulated terms. It does not identify a missing kinetic flux.

## Decision

**Do not adopt X or M as a closure.** X violates the pointwise speed test at some sites. M avoids that problem, but produces a small, sign-independent background response proportional to the absolute seed in the two probes. Both pass the short signed k4 guard. Neither restores k11. [Numerical checks](CHECKS.md).

The next discriminating measurement would be the **native kinetic density and charge budgets at this interface**, including adjacent volume terms and the parallel connection. Those rates are not in the two endpoint packets. Without them, we cannot tell whether Gkeyll has a similar numerical transfer or the fluid solver relies on it to compensate for missing dynamics.

40/40 runs passed both physical screens. 100,000 accepted updates. 465 regression tests. All compute resources deleted after private archive verification. Incremental net cost €0.1873; cumulative gyrofluid compute and associated scoped charges €151.4995 (US$160.54 at 1.0597), excluding storage, transfer and tax. No additional runs.

Reference: Antoine C. D. Hoffmann and the Gkeyll team, [TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) and [paper](https://doi.org/10.1088/1741-4326/ae4eff).
