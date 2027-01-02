# Which terms separate x0 and x1?

[Main result](README.md) · [Frozen tests](PLAN.md) · [Projections](SCORING.md) · [Two-cell diagnostic](PAIR.md)

**The fluctuating electric field supplies more, not less, along the measured growth direction at x0.** The baseline loses that advantage mainly in advection by the mean electric drift and in the numerical penalty. The first is a promising target for a dynamical test, not yet a demonstrated cause.

## Signed changes over the full interval

For each cell, take the electron density k11 coefficient over the 16 parallel positions. Project each integrated fluid contribution onto the observed Gkeyll change and divide by the squared norm of that change. A total of +1 would reproduce the component along the measured change, not necessarily the perpendicular component. The right pair of columns uses the final fluid wave as the direction and normalization instead. Its total differs from one by the projected starting wave.

| Baseline N, 2,000 steps | Along Gkeyll change x0 | x1 | Along final fluid wave x0 | x1 |
|---|---:|---:|---:|---:|
| Fluctuating electric drift × mean density | +1.773 | +1.047 | +3.474 | +1.424 |
| Mean electric drift × density | −1.008 | −0.134 | −1.342 | −0.170 |
| Product of fluctuations | +0.0005 | −0.0005 | +0.0006 | −0.0006 |
| Jump penalty | −0.409 | −0.184 | −0.799 | −0.175 |
| Parallel streaming | −0.052 | −0.051 | −0.338 | −0.099 |
| Magnetic drifts | +0.006 | +0.009 | −0.0003 | +0.017 |
| Inner loss and prescribed sources | −0.0007 | 0 | −0.0013 | 0 |
| **Total** | **+0.309** | **+0.686** | **+0.993** | **+0.996** |

In units of each cell’s own measured change, x0 starts with a **+0.726** advantage from the fluctuating field. Mean electric advection costs it **0.875** more than x1, and the penalty costs another **0.225**. The binormal mean-flow term alone is −1.008 vs −0.136. Streaming is almost identical on this projection. An opposing signed term can reflect a phase change rather than dissipation. Neither the absolute amplitudes nor the projection axes are shared between the two cells.

The [directional plot](balance.png) groups the same terms by spatial direction, not by process. Radial and binormal include their corresponding penalties. Parallel means all z terms, not just streaming. At 1,000 steps the totals along Gkeyll are +0.309 and +0.686 again. The perpendicular, imaginary parts are +0.285 and +0.314 at 2,000 steps. The [full table](terms.csv) retains both parts and both timesteps.

## What the interventions establish

The first interface alone contributes +7.790 and +8.181 along the two measured changes through fluctuating electric drift on the mean density. Opposite transfers reinforce opposite waves. A small perturbation of a large term can matter after cancellation. At the common initial state, changing this product adds +1.294 and +1.752 µs⁻¹ to the respective instantaneous signed amplitude rates. The full rates change from −0.227 and −0.286 to +1.067 and +1.466 µs⁻¹. The integrated gains do **not** follow from exponentiating those initial rates.

The first-face change I addresses **27.7%** of the x0 share discrepancy; M addresses **36.8%**, the largest of the seven changes. Neither reaches 50%. The radial interaction X−I−O+N is −0.234 percentage point at both steps. Adding the y product to X gives M−X−Y+N of +0.036 point. The first interface accounts for most of the radial product sensitivity, not the whole kinetic error. [Endpoint scores](scores.csv) · [Interactions](interactions.csv).

The [paired error decomposition](effects.csv) uses the **two evolving states**. For I, squared relative error increases by 34.01, of which the added product term on the I trajectory contributes 21.83. Changes to other terms are large and cancel. That is not the effect of applying the same term to fixed N states. The directly observed whole-run effect, not this partition, is the intervention result.

## Why an interface transfer does not set the winner on its own

A single flux leaves one cell and enters the next. With the solver’s nodal Jacobian weights the two lifts cancel in their sum. For the unweighted diagnostic, the norm of the common part of the integrated x0/x1 fluctuating-field drive is less than **10⁻⁶** of its opposite part in every run. The same flux can still change the common part indirectly by changing subsequent fields, velocities and other fluxes.

For the [post hoc split](PAIR.md), let $c$ be the common channel, $d$ the opposite channel and $P=\|c\|^2+\|d\|^2$ at the endpoint. Holding final $d$ fixed, the contribution of any change $h_c$ in the common channel to the inner-share bias is $\operatorname{Re}(d^*h_c)/P$. The initial common channel contributes separately. Baseline, 2,000 steps:

| Contribution to x0 share minus ½, among the two cells | Value |
|---|---:|
| Initial common channel | +0.0011 |
| Fluctuating drift × mean density, all directions | +0.4790 |
| Mean drift × density | −0.4766 |
| Jump penalty | −0.1745 |
| Parallel streaming | −0.0823 |
| Remaining terms | −0.0083 |
| **Final bias** | **−0.2617** |

Within the first drift row, the second radial interface contributes +1.509, binormal drift −1.110 and the first radial interface −0.000011. The large terms nearly cancel against other directions and mean advection. Expanding the opposite channel at fixed final common channel gives a different accounting of the **same** bias. Do not add these two descriptions.

A separate telescoping allocation of the share change, from 64.44% to 23.83%, depends on how one groups time. For example, attributing the change to the x0/x1 fluctuating drift gives −3.67 using one interval and +2.05 using ten subdivisions. The binormal mean-flow term stays negative in all four groupings. The total is always −0.4061. No unique causal percentage follows from a projection. [All partitions](channels.csv) · [Reconstructed history](progress.csv).

## Location is not wave recovery

The common and opposite channels in baseline N have cosines **0.017 and 0.780** with Gkeyll, respectively. Their phases relative to the reference differ by about 88° and 30°. Even the best common-channel cosine among these arms is only 0.217. In the baseline, replacing the whole opposite vector perfectly while keeping the common vector fixed leaves a relative pair error of at least **0.283**, and still selects x1. The endpoint swap does not constrain how a physical intervention can change both channels.

The [Jacobian-weighted check](pair.csv) uses the same fluid quadrature on the native and modeled polynomials. Kinetic x0 share within the pair is 52.97% and baseline share is 22.33%. The kinetic common part alone restores the x0 majority in every swap (50.65–63.80%); the kinetic opposite part alone never does (15.51–38.96%). These are comparisons of moments at two times. They cannot identify missing kinetic terms without a native time-resolved budget.
