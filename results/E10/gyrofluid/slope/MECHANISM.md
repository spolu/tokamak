# What sets the binormal slope?

[Result](README.md) · [Frozen tests](PLAN.md) · [Scoring](SCORING.md) · [Field connection](CONNECTION.md) · [Reproduction](REPRODUCE.md)

**Mean electric advection builds the modeled slope; parallel streaming opposes much of that growth.** This statement concerns the projection on the final fluid slope, not dissipation or a unique physical cause. Neither isolated 10% change restores the spatial shape of the kinetic wave.

## Integrated rates

For each SSPRK3 stage the [ledger](../../../../e1/gyrofluid/slope/odd.hpp) records the contributions to electron density at the eight Gauss sites of each cell in x0 and x1. It applies the odd transfer before solving for the potential rate. The code commits a step only after all three proposals pass. The Fourier transform operates on the cell mean and four binormal half-differences. The latter span y, xy, yz and xyz. We retain all 16 parallel cells and use no fitted phase or amplitude.

For an integrated vector $h$ the signed coefficient along $t$ is $t^*h/\|t\|^2$. The real part measures alignment, the imaginary part measures the 90° component. The table uses the **final fluid slope** as target. Size instead divides the contribution norm by the **kinetic slope** norm. These are not shares that must fall between zero and one.

| Original N, 2,000 steps | Size | Real | Imaginary |
|---|---:|---:|---:|
| Mean binormal drift | .8185 | +1.3604 | +.0840 |
| Fluctuating binormal drift on mean density | .000020 | +.000017 | +.000001 |
| First radial face drive | .3656 | +.0555 | +.0046 |
| Second radial face drive | .0537 | +.0041 | +.0005 |
| Parallel streaming | .4639 | −.3389 | +.0177 |
| Radial jump penalty | .0602 | −.0207 | +.0033 |
| Binormal jump penalty | .1290 | +.0283 | −.1026 |
| Parallel jump penalty | .1966 | −.0106 | +.0021 |
| Other electric terms, including radial volume | .3816 | −.0647 | −.0050 |
| Magnetic drift | .0249 | −.0185 | +.0001 |
| Loss and source | .0086 | −.0016 | +.0002 |
| Total change | .5326 | +.9934 | +.0051 |

The initial wave supplies the rest. The same total projected on the **kinetic increment** is only +.3595 + .1477i. The fluid budget closes; it does not reproduce the kinetic evolution. For example, the parallel penalty has the largest initial norm among the tested processes, yet reducing it moves the endpoint by only .166% of the kinetic norm. [Integrated groups](processes.csv) · [All terms and error projections](terms.csv) · [Reconstructed changes](history.csv).

Volume and surface terms can almost cancel. For D the two norms are each 1.654 times the kinetic slope norm, but their vector sum has relative size 0.0000202. For parallel streaming the two norms are 4.27 and 4.28; the sum has size .464. Adding their magnitudes would misidentify both effects.

## The evolving response differs from the direct edit

At each paired clock write the slope difference between a changed trajectory and N as the added transfer integrated on the changed trajectory plus the change in all original rates. No measured field enters these integrals.

| Change | Direct edit | Change in remaining rates | Net movement | Direct · net cosine |
|---|---:|---:|---:|---:|
| A · mean drift | 5.91% | 14.90% | 19.77% | .872 |
| V · streaming | 5.41% | 8.53% | 9.73% | .486 |
| I · first face | 3.64% | 2.26% | 2.04% | .828 |
| Y · binormal penalty | 1.29% | 1.24% | .87% | .386 |
| Z · parallel penalty | 2.16% | 2.02% | .17% | .833 |

All three sizes divide by the kinetic slope norm. These are vectors, so their norms do not add. For A the endpoint moves **3.34×** as far as the direct transfer alone. For V the direct transfer projects **positively** on the original error (+.0073), but the net change projects negatively (−.0203). The overall improvement depends on the evolving response. The residual includes changes in fields, density, energy and every other coupled rate; it is not a charge-only estimate. [All responses](response.csv).

The previous [first-face experiment](../flux/README.md) changed a common numerical flux for all moments of both species. Here I changes only the y-odd electron density rate **after** that flux is lifted, with compensating energy work. The small response here does not contradict the nearly tenfold amplification there.

## The lost radial shape

This section and the rate substitutions below are [post hoc](ORIGIN.md). At each parallel cell average over its two z nodes, not over the 16 cells. The x polynomial of the k11 y slope is $s_i+\sqrt3\,\xi b_i$ in cell $i$, with $s_i$ the y coefficient, $b_i$ the xy coefficient, and $\xi=\pm1$ at the two radial faces. The average of the two slopes at the first interior face is

$$\frac{s_0+s_1+\sqrt3(b_0-b_1)}{2}=\frac{s_c+\sqrt3 b_d}{\sqrt2}.$$

At the two far faces the corresponding average has a **minus** sign. When $s_c$ and $\sqrt3 b_d$ align and have similar norm, the two facing slopes reinforce while the far average nearly cancels. In the kinetic data this relation is already present at 8 µs. It is not a pattern that the fluid must create from noise.

| Diagnostic | Both at 8 µs | Gkeyll at 10 µs | Fluid N at 10 µs |
|---|---:|---:|---:|
| Norm of √3 opposite xy / norm of common y | 1.243 | 1.139 | .172 |
| Signed cosine between those components | .980 | .984 | .244 |
| Angle of opposite xy relative to common y | +2.59° | +2.48° | +45.03° |
| Facing share of four squared slope traces | 95.41% | 96.74% | 50.35% |
| Facing share for the binormal mean | 96.84% | 97.63% | 72.16% |

The facing share sums the **two separate squared norms**, not the squared average. Facing slopes agree in sign (kinetic cosine +.925), whereas the two binormal means nearly oppose (−.938). Small averages alone would hide large signals. The fluid loses concentration in both parities. It retains only 9.39% of the kinetic opposite xy amplitude; no arm retains more than 10.3%. [Protocol](TRACE.md) · [Radial table](radial.csv) · [Individual traces](faces.csv) · [Component gains](channels.csv).

The [resolved ledger](projected.csv) shows how the two missing components differ. In the fine N run, project onto each component’s **own kinetic increment**:

| Signed real projection | Common y | Opposite xy |
|---|---:|---:|
| Mean binormal drift | +.56473 | +.08077 |
| Parallel streaming | −.05319 | −.04172 |
| First radial face drive | <.00001 in magnitude | +.00023 |
| All three penalties | −.01710 | +.00010 |
| All terms | +.48544 | +.03971 |

The first interface is where the shape is most visible, not necessarily where a direct forcing term is largest. The opposite xy mode barely grows in the kinetic direction even though it starts with the right phase pattern (persistence cosine .959). This ledger measures only the fluid side.

## Which coefficients drive the rates?

For one radial and parallel Gauss site let $m$ and $s$ be the even and odd k11 density coefficients in y. Write $v$ for the y-cell mean of the binormal electric velocity. Here it is constant between the two y sites. With $\theta=2\pi\,11/24$, the central mean-advection terms are

$$\dot m=-v[i\sin\theta\,m+\sqrt3(1-\cos\theta)s]/\Delta y,$$

$$\dot s=v[\sqrt3(1-\cos\theta)m+3i\sin\theta\,s]/\Delta y.$$

Near the grid limit the off-diagonal multiplier is 3.405, compared with .259 and .776 on the diagonals. The slope strongly affects the cell-mean rate, **and the mean strongly affects the slope rate**. The first direction explained the [previous diagnostic](../drift/MECHANISM.md); it did not establish the slope as the original cause. Radial velocity differences also mix the common and opposite channels.

![The mean and radial coefficients affect different parts of the slope rate](rates.png)

Use the unmodified fluid stencil throughout, with the native density and potential defining the reference rate. At the fine N endpoint, substituting only the k11 cell mean cuts the common y rate error from **72.30% to 25.99%**. Substituting only x cuts the opposite xy rate error from **94.75% to 20.52%**. The cross effects are small. Using native velocity as well gives **6.97% and 8.15%**, respectively. Replacing all y-odd coefficients alone makes both errors worse. These are isolated terms, not full slope derivatives. [Substitutions](replacements.csv).

A [second check](JUMP.md) writes the slope term as proportional to the mismatch from a continuous y polynomial. The common density after averaging over x,z nodes has a slope/mean ratio 4.54 and relative angle +90.07° in Gkeyll, close to the continuous relation’s 4.39 and +90°. But the normalized defect is .383 even after averaging and **.961** over all four lines; N gives .936 and .953. A small averaged jump does not justify imposing continuity pointwise. [Jumps](jumps.csv) · [Crosses](crosses.csv) · [Identity checks](identity.csv).

These diagnostics use two endpoint packets. They do not measure an integrated kinetic flux, justify overwriting density coefficients in evolution, or prove that adding a velocity moment would repair the radial dynamics.
