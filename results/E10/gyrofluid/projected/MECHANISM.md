# The radial slope falls first. Later, the transfer reverses.

[Result](README.md) · [Shape convention](SHAPE.md) · [Early rates](BINS.md) · [Exchange](EXCHANGE.md) · [Coefficient swaps](SIGN.md) · [Numerical penalty](NUMERICS.md)

The controlled intervention was the field connection. The following calculations use saved coefficients and integrated rates from those same four measured trajectories. The shape calculation was specified during integration. The early-bin, exchange, sign and penalty checks followed inspection. None changes the primary outcome.

## 1 · The two slopes separate within three bins

For each k11 electron-density coefficient u, write $u_c=(u_0+u_1)/\sqrt2$ and $u_d=(u_0-u_1)/\sqrt2$ across the first two radial cells. Let $A=x_c$ and $B=xy_d$. A is the shared radial tilt. B is the opposite radial tilt of the binormal slope. Both are vectors over 16 parallel cells. They are **spatial coefficients**, not additional velocity moments.

For the cell means the four radial traces are $1_i\pm\sqrt3 x_i$, where $1_i$ denotes the constant coefficient. For the binormal slopes they are $y_i\pm\sqrt3 xy_i$. The facing fraction adds the squared norms of x0’s right and x1’s left traces and divides by the sum over all four. This is not the fraction of total plasma energy or a measured flux.

| P, 2,000 steps | A gain | B gain | Facing, means | Facing, slopes |
|---|---:|---:|---:|---:|
| 8.0 µs | 1 | 1 | 96.84% | 95.41% |
| 8.2 µs | .469 | 1.069 | 82.81% | 94.79% |
| 8.4 µs | ≈.71 | ≈.90 | 78.41% | 81.08% |
| 8.6 µs | ≈1.20 | ≈.89 | 83.83% | 67.60% |
| 10.0 µs | 23.32 | 13.42 | 72.19% | 50.32% |
| Gkeyll, 10.0 µs | 137.32 | 143.31 | 97.63% | 96.74% |

Both maps at both steps first fall below .90 in bin 1 for the mean and bin 2 for the slope. The slope falls below .75 in bin 3, the mean in bin 10. At 8.2 µs, P’s $\sqrt3\|A\|/\|1_d\|$ has fallen from 1.176 to .494. The corresponding slope ratio $\sqrt3\|B\|/\|y_c\|$ is still .953 with signed cosine .993. At 10 µs that ratio is .172 and the cosine .243, versus 1.139 and .984 kinetically. Both amplitude and alignment matter. [History](history.csv) · [Shape](shape.csv) · [Traces](faces.csv) · [Endpoint geometry](radial.csv).

The timing describes **only the fluid**. The first bin includes outer limiting, which began about .075 µs after initialization. The absence of inner repair does not exclude other numerical effects.

## 2 · What removes joint power in the first bin?

Let $U=(A,B)$ and $P=\|U\|^2$. For a bin going from L to H and a contribution h to $U_H-U_L$, use $\Re[(U_H+U_L)^*h]/P_L$. These numbers add to the observed fractional power change. They do not predict what removing a term would do to subsequent states.

| First 0.2 µs · projected map, fine | A contribution | B contribution | Joint |
|---|---:|---:|---:|
| Parallel streaming | −.1421 | −.0889 | **−.2311** |
| Binormal jump penalty | −.1761 | +.0014 | **−.1747** |
| Perpendicular fluctuating drive on mean density | −.0684 | +.0006 | −.0678 |
| Parallel jump penalty | −.0083 | −.0443 | −.0526 |
| Mean binormal advection | −.2464 | +.1965 | −.0499 |
| Second radial jump penalty | −.0074 | −.0097 | −.0171 |
| First radial jump penalty | +.1234 | −.0001 | **+.1233** |
| **Total, including remaining terms** | **−.5262** | **+.0463** | **−.4799** |

Mean binormal advection makes the largest negative entry in the A column but a large positive entry in B. **Streaming and the binormal jump penalty are the two largest net losses** after grouping perpendicular electric drive. They sum to −.406 of starting joint power. The first radial penalty offsets part of the loss. In the next bin that penalty contributes +.741 against a net +.148. Its sign is positive in all 40 measured bins. [Common units](joint.csv) · [Separate mode units](early.csv) · [Bin gains](progress.csv).

At the initial instant the N common x electric-drive contributions along the starting wave are −68.09/µs from radial volume, +66.99 from the first face, +4.62 from the second face and −3.87 from binormal transport. Together they give **−.341/µs**, versus −4.79/µs for the entire RHS. Their vector sum has only .235% of the sum of their norms. For P the signed sum is −.296/µs. Replacing both potential and mean density by the original frame-4 values on the same stencil still gives −.278/µs. Replacing density alone in N gives −.321/µs; replacing just x2 gives −.322/µs. The initial density contrast alone does not explain the sign. [Four terms and substitutions](instant.csv).

A different projection answers a different question. Along the **full kinetic increment**, N’s integrated radial volume and first face give −22.75 and +21.63 for A, yet the entire fluid response gives +.051. For B, mean advection gives +.081 and streaming −.042 against a net +.040. Large signed numbers cancel. [Processes](processes.csv) · [Individual terms](terms.csv).

## 3 · Why the exchange changes direction

![Signed cross transfer from common x to opposite xy, including single-input replacements](exchange.png)

Use the model’s central mean-advection stencil. At a fixed parallel cell let $v_i$ be the binormal electric velocity in radial cell i, averaged over y cells and Gauss sites. Let $\theta=2\pi\,11/24$. With velocity in sound-speed units and time in µs, the cross terms are

$$
\Omega=10^{-6}c_s\frac{\sqrt3(1-\cos\theta)}{\Delta y}\frac{v_0-v_1}{2},\qquad
\dot A\big|_B=-\Omega B,\quad \dot B\big|_A=\Omega A.
$$

The y-odd part of the mean velocity is zero to roundoff on these snapshots. The [full matrix](../../../../e1/gyrofluid/projected/modes.hpp) also contains the y derivative’s imaginary diagonal and couplings to other spatial coefficients. The displayed pair is skew: it transfers power without changing the instantaneous sum. Its rate into B in joint-power units is

$$
T=2\sum_z\Omega(z)\Re[B(z)^*A(z)]/P.
$$

| Input to the same stencil | A/B signed cosine | T into B, per µs |
|---|---:|---:|
| Gkeyll, 8 µs | −.834 | +1.934 |
| P, 8 µs | −.834 | +1.965 |
| Gkeyll, 10 µs | −.838 | **+2.413** |
| N, 10 µs | +.326 | **−.770** |
| P, 10 µs | +.325 | **−.767** |

**The differential velocity does not change sign.** Ω stays negative at all 16 parallel sites in all ten snapshot comparisons. At 10 µs, the action into B is positive at 14 sites on measured fields but only three in P. Only the fluid loses the near-opposition of the two density patterns between the observed endpoints. This is the Gkeyll state evaluated on the fluid stencil, **not** an observed kinetic time derivative.

With P’s density coefficients held fixed, the measured velocity leaves T negative (−.847/µs). Replacing A alone nearly cancels it (+.016), as does B alone (−.013). Replacing both with P’s velocity gives +2.610. Each substitution uses its own pair power. The sign error points to the **relative density pattern**, not a reversal of the electric drift. [All crosses](crosses.csv) · [Velocity ranges](exchange.csv).

The full accepted mean-advection increment into B also includes other channels. For fine P the A → B term has norm .399 times the kinetic B increment; all mean-advection inputs combined give .262. The reverse B → A term has norm .109 times the kinetic A increment versus .129 combined. The small final change of P vs N is not explained by subtracting an isolated contribution. [Matrix columns](coupling.csv) · [Sums](links.csv) · [P minus N](changes.csv).

## 4 · Bounds on interpretation

- Exact skew symmetry holds at an instant. Dotting the integrated cross rate into the midpoint of a finite bin leaves a residual (−.032 of starting joint power in P’s first bin). It is **not** an instantaneous sink. Across all sixteen channels the instantaneous normalized mean-advection power rate is below 2.0 × 10⁻¹²/µs in magnitude.
- Allocating the **facing fraction** rather than squared amplitude uses the [symmetric ratio identity](SHAPE.md). Over one, two, five and ten bins, the N fine slope allocation to streaming stays negative (−.071, −.284, −.633, −.764). Mean advection changes sign (−.364, −.121, +.274, +.410). The total change is always −.451. [Allocations](allocations.csv) · [Ten-bin detail](bins.csv).
- The first radial penalty has a positive signed contribution in both the early drop and later growth. Its [varying speed](NUMERICS.md) deserves a controlled test. This ledger does not establish that it caused the phase reversal or that removing it would help.
