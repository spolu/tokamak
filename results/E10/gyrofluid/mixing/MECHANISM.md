# How an invisible face transfer reaches the field equation

[Experiment](README.md) · [Power test](POWER.md) · [Projection](VISIBLE.md) · [Electron load](LOAD.md) · [Drift decomposition](SHEAR.md).

The first interface supplies k11 density power in the control. Removing the supply strongly reduces growth. But it does **not** act as a direct potential source. The distinction is between a jump in discontinuous plasma variables and the continuous test functions used by the electrostatic solve.

## 1. The transfer reverses in motion

Write the density jump as D = d + r, with d the mean over y at fixed z and tangential Gauss bits. Write the nonnegative numerical speed as λ = λ̄ + λ′. The original flux, before shared scaling, is

    λD = λ̄D + λ′d + λ′r.

P keeps all three. X deletes λ′d. M uses max(λ) D instead. Speeds, jumps and both lifts come from the current stage. No special treatment of k11. The quantity below is **electron density squared**, summed over the first two cells, all z and eight J-weighted Gauss sites at k11. It is not thermal energy or the unweighted cell-mean amplitude in the primary test.

| Fine step | P | X | M |
|---|---:|---:|---:|
| Instantaneous actual penalty at 8 µs, /µs | −.033 | −.654 | −.655 |
| Original rule on each final state, /µs | +.293 | +.732 | +.810 |
| **Applied rule on each final state, /µs** | **+.293** | **−.083** | **−.087** |
| Net squared-norm increase, in starting units | 7,843.81 | 475.26 | 368.79 |
| Applied penalty integral, same units | +1,320.49 | −11.11 | −9.02 |
| Integral / own net increase | +16.83% | −2.34% | −2.45% |

In P, mean-speed damping contributes −175.96, the background term +1,531.20 and their remaining product −34.75. Subtracting the background term **on P’s path** would leave −210.71. The actual X path gives −11.11. The altered state matters. The instantaneous penalty is initially negative even in P; the **integral** over the first 0.2 µs is already positive. [Instantaneous rates](instant.csv) · [Integrated actions](transfer.csv) · [Observed changes](changes.csv).

![Applied and hypothetical rates along each path](transfer.png)

P reduces total squared density including the mean by 0.1176% of the starting total through this penalty alone. The combined nonzero contribution is positive, +2.20 × 10⁻⁷ of the same starting total. X and M give negative contributions to both. The large relative k11 effect and the tiny total effect are compatible because k11 starts at just 8.00 × 10⁻¹¹ of total power. The [preflight argument](START.md) proves dissipation for X in aggregate, not separately for each y cell or harmonic.

## 2. Most of the final change is not a direct flux lift

At each tangential site T takes the right trace of x0 minus the left trace of x1. With W the diagonal nodal Jacobian, every scalar change at this face lifts along W⁻¹T*. The continuous field solver assembles a load against nodal hats. For a test h shared across this face,

    h* W (W⁻¹T*) = (T h)* = 0.

The one-sided electrostatic end map is applied **after** that assembly. A discontinuous returned potential can affect the work test without changing this cancellation. First-face electric drive and jump penalty satisfy the [load cancellation](null.csv) at the origin and in all bins: maximum residual 1.65 × 10⁻¹² relative to the unassembled side loads.

Split any two-cell k11 vector into the W-orthogonal projection on these direct lifts and a remainder with zero trace jump. This is a geometric test. It does not say that the interface created all of the projected part, nor that the full remainder survives the field solve.

| Fine step at 10 µs | Direct fraction of squared norm | Fraction outside |
|---|---:|---:|
| Gkeyll electron density | 50.44% | 49.56% |
| P electron density error | 51.28% | 48.72% |
| X−P electron density change | 26.86% | **73.14%** |
| M−P electron density change | 26.21% | **73.79%** |
| X−P ion-minus-electron change | 31.08% | 68.92% |
| M−P ion-minus-electron change | 30.50% | 69.50% |

Even an arbitrary first-face correction at the P endpoint could only lower the relative full-polynomial density error from 77.53% to **54.11%**, holding the rest fixed. This is not a bound on a new evolving scheme. [Projection fractions](subspace.csv).

![Directly representable parts of kinetic fields, errors and changes](subspace.png)

A different accounting test projects the actual integrated rate changes on the final X−P displacement. The changed first penalty contributes +.2615 and all other terms +.7385. Isolating the direct rule change at fixed P gives +.2835; using fixed X gives +.1328. These are signed projections. Their denominators and meanings differ from the squared fractions above. For A and B alone the first penalty gives +2.602 and all other terms −1.602. Large cancellations make an interpretation as independent causal percentages untenable. [Path comparisons](paths.csv).

## 3. Differential drift breaks the cancellation

Consider the electron source assembled at radial node 1, the free node supported entirely by x0 and x1. The first face cancels there, but **a density pattern that cancels at one instant need not keep cancelling**. The cells move at different binormal velocities. Multiplying the two sides by different velocities before taking the binormal derivative produces a nonzero assembled load.

For radial Gauss coordinates ξ = ±1 write the y-even k11 density as mᵢ + sᵢ ξ and the zonal binormal velocity as vᵢ + bᵢ ξ. At fixed z Gauss layer the projection of this density onto the direct lift depends on the jump D. Its contribution to the assembled mean binormal advection is proportional to V D:

    D = m₀ − m₁ + √3 (s₀ + s₁)
    V = v₀ − v₁ + (2/√3) (b₀ + b₁).

An identical constant velocity on both sides gives zero. The velocity slope factor is 2/√3, not √3: the radial hat multiplies the drift at the Gauss sites. We recovered the integrated products twice, using different entries of the recorded mean-advection matrix. We did not multiply time-averaged drift by time-averaged density.

| Signed projection on each electron load change | P | X−P | M−P |
|---|---:|---:|---:|
| Velocity difference × density mean difference | +.8515 | +.8095 | +.8173 |
| Velocity difference × density slopes | +.2502 | +.3626 | +.3426 |
| Velocity slopes × both density parts | −.0005 | −.0005 | −.0005 |
| **Mean advection from direct-lift pattern** | **+1.1012** | **+1.1715** | **+1.1594** |
| Mean advection from remainder | +.4775 | +.3810 | +.3940 |
| **Total mean binormal advection** | **+1.5787** | **+1.5524** | **+1.5534** |
| Parallel streaming | −.5160 | −.5009 | −.5007 |
| All terms, including those not shown | +1 | +1 | +1 |

The first three lines sum to the fourth, not independent processes. At the coarse step the X−P direct-pattern projection is +1.1717. The main conversion comes from the **difference in cell velocities**, not from their radial slopes. This is consistent with the earlier [dynamic drift test](../drift/README.md). The calculation does not show which flux produced the pattern. It concerns only the electron part of one continuous source before mass inversion, not the net charge or potential. [Load accounting](load.csv) · [Shear split](shear.csv).

## 4. Apparent recovery of one sign is misleading

The common x and opposite xy coefficients exchange power through a skew pair. At 10 µs X has the same exchange sign as Gkeyll fields evaluated on this stencil. But its amplitude is weak. Across the interval the signed A→B transfer is +52.84 starting joint-power units in P, +.24 in X and −2.14 in M. The corresponding joint increases are +424.44, +36.53 and +23.22. The stage-wise skew pair redistributes but cannot change the instantaneous joint sum. [Power ledger](power.csv) · [Cross terms](changes.csv) · [Endpoint stencil](exchange.csv).

This explains why the sign of a single term is a poor target for closure fitting. The right sign can accompany a much weaker, less accurate wave.
