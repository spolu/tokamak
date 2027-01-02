# The first radial jump penalty feeds k11

[Result](README.md) · [Slope exchange](MECHANISM.md) · [Post hoc questions](SIGN.md) · [Speed split](PENALTY.md) · [Code](../../../../e1/gyrofluid/projected/penalty.py)

**A nonnegative Rusanov speed can damp total squared density while feeding an individual wave.** In this NT pilot, the electron-density penalty on the first shared radial face adds k11 power at 10 µs. Its y-mean speed alone would remove it at the same state. The difference comes mostly from the fluctuating electric drift in the speed bound acting on a large mean density jump.

![The three signed contributions to k11 and two checks on the electric part of the mean jump](penalty.png)

## What the sign means

At each tangential Gauss site let $D=n_{0,R}-n_{1,L}$ be the density jump from the two radial traces. The positive speed λ is the maximum of the [original electron characteristic bound](../../../../e1/gyrofluid/spatial/dg.hpp) at the four radial Gauss sites on both sides. The penalty transfer from x0 to x1 is proportional to λD. Testing the opposite lifts against the density gives a contribution to the rate of the two-cell Jacobian-weighted squared norm proportional to

$$-\sum_{y,z,\text{site}}\lambda D^2\leq 0.$$

At k11 the corresponding expression is instead proportional to

$$-\Re\sum_{z,\text{site}}\widehat D_{11}^*\,\widehat{(\lambda D)}_{11}.$$

The second Fourier coefficient is a **product**, not simply a speed times the k11 jump. Average over y cells at fixed parallel cell and tangential Gauss site. For nonzero k,

$$\widehat{(\lambda D)}_k=\bar\lambda\widehat D_k+\bar D\widehat\lambda_k+\widehat{(\lambda' D')}_k.$$

Only the first term must damp that mode. Primes denote departures from those averages. All rates below use the original model states; no numerical flux changed during integration.

## Matched snapshots

First-face contribution $\dot P_{11}/P_{11}$ per µs, where $P_{11}$ sums J-weighted squared electron density at k11 over both inner cells and all spatial tests. Fine timestep:

| Term | N · 8 µs | P · 8 µs | N · 10 µs | P · 10 µs |
|---|---:|---:|---:|---:|
| Mean speed × wave jump | −.6545 | −.6545 | −.1029 | −.1027 |
| Speed wave × mean jump | +.6242 | +.6218 | +.4194 | **+.4202** |
| Product of fluctuations | ≈0 | ≈0 | −.0250 | −.0249 |
| **Actual penalty** | **−.0303** | **−.0327** | **+.2915** | **+.2925** |

Across both maps and both timesteps the 10 µs rate lies between +.2910 and +.2926/µs (rounded). The sign agrees with an independent Fourier convolution and a direct face calculation. The instantaneous rate starts negative. The positive integrated-bin allocations below do not imply a positive rate at every stage.

At 10 µs in fine P, the RMS mean jump is **63.15 times** the k11 jump. The k11 amplitude of λ is only .878% of the RMS mean speed, but multiplying it by the mean jump produces a large signed action. Two checks separate the electric part:

- **Keep the winning site.** At the site that supplies the maximum, split the speed into absolute radial electric drift and the remaining curvature and magnetic terms. Their mean-jump contributions are +.4276 and −.0074/µs, adding to +.4202.
- **Recompute the maximum.** Replace only the electric drift at each candidate by its y-cell mean before taking the absolute value and maximum. The maximizing site changes at 13.7% of samples. The mean-jump contribution becomes −.00041/µs. This is not a change to the central electric flux or a dynamically tested speed rule.

[Speed terms](speed.csv) · [Direct and mean-speed lifts](penalty.csv). The effect depends on where the speed wave and jump align. A ratio of RMS amplitudes alone cannot predict its sign.

## Check the total, including the mean

The normalization now changes: all entries below use **the same total squared density**, including the y mean. Fine P, 10 µs:

| Part of the first-face action | Rate / total squared density per µs |
|---|---:|
| y mean | −4.96810 × 10⁻⁴ |
| k11 | +1.80758 × 10⁻⁷ |
| Other nonzero modes combined | +5.46951 × 10⁻⁷ |
| **All modes** | **−4.96082 × 10⁻⁴** |

The k11 share of the denominator is only 6.18 × 10⁻⁷. Dividing the k11 entry by that share gives +.293/µs. **The nonzero modes together gain power here. The total including the mean falls.** We checked the Fourier sum against the negative physical-space sum at all eight model snapshots. [Common normalization](dissipation.csv). This is a squared-density budget, not creation of particles or thermal energy.

## Why a radial penalty can affect the two slopes differently

On this face the two DG lift weights are $(1\pm\sqrt3)/2$. At each tangential site multiply the isolated receiving rates back by their nodal J before taking spatial coefficients. The common mean cancels; the common x increment equals √3 times the opposite mean increment; the opposite xy increment vanishes. The first face therefore acts directly on **common x**, not equally on **opposite xy**. These identities describe the lift, not any assumption about λ. They hold for the central fluctuating drive too. The largest normalized residual over both terms and all accepted bins was below 1.75 × 10⁻¹³. Small nonzero unweighted opposite xy increments can arise from J division. [Lift checks](lift.csv).

The integrated first-face penalty has positive signed allocation to the unweighted joint power in 40/40 bins, mostly through common x. For P, it adds +.123 of the bin’s initial joint power in the first 0.2 µs and +.741 in the next. The second radial penalty contributes −.017 and −.094 instead. These are endpoint-pair projections of integrated rates, not time integrals of the instantaneous squared-norm derivative. [Joint ledger](joint.csv). The sign of this single term neither determines the whole growth rate nor identifies the error relative to Gkeyll’s velocity-resolved numerical flux.

**Next discrimination, not a recommendation:** isolate just the varying-speed × mean-jump channel at the first face. Preserve opposite lifts and work accounting, keep the original wave-jump damping, and check stability, phase, facing concentration and k4. A modified speed need not remain a valid characteristic bound. The present snapshots cannot establish whether such an intervention helps.
