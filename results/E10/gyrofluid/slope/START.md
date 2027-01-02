# Slope test · checks before integration

[Plan](PLAN.md) · [Solver](../../../../e1/gyrofluid/slope/odd.hpp) · [Independent assembly](../../../../e1/gyrofluid/slope/ledger.py)

All nine arms used the original three verified files. We evaluated one right-hand side at the initial state, without advancing time. Full and active screens passed. Origins matched the archived drift control. The potential agreed with an independent physical-space solve within 3.1 × 10⁻¹² V.

Each bin records k11 for the cell mean and the four half-differences between positive and negative binormal Gauss nodes, at every x0/x1 and parallel position. We assembled the original 58 terms separately using physical flux traces, including both overlaps at the connection. Maximum difference from the C++ ledger: 6.66 × 10⁻¹⁴. The original 48 mean transport slots matched the archived N within 4.71 × 10⁻¹⁴. The ten integration bins remained empty. All rates here use solver units.

Every pre-edit flux term agreed across arms. The intervention changed only the prescribed odd rate plus the corresponding sampled density derivative. Maximum scaled nodal balance residual 4.04 × 10⁻¹⁶, mean-rate change 1.10 × 10⁻¹⁶ and work residual 2.46 × 10⁻¹⁵. In a line with electron rate changes −δ and +δ, each site's total energy rate receives δ(φ₊−φ₋)/2. The two Jacobians agree. This cancels charge work, not the separate nonreciprocity of the field solve.

## An expected cancellation

Write the **flux** at the two y nodes as $E\pm O$. With $\theta=2\pi k/24$, coefficients normalized at Gauss sites and the negative Fourier exponent, the central binormal contribution to the **slope** rate is

$$\big[\sqrt{3}(1-\cos\theta)\widehat E + 3i\sin\theta\,\widehat O\big]/\Delta y.$$

This differs from the [mean equation](../drift/START.md). The expression above agrees with the physical-space slope calculation for both electric components within 1.27 × 10⁻¹⁴ at the origin. At k11, the even flux multiplier is 3.405, the odd multiplier 0.776 before division by Δy.

A continuous piecewise-linear y flux has a constant derivative within each cell, hence **zero** central odd rate. The fluctuating binormal velocity is tangentially differentiated from a continuous potential across y faces. Multiplication by density constant along y preserves continuity. A y-cell average at fixed node, however, can itself have a within-cell y slope. The D test retains that distinction. Its maximum initial added k11 half-difference is only 1.29 × 10⁻¹⁰ in magnitude, versus 1.89 × 10⁻⁴ for A. This is a fixed-state observation, not an endpoint prediction.
