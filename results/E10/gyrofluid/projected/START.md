# Before integration · projected field and density modes

[Plan](PLAN.md) · [Overlap weights](../../../../e1/gyrofluid/projected/overlap.hpp) · [Mode ledger](../../../../e1/gyrofluid/projected/modes.hpp) · [Independent assembly](../../../../e1/gyrofluid/projected/reference.py)

We authenticated the original six NT starts: measured radial contrast, cold and two signs at each k4 amplitude. Thirteen files, 65,098,618 bytes including the common geometry and six schedules. No kinetic targets go to the evolution code.

At zero duration we evaluated all twelve start/map combinations. All passed the initial full and active screens. For all 12 closed radial rings the P solver integrates translated upper-plane nodal hats against the receiving bilinear tests. It splits the integral at donor crossings, with three Gauss points in x and two in y on each piece. Subtracting a y-independent radial linear function before applying the stencil, then adding it back analytically, preserves zonal input exactly. We did not constrain adjacent receiver traces to agree.

We independently solved the field in physical space and projected **modal** donor polynomials, then compared with the C++ potential. Maximum difference 3.02 × 10⁻¹² V. Relative to archived N the maximum potential change under P was 0.001532 V at the measured start, below 1.5 × 10⁻¹³ V for cold and signs. All initial electron means matched the archived controls exactly.

For both measured starts we sampled one RHS, not a time step. A separate assembly of all 58 original transport, loss and source terms agreed to 4.45 × 10⁻¹⁴ absolute in solver units. We checked all eight k11 coefficients, the original slope ledger, the zero transfer and the charge-work identity for each map. All ten increment bins were empty.

For mean binormal advection, order the eight coefficients as 1, x, y, z, xy, xz, yz, xyz. Transform each to common and opposite channels across the first two cells. Each column of a 16 × 16 matrix records one input density coefficient’s contribution to each output rate. The shared velocity maps within a channel; the velocity difference exchanges channels. The C++ code multiplies tensor signs by parity and applies the central y Fourier symbol. The reference isolates each input in physical space, multiplies at Gauss sites and evaluates both traces and the weak volume term. Maximum column discrepancy 1.10 × 10⁻¹⁴. Row sums agreed with the separately recorded mean-advection terms to 4.50 × 10⁻¹⁵. This decomposition holds at the current stage, not at a fixed velocity across the trajectory.
