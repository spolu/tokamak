# Post hoc · why does the exchange reverse?

The [exchange check](EXCHANGE.md) found the opposite sign of the common x ↔ opposite xy transfer at frame 5 for both field maps relative to the measured polynomials on the same stencil. It also found a large positive allocation to the first radial jump penalty in the joint power change, despite that penalty damping a jump. These are two different questions. No evolution, fit, change of scoring or additional kinetic clock.

## Exchange sign

Use the instantaneous signed transfer into B = opposite xy from A = common x. Write the coefficient as Ω(z) at each parallel cell and the signed action as $2\sum_z\Omega\Re(B^* A)/(\|A\|^2+\|B\|^2)$. At both clocks, cross the model and observed A, B and Ω (eight combinations), using the denominator of that combination. Also report the normalized real and imaginary overlap, the unweighted angle and the number of parallel cells with positive local action. A coefficient swap is algebra only. The native rate is a fluid-stencil diagnostic.

## First-face lift

At each bin boundary reconstruct the electron density in the inner pair from all eight tests. Use the actual geometry and integrate the density equation over the two cells with the Gauss Jacobian. Check that the isolated first-face penalty's J-weighted common mean vanishes, common x is √3 times the opposite mean, and opposite xy vanishes. Check these identities also for the first-face fluctuating electric drive. They follow from the same opposing test lifts, regardless of which numerical flux crossed the face. Compare the signed penalty action on the common x, opposite mean, their sum and the full two-cell k11 norm at each bin. Keep the primary unweighted score unchanged; use a separate J-weighted diagnostic to test the sum over all eight modes. At the two model snapshots recompute the penalty directly and decompose into the y-mean characteristic speed times the k11 jump and the remaining product. Contrast the signs on the selected channels with the sign on the full polynomial. Do not equate any single harmonic to dissipation summed over all wave numbers.
