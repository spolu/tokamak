# Secondary diagnostic · the discontinuity that drives y slopes

Added after the origin check, during execution and before inspecting any new trajectory endpoints. Motivated by the earlier [drift slope ratios](../drift/slopes.csv), not an additional recovery gate. No new integrations or fitted coefficients.

Let m be the even density at one x,z node and s its odd coefficient. At binormal wave angle θ the right neighbor’s left trace minus the cell’s right trace is

$$J=(e^{i\theta}-1)m-\sqrt{3}(e^{i\theta}+1)s=(e^{i\theta}-1)B,\quad B=m+i s/f,\quad f=\tan(\theta/2)/\sqrt{3}.$$

A continuous P1 density satisfies $s=ifm$. This is a geometric constraint, not a physical assumption about either plasma. The original mean-y velocity v comes from tangential derivatives of the continuous electrostatic field and is constant on each local y line. For that component the central slope rate in the [symbol](START.md) reduces to $\sqrt{3}(1-\cos\theta)v B/\Delta y$. Verify the identity against actual face differences and the ledger at initialization. For the D contribution use the analogous jump in the product of fluctuating drift and the mean density, not the density jump alone.

At each matched clock, compare modeled and native k11 jump magnitude, normalized defect ‖B‖/‖m‖, slope/mean amplitude ratio, signed phase, and deviations in the velocity-weighted slope action. Report x0, x1, and the common and opposite waves, for the four lines jointly and for pure y after averaging over x,z nodes. For the latter, average the product, not the product of averages. Compare native and fluid density under common geometry using their own potential. Split the mismatch in the common mean-drift slope action with static substitutions of velocity, even density and odd density at the N endpoint. Check whether a low kinetic common defect holds across the four lines or only after averaging. Keep the two clocks distinct. No division at individual points, no change to the original wave, no implication of a continuous kinetic distribution or reconstructed kinetic flux.
