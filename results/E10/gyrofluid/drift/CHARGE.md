# Post hoc · where does the error in mean electric drift enter?

After observing that the mean velocity error fell from 25.8% to 3.2%
with the native charge in the fluid solve, isolate the source of the
**difference between the two fluid solves**. No additional dynamics.

At the original endpoint, for N at both steps, form the difference
between evolved and measured ion-minus-electron density at every Gauss
node. Split by x0, x1, x2–11 and x12–35. Within each band isolate the
mean and all seven nonconstant tensor P1 coefficients. Project each
part through the same linear field operator, keeping the whole grid,
geometry and end map. The target is the velocity discrepancy on x0
and x1, not the global potential. Sum before taking norms. Check both
the common and difference velocities and both cells jointly. Include
the residual between the fluid solve of measured charge and the
native potential separately.

For each part report norm and signed projection onto the total
velocity error. Give the residual if only that part were removed or
only it retained. Large opposite contributions can cancel. Also
report residuals for simultaneous removal of each complete band,
both inner rings, all means, and all nonconstant terms. These are
fixed linear diagnostics. They preserve neither a consistent evolving
state nor the admissibility of a full kinetic polynomial. They do
not establish which plasma equation produced the charge discrepancy.

Use an independent binormal-mean 1D finite-element construction:
average the charge load over periodic y, solve the projected parallel
mass system, then each radial plane as a chain of edge stiffnesses
with grounded endpoints and limiter. The shift preserves the mean.
Check the reconstructed mean velocities against the separate full
real-space plane solves. No additional arms, data or fitted terms.
