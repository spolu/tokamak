# Independent check of the binormal term

Exploratory. Written after the archived frame-1 tendency split showed a
large k4 projection of the jump part of the binormal electric drift.
This check uses the same archived states and no integration.

1. Assemble the field in real space from the charge in each sign. At
   each shared radial vertex on a receiving end, subtract the two
   shifted versions of the same donor node, then halve the difference
   with opposite signs in the adjacent cells. Evaluate the Q1 gradient
   of this component by direct corner differentiation.
2. Form the two pieces of the binormal flux separately at Gauss nodes:
   $n E_z \partial_x \phi_J$ and $-n E_x \partial_z \phi_J$. Use the actual
   density and geometry for each sign. Compare with the isolated
   contribution from the y-mean density multiplying the odd field.
3. Because J does not depend on y, the y-volume terms sum to zero in
   the mean. Compute minus the difference of the two centered numerical
   face fluxes divided by J Δy, then average the four x,z nodes. Project
   with direct trigonometric sums. Compare against the C++ DG y-lift
   projection, including the reversed receiver. C and T must agree in
   this component. F, Z, O and N have no such geometric jump.

These rates are contributions to instantaneous log amplitude, not
fractions of fluctuation power, kinetic rates or net field work.
