# E10 · Check the electric work split before time integration

[Original 88 attempts](PLAN.md) unchanged. Two decisions before running
trajectories, after inspecting the initial right-hand side and an
independent discretization review.

## Geometric consistency

A half share of the potential drop at a mixed DG–volume interface
would double count part of the drop on the DG side, whose weak volume
work already covers the gradient to the trace. Assign the entire
mixed-interface drop to the volume side. At volume–volume edges the
two Gauss points straddle the interface symmetrically. Start with
equal shares there. Check not only the **total** particle and energy
budget but local cancellation for constant flux in an affine potential.
Unchanged continuous equations and SSPRK3 controls.

## Supplementary intervention

At PT frame 6, Ny 24, x12 y0 z15, Gauss node 4, the interior and
wall-side nodes start at normalized electron densities 0.255 and
0.061 and potentials 2.208 and 0.866. Nearly all of the electron
number transfer through their shared face comes from the Rusanov
penalty. With equal shares, the electrical part of this one transfer
contributes about −4.05 eV/ns to the wall-side parallel temperature
rate before cancellation with other terms. Its entire initial
temperature is 4.85 eV. The preliminary equal-share **net** rate is
−1.15 eV/ns, worse than the earlier full-DG −0.74 eV/ns. This is
a value at one instant, not an observed trajectory.

Test whether depositing **only the penalty's electric work** in
proportion to each side's parallel thermal energy changes this.
For the dual-volume face, decompose number transfer into central
and penalty parts. Split central work in half. With pressure
p = n T∥, split penalty work in the ratio p_left : p_right.
The two shares add to the same work but cause equal fractional
changes in parallel thermal energy. Leave particle, momentum and
other face fluxes identical at fixed state. Do not divide by an
extrapolated trace or use this split on the DG interface. A numerical
redistribution, not a physical heat flux. No conditional switches,
floors, coefficient fits or repair after a step. Require separate
balance tests and log its integrated absolute size. An admissible
node does not imply a realizable heat flux or accurate transport.

Use the same initial packets, both step sizes, and the same screens
and target clocks as the original panel. Add **32 trials**:

* 12 native PT (all three starts, both orders), the direct test of
  the wall-side failure. No second attempt to admit NT native inputs.
* 10 ends and 10 radial (all five origins, six moments). These test
  transfer beyond the PT snapshot.

Use names wet, wend and wrad for the respective pressure-split arms.
Compare only within matched pairs, never select the better scheme
afterwards. Primary question: does the initial rate at the failing
PT node reverse sign and do both time steps reach the end? Report
failure timing and location even if the answer is no. Apply the same
growth bands, without replacing failed original rows.

Total **120 attempts, 112 admitted integrations** on 27 unique input
packets. No new kinetic data, neural training or longer simulations.
