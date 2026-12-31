# E10 · Check the limiter voltage on additional saved clocks

Fixed privately after the five growth starts, before scoring additional
replay frames with this estimator. This is diagnostic work on the same
two already inspected pilots, not an independent holdout or another
time evolution.

The executed solver treated J and J gˣˣ as constant in each cell.
At x12, for the five native origins and both radial Gauss points, the
zonal upper limiter **face voltage** error was only 2.5%. The oriented
**difference between the two z Gauss points** had 67% error. The lower
end had 11%. Reconstructing z nodes of the static geometry from periodic
averages and using both the revised polarization coefficient and
Jacobian load gave 1.6% and 2.5% upper and lower. The measured kinetic
potential is **not** an input to any reconstruction. Never use periodic
boundary conditions for the open-line **potential**; only its static
geometry repeats.

Freeze that estimator and check **all 27 remaining nonzero frames**
from the same Ny24 and Ny48, NT and PT replays (frames 1–8 minus
the five growth inputs). Always use both radial Gauss points at
x12, no y selection or fits. For each of the four shape/grid groups
and each end separately compute one relative L2 over all included
times and both radial points. Full prediction: the new zonal drop error
is below 10% and smaller than the executed scheme for all eight groups.
Show the metric-only and load-only ablations, face voltages, and all
individual results even on failure. Frame 0 is separate: fluid charge
is zero at start. Do not select frames by admissibility or amplitude.
Compute x13–35 as secondary spatial checks. No change to a deployed
solver or time integration.

Independent check: reconstruct the face geometry in real space with the
Moore–Penrose solution of the periodic averaging equations, and verify
the k=0 plane solves by a flux balance or a separately assembled
finite-element system. Show sensitivity to the missing Nyquist mode
and the scope of any accuracy claims. Same moment diagnostics,
normalizations and topology as [the limiter study](PLAN.md).
