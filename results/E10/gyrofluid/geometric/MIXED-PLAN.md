# E10 · Can the failing plane support its own pressure marginals?

Supplementary **post hoc** question. The preceding operator has
positive cell and pair averages in all 104 first failures, yet the
wall-side nodes lose positive T∥ around y. The new operator's partial
stop logs show failures at similar sites. Before opening the new
failed states, freeze a more discriminating diagnostic locally.
No new simulations, adjusted moments or fitted correction.

At a given x,y,z cell, species and y Gauss branch, let

$$ Q_{ij}=J_{ij}\left(H_{ij}-P_{ij}-m_{ij}^2/(2n_{ij})\right). $$

Here i,j are the two x,z Gauss bits; H is total kinetic energy, P
perpendicular pressure, m the normalized parallel momentum. Use
each solver's native J. Inspect **every** failed-species plane at the
first failed (x,z) cell over y, including both y branches. Keep n,
m, P and the two sets of weighted energy marginals fixed. Can all
four parallel thermal energies be strictly positive simultaneously?
This is stronger than positive temperatures reconstructed after
averaging, because averaging velocity can hide a thermal deficit.

The only allowed change to Q is a scalar times the checkerboard
(+1, −1, −1, +1). Feasible iff n and P are positive, all lower
moments finite, and

$$ l=\max(-Q_{00},-Q_{11}) < u=\min(Q_{01},Q_{10}). $$

Cross-check with direct positivity of both row and both column
sums. Among failing planes report the count of feasible intervals
and the infimum of displaced energy as a fraction of plane parallel
thermal content, $2\max(0,l,-u)/\sum Q$ if feasible. Check separately
whether zero checkerboard coefficient of **Q** lies strictly in these
intervals. Report all failures of these tests, both operators. No
selection by the result. No interpretation for invalid n or P.
This is a low-order feasibility certificate for a recorded stage,
not an intervention or a solution for higher-moment realizability.
