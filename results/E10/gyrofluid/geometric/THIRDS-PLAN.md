# E10 · Can a temperature correction respect the six-moment closure?

Supplementary **post hoc** diagnostic, not another simulation. The
older 8,064 failing-species x,z planes passed the low-order feasibility
test. Before reading the new stage files, freeze this follow-up.
No change to the low-order certificate or the integration gates.

For every first failed-species plane in a six-moment run, hold both
raw third moments fixed too. With $u=m/n$, $h=P/n$ and
$T=2Q/(Jn)$, define

$$ A=R_{30}/n-u^3,\quad D=R_{11}/(nh)-u. $$

The zero fourth-correction closure's necessary Gram bound is

$$ (A-3uT)^2/(2T^3)+D^2/T\le 1. $$

For positive T this implies
$T\ge D^2$ and $|A|\le3|u|T+\sqrt{2T^3}$. Both right sides are
monotone. Compute lower bounds on T by bisection. A candidate must
also preserve the two x,z energy marginals, so each row and each
column must fund its two lower bounds simultaneously. Count planes
proved infeasible by those sums. Use explicit floating-point
margins. Also check for a **witness**: distribute Q as the outer
product of the two marginals divided by their sum and evaluate the
actual four-node Gram test. Report proved impossible, feasible by
this witness, and undecided separately. Neither bound nor witness is
a new evolution operator. Count only the tested planes at failure;
the first Gram incompatibility may predate this state or occur
elsewhere. This tests the implied-fourth closure, not general
realizability of six raw moments under arbitrary higher moments.
