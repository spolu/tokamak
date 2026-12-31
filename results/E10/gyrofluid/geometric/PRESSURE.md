# E10 · Where can the missing parallel energy come from?

[Benchmark](README.md) · [geometry](METHOD.md) · [failed rings](footprint.csv)
· [pressure constraints](support.csv) · [reproduction](REPRODUCE.md)

**A small redistribution of energy could make the local parallel
temperature positive at every observed failure. It cannot generally
make the six-moment state consistent with its assumed fourth moments.**
These are statements about local constraints at a failed Runge–Kutta
stage, not about time stepping. We did not change a state or repeat a run.

![Failed-stage temperatures and fixed-third pressure feasibility](pressure.png)

## Around a ring but inside a cell

Each of the 104 seeded integrations stopped at a nonpositive electron
parallel temperature. Take the first location the solver reports,
including its radial and parallel Gauss bits. Look at all y cells
there and at **both** y Gauss branches. All 8,064 such points are
nonphysical. All 104 rings remain nonphysical when we average the
conserved quantities first and then reconstruct temperature. The
previous [limiter study](../limiter/README.md) gives the same counts.
This is not just one wave trough crossing zero on a valid ring mean.
It does not tell us whether fluctuations affected that mean earlier.

In contrast, *every* full cell in those rings has positive density
and temperatures at that same stage, even with Jacobian weighting.
Averaging just the two x neighbors or just the two z neighbors
arithmetically within each cell also gives no violations. These
are post hoc projections for diagnosis only. The table uses J-weighted
averages over y and the indicated within-cell positions. Numbers
are parallel electron temperatures in eV, not averages of temperatures.

| Static geometry | Wall-side position | Also average x | Also average z | Entire cell |
|---|---:|---:|---:|---:|
| Previous, median | −0.225 | 9.40 | 15.69 | 21.92 |
| Coupled, median | −0.196 | 9.80 | 15.52 | 21.74 |
| Coupled, minimum | −1.641 | 0.160 | 6.39 | 7.84 |
| Coupled, maximum | −0.003 | 26.20 | 47.43 | 46.42 |

The other z node at the same x has 9.00–58.91 eV. We analyze the
reported first failing **species and x,z cell**, not all possible
bad cells in the domain or earlier unsaved states. The detection
order selects this location. The 8 cold completions have no failed
stage; 8 native NT pre-rejections have no evolved data. The two
operators have separate failure clocks.

## A sharper question than cell positivity

Averaging momentum can convert velocity variation into apparent
thermal energy. Instead, hold **every node's** n, parallel momentum m
and perpendicular pressure P fixed. Let H be total kinetic energy
density. The local parallel thermal energy times the Jacobian is

$$ Q_{ij}=J_{ij}\left(H_{ij}-P_{ij}-\frac{m_{ij}^2}{2n_{ij}}\right)
          =\frac12 J_{ij}n_{ij}T_{ij}. $$

The indices select two x and two z Gauss points at **one** y cell
and y branch. Require both radial sums and both parallel sums of JH
to stay fixed. This leaves exactly one degree of freedom in Q:

$$ Q' = Q + t\begin{pmatrix}1&-1\\-1&1\end{pmatrix}. $$

The interval of strictly positive matrices is

$$ \max(-Q_{00},-Q_{11}) < t < \min(Q_{01},Q_{10}). $$

It exists precisely when all four marginal sums are positive.
The correction would change only the mixed x,z part of **weighted**
thermal energy at fixed y. It would leave the nodal charge and
therefore the instantaneous potential unchanged. Nothing says that
the original mixed mode alone caused the failure.

| Local test at each operator's own failure | Previous | Coupled |
|---|---:|---:|
| Planes with a pressure failure | 8,064 | 8,064 |
| Feasible at fixed n,m,P and energy marginals | **8,064** | **8,064** |
| Positive if mixed coefficient of Q is set to zero | 5,904 | 6,000 |
| Median of per-run worst transfer infima | 0.381% | 0.262% |
| Maximum transfer infimum | 2.141% | 2.419% |

The fractional transfer infimum is twice the distance from zero
to the admissible interval divided by the sum of Q. A strict solution
needs slightly more than the infimum, not a move to the boundary.
This counts displaced energy once, relative to that plane's
parallel thermal content, **not** to the entire plasma. Merely
deleting the mixed term fails in 2,064 new planes. No density or
perpendicular-pressure exception was required.

## Why six moments change the answer

Now hold both raw third moments fixed as well. With u=m/n, h=P/n
and $T=2Q/(Jn)$, write $A=R_{30}/n-u^3$ and $D=R_{11}/P-u$.
The [truncated model](../hierarchy/METHOD.md) sets fourth-order
corrections to zero. A necessary positive-semidefinite Gram test
at each node becomes

$$ F(T)=\frac{(A-3uT)^2}{2T^3}+\frac{D^2}{T}\le1. $$

We asked if **any** t in the pressure-positive interval could
satisfy all four inequalities. Each of the 72 seeded six-moment runs
contributes 2 Ny local planes. Every one of those 5,568 planes is
also pressure-invalid at one or more points. No unusable third moments.

| Method | Previous | Coupled |
|---|---:|---:|
| Marginal lower bounds exclude | 3,648 | 3,408 |
| Simple product-of-marginals witness | 480 | 480 |
| Initially undecided | 1,440 | 1,680 |
| **Excluded after interval check** | **3,648** | **3,648** |
| **Witness after interval check** | **1,920** | **1,920** |
| Still undecided | 0 | 0 |

First, a lower bound: $T\ge D^2$ and
$|A|\le 3|u|T+\sqrt{2T^3}$. A marginal that cannot cover the
two lower bounds cannot be made positive and Gram-compatible.
For the simple witness, multiply the row and column sums and divide
by their common total. Test the actual F, not just the bound.
Use a relative-to-scale margin of 10⁻¹⁰ in the exclusion test and
a witness margin of 10⁻¹⁰.

We then refined undecided cases numerically. Split the allowed
t interval; each node's T is affine in t. Minimize the absolute
affine numerator over each subinterval and maximize each positive
denominator there. One lower bound above 1 + 10⁻⁸ excludes the
whole subinterval. A midpoint with all four F below 1 − 10⁻⁸ and
T above 10⁻¹² is a witness. Cap at 16 subdivisions in depth; count
unresolved planes separately. An independent implementation used
a different free coordinate, solved the four cubic boundaries
$T^3-(4.5u^2+D^2)T^2+3AuT-A^2/2=0$, and tested interiors between
roots. It reproduced every classification on both operators. These
are floating-point diagnostics, not formal interval arithmetic.

**The same 48 of 72 runs fail the stronger test with either geometry.**
In each run all sampled planes agree. The 24 with a witness are
native PT or PT with flat, measured or inferred slopes, all equal
work. The 48 excluded include **all 26** pressure-weighted six-moment
runs, all 10 equal-work end projections, and 12 NT flat or slope
runs. These groups differ in start state, failure time and sometimes
end of the device. This is not a causal ranking of work splits.
The planes within a run are highly correlated, not independent samples.

A witness says only that the selected plane at that failure could
satisfy one necessary constraint with a prescribed energy change.
All 72 six-moment runs had already flagged their assumed fourths
before their temperature stop. Other locations, higher-order tests,
polynomial traces and the next step are not covered. No claim that
the six primitive moments themselves are impossible for *every*
distribution, or that more velocity moments solve this.

## Chronology

[Ring](FOOTPRINT-PLAN.md), [mixed energy](MIXED-PLAN.md) and
[third-moment](THIRDS-PLAN.md) notes were frozen **privately** during
the experiment, not public preregistrations. We had seen prior
failures, then partial new stop logs, but not the new failed-state
arrays. We inspected previous-panel energy feasibility before
specifying the third-moment diagnostic. The interval refinement was
an additional follow-up. Hashes of the three notes in order:

```
44dd123fc849a61ea750cf385584e6f524c5c1442fe4fb40eb15f03b9bee2b4e
f20927df682a6802169cfb20e67835d2038981aee7bee370519b9d2dcd12ae53
56cfb084889ec792fc5e97370139f13cc80f5d136676b682310f50a473219a87
```
