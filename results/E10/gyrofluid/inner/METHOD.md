# E10 · Can a radial slope correction preserve the electric field?

[Plan](PLAN.md) · [Frozen proposals](static.csv) ·
[C++ map](../../../../e1/gyrofluid/inner/project.hpp) ·
[Independent roots](../../../../e1/gyrofluid/inner/oracle.py)

## Local problem

At radial cell x0, write the normalized state of each species as
$U=(n,m,H,P)$. Require $n>0$, $P>0$ and
$Q=H-P-m^2/(2n)>0$. $2Q/n$ gives parallel temperature in units of
100 eV. The admissible set is convex because $m^2/n$ is convex
on positive density. Check each raw Gauss density **before** any
intervention. Reject nonpositive densities there or nonfinite inputs.

For G, use the four disjoint radial pairs at y,z Gauss coordinates,
with nodal weights J. For V, let E be the product of the three
symmetric linear extrapolations from Gauss coordinates to endpoints.
Use $v=EU$ and $w=E^{-T}J$. Then

$$
\sum_i J_i U_i = \sum_i w_i v_i.
$$

This changes basis on the linear functional; it does not extrapolate J.
Require positive weights. Preserve both species' four weighted sums on
**each radial pair**, hence each species' cell totals. An admissible
vertex polynomial also has admissible interpolated faces, Gauss points
and means. Verify again after transformation.

## Shared mass

At each of the two x endpoints of a line define $c_i=\min(n_{ei},n_{ii})$.
A common additive correction $d_i$ to both densities preserves charge.
It preserves both line masses if $\sum_i w_i d_i=0$. Consequently a
strictly positive repair exists **if and only if** the weighted mean
$C$ of c is positive. Necessity follows by averaging $c_i+d_i>0$.
Sufficiency follows by setting $d_i=C-c_i$. This result concerns
density alone, not feasibility of fixed flow and pressure.

Leave positive densities unchanged. Otherwise contract c toward C:
take $b=C/(C-\min c)$, $d_i=(1-\beta)(C-c_i)$. For any binding
constraint in this construction use

$$
\beta=b[1-0.01(1-b)],\qquad b\le 1-2^{-42}.
$$

The small upper bound handles equality to the precision of the
bisection. No density floor or source. G cannot reach this branch:
its input densities must already be positive. In V, the inverse
linear transform maps the shared endpoint increments to equal
Gauss density increments. This preserves the instantaneous charge
and therefore the field, **not** the density slope, transport, or the
charge produced at the next stage.

## Radial pressure

After the shared correction, independently test each species on
the line. If needed, require admissible line totals
$(N,M,T,B)=\sum_i w_i(n_i,m_i,H_i,P_i)$. At fixed densities two
anchors suffice:

1. If both $P_i>0$ and $R=\sum_i w_i Q_i>0$, change H only toward
   $H_i^*=P_i+m_i^2/(2n_i)+n_iR/N$.
2. Otherwise use $U_i^*=n_i(1,M/N,T/N,B/N)$. This can move momentum,
   total energy and perpendicular pressure without changing their
   line integrals. Positive total thermal reserves imply admissibility.

Use the largest admissible slope fraction on the segment from
anchor to candidate, via 42 bisections and the same backoff. The
independent implementation solves the linear P and quadratic Q
constraints analytically. Add the inverse-transformed increment to
the original Gauss state. Do not change an admissible line. No
fallback if positive totals or a numerical check fail.

## Static test on the old rejected proposals

All 1,536 x0 cells (four proposals × 16 × 24) entered both operators.
Counts below are **species-points**: a location can count for both
species. The same incoming data are used twice.

| Test | Incoming | G | V |
|---|---:|---:|---:|
| Invalid Gauss points | 11 | 0 | 0 |
| Invalid vertices | 1,949 | 1,949 | 0 |
| Cells changed | — | 7 | 616 |
| Lines with shared density transfer | — | 0 | 1,580 |

The 11 nodal failures all admit H-only correction on their Gauss
lines. But **1,593** of the invalid vertices have nonpositive density.
For V the least common mass per unit weight was 1.056 in units of
$n_0$. V moved 0.84–2.13% of the x0 particle inventory and 0.59–1.24%
of x0 kinetic energy, measured as half the sum of absolute weighted
changes divided by incoming inventory. Net changes are consistent
with roundoff. Maximum scaled line residual <5.2 × 10⁻¹⁶, absolute
charge change <4.5 × 10⁻¹⁶ in units of $n_0$. Solving the field for
this difference independently in real space gave <6.1 × 10⁻¹⁴ V.
Maximum disagreement with the analytic projection was <4.6 × 10⁻¹⁴
relative to the largest absolute input component per cell.

Some lines retained as little as 0.00041% of the deviation from
their anchor. Static feasibility gives no guarantee that the
instability survives repeated corrections. These proposals helped
design the method. They are **not** new integrations.

## Coupling and accounting

In each stage keep the untouched raw proposal. Read the corrected
x0 values from a separate buffer in the [previous filter](../positive/METHOD.md);
the previous filter still acts on low moments only at x≥11. Its
own input statistics therefore see the *post*-radial state at x0.
The new ledger independently records the raw and corrected Gauss
minima, actions, maximum line/cell/charge errors and half the sum
of absolute weighted changes. The accepted direct SSPRK3 impulses
carry coefficients 1/6, 2/3 and 1. Report declined work separately.
The full and hybrid screens still include x0 vertices for G as
well as V. Neither a rejected proposal nor a flagged prefix can be
counted as physical survival.
