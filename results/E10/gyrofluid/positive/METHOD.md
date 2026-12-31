# E10 · Conservative pressure projection between SSPRK stages

[Plan](PLAN.md) · [previous solver](../geometric/METHOD.md) ·
[pressure feasibility](../geometric/PRESSURE.md) ·
[projection](../../../../e1/gyrofluid/positive/limit.hpp) ·
[time stepping](../../../../e1/gyrofluid/positive/step.hpp)

## Definitions and scope

Change only the map from a raw Runge–Kutta proposal to the next
state. Use the same Gauss coordinates, two species, magnetic geometry,
electric work, walls, heat sources and collisions. The incoming four
conserved components per species are density n, momentum m, total
kinetic energy H and perpendicular pressure P. Six adds raw third
moments R₃₀ and R₁₁. In normalized units, local parallel thermal
energy density is $H-P-m^2/(2n)$. A nonpositive value implies a
nonpositive parallel temperature. **No state or solver input is
obtained by correcting a previously failed trajectory.**

Never alter either nodal density. This fixes instantaneous charge,
potential and field energy during projection. Stop on nonfinite data
or nonpositive nodal density. Keep the four lowest moments unchanged
in the inner DG region (x0–10); invalid interior Gauss states there
are stops, not permission to extend the limiter. Use the following
procedure only in x11–35, where x,z transport already uses the
[two-volume scheme](../limiter/METHOD.md). Each species and cell
acts separately. The six-moment compatibility check is global.

## Low-moment constraints

We want the full polynomial positive, not only its eight interior
Gauss states. Evaluate the conserved components at all eight corners
by tensor P1 extrapolation. Positive density, P and internal parallel
energy there suffice throughout a cell by convexity. If even one
corner density is nonpositive, no energy change can fix it. Count
that failure. In this case first try y endpoints at fixed x,z Gauss
points (the actual hybrid traces); only if their densities also fail
use the Gauss states. This never waives the full screen. Do not edit
the initial condition, even at an invalid extrapolated trace.

When the constrained values already pass, do nothing. Otherwise use
the first applicable tier:

1. **Mixed** — change H alone, preserving both radial and parallel
   marginals of JH at each y Gauss point. Add $s t/J$ where s is the
   checkerboard (+,−,−,+) over the two x,z bits. The constraint uses
   the **extrapolated unweighted** energy; thus the direction at x,z
   vertices is the extrapolation of s/J, not s divided by extrapolated
   J. As J is y-independent, the problem separates at the two y
   endpoints. Intersect the four open scalar intervals for positive
   thermal energy at each endpoint. Keep a feasible zero shift;
   otherwise move 10% of the interval width in from the nearest
   bound. Convert the two shifts back to y Gauss coordinates. Recheck
   the actual float64 states. No temperature floor.
2. **Energy** — if that fails, keep n,m,P fixed at every node and
   preserve the cell integral of JH. At each constrained point form
   $H_* = P + m^2/(2n) + cn$, choosing the common c so that inverse
   interpolation and integration with J recover the incoming total H.
   This anchor requires P positive at all constrained points and c>0.
   Contract only H toward that anchor. This tier no longer preserves
   the two sets of energy marginals.
3. **Joint** — preserve the cell integrals of Jm, JH and JP. Denote
   the J-weighted sums of n,m,H,P by N,M,E,B, and define
   $U=E-M^2/(2N)$. When $0<B<U$, use anchor components
   $n_i(1,M/N,E/N,B/N)$. Contract m, H and P by the same fraction
   toward this common flow and temperatures. The energy of velocity
   variation is available without changing the P integral.
4. **Exchange** — if the fixed B constraint itself fails but U>0,
   use the same joint anchor with $B_* = 2U/3$ instead. Still
   conserve N,M,E, not B. Record signed and absolute perpendicular
   pressure change separately. The exchange is numerical, not a
   physical isotropization measurement. If U≤0 there is no such
   conservative solution. Stop.

For tiers 2–4 find the largest feasible retained fraction of the raw
deviation by 32 bisections on [0,1] and take 99% of that fraction.
Validate the resulting Gauss states and requested traces. Check the
conserved sums and, for mixed, both marginals with a tolerance of
10⁻¹² relative to the sum of incoming absolute weighted low components.

## Raw thirds and assumed fourths

In six moments, first recompute the local velocity and temperatures
from the corrected lows. Keep the original raw thirds as inputs to
this test. Let $u=m/n$, $T=2(H-P)/n-u^2$ and $h=P/n$. Form

$$ a=(R_{30}/n-u^3-3uT)/T^{3/2},\qquad
 b=(R_{11}/n-uh)/(h\sqrt{T}),\qquad r^2=a^2/2+b^2. $$

The zero fourth-correction closure requires $r\le1$. If it fails,
scale both central thirds by $0.99/r$ about the **new** Maxwellian
thirds, not about zero raw momentum. Verify the Schur-complement
Gram test after reconstruction. Allow up to three further halvings
for numerical roundoff only; reject if still incompatible. Change
nothing below degree three during this projection.

This is a numerical heat-flux relaxation, not conservation of raw
third moments, and not a proof of full distribution realizability.
Count raw proposals with undefined Gram test separately, and record
signed and absolute changes, including how often the cap acts at x0–1.

## Time stepping and evidence

Apply after the first Euler proposal, after the second convex combination
and after the final combination. Never inside a field solve. Keep the
raw proposed grid separate until the check finishes. Record raw
and post-limiter violations, branch counts by species and stage, first
locations and iterations, volume-weighted correction traffic, retained
fractions and maximum conservation errors. Keep declined-step records
separate. Report the first failing proposal if we cannot correct it.

Direct correction impulses have final-update weights **1/6, 2/3, 1**
by substitution into the SSPRK3 recursion. The three RHS evaluations
still use **1/6, 1/6, 2/3**. Weighting impulses is bookkeeping; it does
not measure their subsequent nonlinear effect.

## Preflight on the previous failures

Before integrating, we applied the static map to just the first reported
cell of each previous failure. No time steps. An independent two-variable
linear program maximized the minimum T∥ for mixed shifts. Its feasibility
class agreed with the C++ implementation in all 104 cases (maximum
scaled residual 2.2 × 10⁻¹⁵). The result is more restrictive than
[Gauss-only feasibility](../geometric/PRESSURE.md).

| Constraint set | Mixed shift | H redistribution |
|---|---:|---:|
| Full vertices | 2 | 90 |
| Active y traces only (invalid vertex n) | 12 | 0 |

All 104 examples allowed a correction at fixed nodal n, m and P,
but 90 needed to relax the energy marginals. The new operator also
altered raw thirds in 42 of the 72 six-moment examples. These counts
do not characterize future trajectories. [Static checks](static.csv)
· [independent oracle](../../../../e1/gyrofluid/positive/oracle.py).
