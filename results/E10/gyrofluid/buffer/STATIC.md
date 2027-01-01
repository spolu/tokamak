# E10 · Buffer and probe admission

[Plan](PLAN.md) · [C++](../../../../e1/gyrofluid/inner/project.hpp) ·
[Static test](../../../../e1/gyrofluid/buffer/static.py) · [Table](static.csv)

**Pre-integration check only.** The previous eight V refusals were
used to design this change. Testing their proposals checks the
implementation, not generalization or autonomous stability.

At each already affected x0 vertex pair, let $v$ be the incoming
species state, $a$ the previous V correction, $w=E^{-T}J$ the dual
weights, $c_i=\min_s n_{si}$ and $C$ its weighted mean. For each
species with line totals $(N,M,T,B)=\sum_i w_i v_i$, form

$$
d_i=n_i+C-c_i,\qquad
v_i^*=d_i(1,M/N,T/N,B/N),\qquad
a_i' = a_i+2^{-40}(v_i^*-a_i).
$$

Both species gain the same density at each vertex relative to v in
the interior anchor. Their weighted density changes sum to zero.
The three remaining weighted totals are therefore unchanged too.
The interior anchor and V result have identical charge and totals;
the blend preserves them by linearity. Positivity of the totals
and C gives strictly positive anchors. The solver still rejects
nonpositive incoming Gauss density, infeasible lines, roundtrip or
conservation failures. This is a relative reserve, not a density floor.
Unaffected pairs receive no increment. Gauss coefficients can change
through the inverse transform.

The new C++ map corrected the 607 affected cells and left all
2,465 other cells unchanged. All 3,072 passed both independent
vertex extrapolations and the Gauss check, including all eight
previously refused sites. Minimum normalized parallel thermal
energy density $Q$ after projection: 2.04 × 10⁻⁹. Maximum relative
line residual 5.45 × 10⁻¹⁶, absolute nodal charge change
4.45 × 10⁻¹⁶ n₀, induced potential change <4.1 × 10⁻¹⁴ V.
Maximum difference vs the analytic-root implementation, normalized
by largest incoming component per cell, was 3.71 × 10⁻¹¹.
This difference reflects two distinct floating-point evaluation
paths in the [ill-conditioned regime](../inner/README.md).

The zero-duration inspection passed for all four original starts
and sixteen distinct signed probe packets. No effect on initial
charge was detectable for any probe. Maximum relative seed RMS
error 2.45 × 10⁻⁷; maximum specific-moment error 8.89 × 10⁻¹⁶
in normalized units. Local RMS is ε; whole-domain RMS is
$\sqrt{11/36}\,\epsilon$. Each sign is a distinct initial-value
problem, not an independent statistical replicate. The half-amplitude
controls share the coarse step. No trajectory outcomes enter these
admission checks.
