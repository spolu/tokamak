# E10 · Which connection amplifies k4?

**Freeze before integration.** In the [equal-seed panel](../buffer/README.md)
the four-moment fluid amplified k4 more than the kinetic peak by factors
2,825 (NT) and 89.9 (PT) at 4 µs. Its power concentrated at the lower
parallel end, near x3. Separate the twist in the **plasma flux** from
the twist in the **field solve**. Then test three features of the field
map without changing the plasma connection. No new kinetic runs.

## Counterfactuals

Only x0–11 connect the ends. One cellwise shift in y cells is

$$s(a)=1.5 N_y [1.2+1.4(1+(a\,\Delta x-0.04)/0.23018279736)^2],$$

with radial cell center $a=x+1/2$. A lower point y samples upper
y+s, periodically, by linear interpolation. Plasma transport shares
one numerical flux per overlapping pair, with opposite lifts. The
field solver first projects charge, inverts the parallel mass matrix
with free ends and solves each perpendicular plane. It then replaces
the **lower** potential trace by the shifted upper one. This is not a
joint periodic solve. It discards the independently solved lower trace;
neighboring cells can give different values at one radial node.

| Arm | Plasma flux shift | Field after plane solves |
|---|---|---|
| C | s | Original lower overwrite, shift s |
| T | 0 | Original lower overwrite, shift s |
| F | s | Lower overwrite, shift 0 |
| Z | 0 | Lower overwrite, shift 0 |
| O | s | Leave both nonzonal traces free |
| R | s | Reverse overwrite: upper nonzonal trace from lower, shift −s |
| N | s | Lower overwrite, evaluate s at each shared radial node instead of cell center |

0 means connect the same y cells, **not** disable parallel transport.
F and T intentionally mismatch the two connections; Z removes the
shift in both, not the one-sided copy. O retains both independent
nonzonal plane solutions. R reverses the interpolation stencil, not
its smoothing. N uses $a=x+b_x$ for radial endpoint $b_x=0,1$; it
restores continuity there but also changes the sampled phases. Every
arm keeps the original zonal field rule (both ends use the upper
plane mean at fixed x), open lines, grounding, geometry, metric,
source, timesteps, closures and pressure screens. Use the same field
map for the charge-rate solve. No prescribed potential. These are
diagnostic contrasts, not proposed physical boundary conditions.

## Matched panel

Two inspected training cases only: 00194 NT and 00222 PT, κ=1.7,
δ=−0.6/+0.6, 1 MW **per species**, Ny24. Use the exact [B/P inputs](../buffer/PLAN.md)
with the cold replay interval and next actual E0 clock. Stop at frame 2
(~4 µs), the **last common isolated comparison** in that experiment.
Do not use the compromised NT frame 3 or extrapolate. Four moments
per species, B filter, SSPRK3, same flux and work formulas, no neural
input, no subsequent kinetic fields or resets.

Per arm and shape: cold at 1,000 and 2,000 steps per interval, plus
signed pairs at k4 and k11 NT or k7 PT. Each pair starts from cold
with a common density cosine on x0–10, all z and all nodes, fixed
velocity and temperatures. Local RMS $10^{-10}n_0$ at both step
sizes; also half amplitude at 1,000. Total 7 × 2 × 14 = **196 runs**,
**532,000 steps** maximum, one guarded CPU panel. No retries or
adaptive additions. Reuse no failed handoff or late field.

*Arithmetic correction before launch:* the first plan commit summed
504,000 steps. The unchanged roster has five fine and nine coarse runs
per shape and arm, so 14 × 2 × (5 × 2,000 + 9 × 1,000) = 532,000.
No input, interval, gate, arm or allocation changed.

Before launch, check the C++ endpoint maps against independent real-space
plane solutions, test shift orientation, conservation of flux pair weights,
zonal invariance, open-line identity and the node continuity contrast.
Authenticate each input against the archived panel. Save full domain
electron density means, potential and charge at output clocks, with
intermediate density samples for timing. Retain all screens, accepted
and refused correction ledgers, particle and energy balances, and
nonreciprocal field work. No late transport comparison.

## Decisions

Use the [previous sign-pair definition](../buffer/CONVENTIONS.md) and
[eligibility gates](../buffer/PLAN.md). Half difference of the two
electron density means; one-sided mode RMS divided by its measured
initial RMS. Require full cumulative screens and no accepted corrections
for both signs and matching cold through the clock. Each setting:
mode RMS >10⁻¹³ n₀, ≥99% of nonzero odd power in the injected mode,
full even/odd RMS ≤0.1. Both sensitivities: gain within 10% of primary,
unshifted signed mode-vector cosine ≥0.99. Missing or failed comparisons
are unresolved. Report raw ratios regardless. C must also reproduce the
previous corresponding pair gains within 1% and signed cosine ≥0.999
at frames 1 and 2. Require agreement separately per mode and shape.

**Primary:** frame 2 k4 amplitude gain. Report T/C, F/C and Z/C, plus
Z/T and Z/F for the second backgrounds. Report interaction Z·C/(T·F),
not just main effects. Call a reduction large if every setting gives
≤0.1, an increase large if all ≥10, and comparable if all within [½,2].
Otherwise report intermediate/mixed. A one-factor result is conditional
on the other connection. Never average away a reversal. Report each
shape and require agreement to generalize even across these two.

**Field mechanism:** compare O, R and N separately with C under the same
rules. Does k4 follow the receiving end? Report separate radial and
parallel marginals of the signed k4 response, share on z0 and z15,
and the strongest bins. A switch requires z0 strongest in C, z15 in R,
and ≥2:1 receiver/opposite power in each, at all settings. Check the
actual trace jump at shared x nodes and the difference from the free
end solution. These checks do not prove which term supplies energy.

**Specificity:** repeat gain comparisons for the kinetic peak mode and
report k4/target ratios in each arm. Distinguish loss of k4 preference
(ratio ≤2 at all settings) from blanket damping; report whether target
gain stays at least half the C gain. Earlier frames and subframes are
descriptive, not substitutes. No phase fit in any decision. The probes
measure a finite-time response in one direction, not eigenvalues,
kinetic growth rates or autonomous recovery of Gkeyll turbulence.
