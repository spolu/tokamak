# E10 · Does the numerical transfer cause the wrong radial wave?

Frozen before integration. The [first radial penalty](../projected/NUMERICS.md) can feed k11 by multiplying its speed variation by the large background density jump. Test that channel, not a blanket reduction in dissipation.

## Only the first interior radial face

Use the inspected NT training pilot `00194`, Ny 24, κ 1.7, δ −0.60, 1 MW per species. Same original inputs, clocks, four moments per species, field and charge-rate solves, plasma connection, pressure rule, forcing, losses and wall fluxes as [projection](../projected/PLAN.md). No future fields, neural output or tuning. At every SSPRK3 stage let D = left minus right electron density trace at x0/x1 and λ the original maximum speed over four radial Gauss sites. Bars average the 24 y cells at fixed z cell and tangential Gauss bits. Primes subtract that mean. Use one flux before both lifts and the existing charge-work debit.

| Arm | Electrostatic map | Penalty flux, before common scaling |
|---|---|---|
| N | Shared nodes | Original, λD |
| P | Projection | Original, λD |
| X | Projection | Electron density only: λD − λ′ D̄ |
| M | Projection | All four electron components: max over y of λ, times their own jumps |

**Primary: X vs P.** At fixed state X preserves the mean flux and the full local λD′, including all products of fluctuations. It removes only the varying speed acting on the mean jump. All harmonics, no selected k in the dynamics. It is not a local scalar characteristic bound. Check total and combined nonzero squared-density dissipation and pointwise departures from the original penalty. **M vs P** is a separate scalar-envelope control: bound each original site speed without y mixing. It can add damping, change mean transport and affect momentum and pressures, so M does not isolate X. Check the original frozen-field radial characteristic estimate independently. No claim of nonlinear stability from a scalar bound.

## Roster and decisions

- Four arms × two timesteps. Measured radial-slope start frame 4 → 5 (8.001236 → 10.001199 µs), 2,000 and 1,000 steps. Independently repeat the [signed k4 guard](../projected/SCORING.md) frame 0 → 2: cold and ±10⁻¹⁰ at each timestep, also ±5 × 10⁻¹¹ at 1,000, same cold. Eight measured plus 32 compact attempts, 100,000 accepted updates maximum. Fine first. Single CPU panel; no retries, new clocks, adaptive dose, sweep or new kinetic run. Log all stages, refusals and timeouts. No stopped prefix substitutes for an endpoint.
- Require completed comparisons, cumulative full and active screens, no x0 intervention, resolved modes (>10⁻¹³ n₀ RMS), accepted complex closure ≤10⁻⁶ separately per ring for mean, x, xy and full binormal slope. N and P must each reproduce [archived](../projected/README.md) gains within 1% and unaligned signed cosine ≥.999 for whole k11, full slope and joint vector at both steps. Missing controls or settings leave the affected comparisons unresolved. Report outer pressure actions separately.
- Keep the [joint vector](../projected/PLAN.md) A = common x, B = opposite xy. Improvement requires ≥10% relative reduction in joint complex error against Gkeyll, smaller paired mean and full slope errors, and whole k11 gain within a factor two of Gkeyll, at **both** timesteps. Report movement ≥10% of kinetic joint norm, x0 winner, halving both facing fraction errors and whole-wave gate separately. Wave gate: factor-two gain, timestep discrepancy ≤10% of fine, signed cosine ≥.70 and strictly above persistence at both steps. No fitted alignment.
- Repeat k4 isolation, half-seed and fine-step sensitivity, and N and P archive replication. Compare X/P and M/P separately. Each sign and cold must be fully screened and untouched, response resolved, injected share ≥.99, even/odd RMS ≤.10. Sensitivity within 10% in gain and cosine ≥.99; archive within 1% and ≥.999. All three ratios in [.5,2] comparable, all ≥10 large amplification, all ≤.1 large reduction, otherwise intermediate/mixed. No late spontaneous stability inference.

## Mechanism and audit

In the measured runs record the same-state original, mean-speed, mean-jump and maximum-speed alternatives and the actual transfer. Track the k11 face flux, signed squared-density actions and the coupled x/xy budget, origin and ten bins of accepted stages (weights 1/6, 1/6, 2/3). Distinguish stage-integrated powers, projections of integrated rates, static substitutions and actual endpoint changes. Check radial concentration, exchange direction, growth, phase and early slope loss. Only the two kinetic endpoints are observed. A fluid stencil on kinetic fields is not a kinetic time derivative.

Before dispatch check unmoved origins, independent lifts, work and remaps. Audit conservation, nonreciprocity, physical eligibility and field solves. Independently check modes and k4. Keep raw packets private. Bound the worker and separate provider shutdown guardian under the cumulative USD 1,000 ceiling. Verify off-host storage before retirement, and verify deletion. Publish code and aggregate diagnostics only.
