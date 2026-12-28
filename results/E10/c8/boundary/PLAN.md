# E10-C8-B · Does the pressure rule survive a changed parallel boundary?

Freeze before scoring. The [E10-SEP-B boundary test](../../sep/phase/README.md) already showed that the odd-mode winding preference changed. We test a **different observable**: the motion of the binormal common-density pattern. No new evolution, fit, selection or test data.

## Panel

Reuse exactly six verified trajectories from frame 505, κ=1.8, δ=−0.60 and +0.60 at 0.5 MW. Original connection A, independent A repeat and half-period control B per sign. One state per shape. Check the original manifest chains, matching native DG moments, clocks, and imposed potential connection at all 102 observations. Recompute mean E×B and pressure from each arm's own state. The half-period shift reverses the boundary factor at odd k but not even k. It does not impose a half-period change of the turbulent pattern between observations.

## Frozen readout

- Reuse [R](../replication/METHOD.md): arithmetic means over 2×2 x,z, 24 y cells, common density (nₑ+nᵢ)/2, amplitude-weighted circular spatial phase loss for the next observed frame. Input is always the preceding **actual branch state**, starting with the recomputed restart. Nominal 2 µs primary as in R; scale every displacement by actual Δt/2 µs separately. No fitting. Compare no motion, measured mean E, 1.25 E, the original speed fit, E + ½ Sₑ, the signed ion proxy, and the original fixed spatial map. Keep 0.2 and R's full descriptive sweep as sensitivity only.
- **Primary:** closed patches 0–5, targets +18 to +32 µs, i.e. final 8 of 16 consecutive one-step intervals. Also first 8 and all 16; whole grid and SOL; z=2…13 alone as an interior check. Report signed modal losses k=1…5 pooled separately. Do not select by observed effect. Include every cell and flag nonpositive densities/pressures; stop for invalid y-mean density denominators.
- Call the half rule **transferred** if its spatial phase loss is lower than both E and 1.25 E in **each B** and each A control in the primary window. Report signs for each comparison even if this conjunction fails. Do not require ½ to win against the map, ion model or every α to establish transfer. Ask separately whether the size of its gain vs E changes: compare B with the A midpoint, flag shifts larger than the full A-repeat gap plus 10⁻⁶. No equivalence inference from passing the transfer test or failing a sensitivity test.
- For modes compare half vs E and track (gain₃+gain₅)/2 − gain₄. Compare its B shift with the same repeat rule for each shape. This is not the parity statistic in E10-SEP-B. Secondary [I](../identification/PLAN.md) check: electron vs signed ion correction on all single rotations and all same-site pairs of rotations (16 origins, 120 pairs), modes 1–5. Correlated time windows, not a population test.

Independently verify velocity profiles, spatial and modal phase losses. Publish aggregate comparisons only. State limitations before moving to pressure perturbation construction [E10-C8-X0](../../../../PROTOCOL.md#e10--extract-a-rule).
