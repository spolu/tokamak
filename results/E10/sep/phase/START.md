# E10-SEP-B · The boundary changed at restart

**27 December 2026 · frame 505, before the first update.** Both shapes start from the intended kinetic state. The recomputed potential follows the connection assigned to each run. **This checks the intervention, not the transport response.**

[Experiment plan](PLAN.md) · [Frozen analysis](../../../../e10/PHASE.md) · [Why change the phase?](../CONTROL.md)

We changed where a field line reconnects across the parallel boundary by half a binormal period, or 12 cells. The shift reverses the boundary factor for odd modes, including 3 and 5, but not for mode 4. We did not change the distribution functions at restart. Gkeyll recomputes the potential with the assigned connection.

| Triangularity | Connection | Starts | Largest moment error | Potential error | Assigned face error | Other face error |
|---|---|---:|---:|---:|---:|---:|
| Negative | A · published | 2 | 6.57×10⁻¹³ | 0.00583% | 1.25×10⁻¹² | 1.624 |
| Negative | B · half-period offset | 1 | 6.57×10⁻¹³ | 0.890% | 1.50×10⁻¹² | 1.624 |
| Positive | A · published | 2 | 6.09×10⁻¹³ | 0.0274% | 1.86×10⁻¹² | 1.628 |
| Positive | B · half-period offset | 1 | 6.09×10⁻¹³ | 0.611% | 1.96×10⁻¹² | 1.628 |

- **Moment and potential errors** compare the new cell means with the original archive, using relative RMS over the whole grid. Take the largest error across eight moments. Both A starts agree at the precision shown. The B potential mismatch at time zero is a consequence of changing the boundary, not a time-evolved effect.
- **Face errors** test the same recomputed potential twice. [Project the upper face onto the lower](../TRACE.md) using each connection. Compare binormally fluctuating traces over all 12 closed cells, in relative L² norm. The assigned connection fits all six starts. The other connection fits none.
- **Inputs** match κ = 1.8, |δ| = 0.60, 0.5 MW and the final Gkeyll revision. The largest NT/PT timestamp difference over all 17 scheduled observations is 0.00669 µs. Native distributions reproduce the original eight moment fields to better than 4×10⁻¹⁵ relative RMS before restart.

The four new L40S runs passed initialization and advanced. We reused the two unchanged negative-triangularity [E3 controls](../../../E3/restart-errors.md). All six use the same GPU model, driver and SM89 solver library. Rebuilding the unchanged executable reproduced the archived machine code in its text section. Only the two shift callbacks differ in B.

The [primary comparison](PLAN.md#frozen-readout) requires all six trajectories through +32 µs. It tests the interior winding preference and the triangularity crossover separately. Neither a change at the face nor one short restart pair establishes an equilibrium effect or an error in the original simulation.
