# E10-SEP-B · Changing the parallel connection

**28 December 2026 · The interior winding pattern responds to the boundary. The regional scale crossover survives.** Shifting the connection by 12 cells reversed which windings favored coherent fluctuations in both plasma shapes, averaged over modes 3 and 5. The odd-mode score for turbulent ion transport fell in both shapes. It changed sign only in negative triangularity; it was already negative in the positive-triangularity control. The scale of the negative-minus-positive triangularity difference still changed across the separatrix by all three measures in the primary window.

[Plan fixed before evolution](PLAN.md) · [Restart checks](START.md) · [Methods and code](../../../../e10/PHASE.md) · [Original 232 simulations](../README.md) · [Preferences](preference.png) · [Crossover](crossover.png) · [How typical was this window?](../time/README.md)

**Follow-up:** [The original pair](../time/windows.png) already showed the regional signs in 170/185 unchanged 32 µs windows, versus 61.5% across all pairs. The four negative coherence preferences seen together in B were rare in unchanged 16 µs windows (4/22,388). Those overlapping observations are context, not independent trials.

## What the boundary controls

We restarted one matched pair of Gkeyll simulations at 0.5 MW, elongation 1.8, triangularity −0.60 (NT) and +0.60 (PT). Each shape had two unchanged runs **A** and one changed run **B** from the same kinetic state. B shifts the parallel connection by half a binormal period, without changing its radial shear. This reverses the boundary phase factor for modes 3 and 5, not 4. We did **not** substitute the full-turn geometric identification. B tests sensitivity, not a proposed correction.

The [original observation](../PARITY.md) was a series of peaks and dips at radii where the winding $m=3kq$ is near an integer. A positive score $P_k$ means even windings tend to lie above the local radial trend, odd ones below. A negative score means the reverse. The mode index $k$ counts cycles in the simulated sector. A change of sign in this score does **not** mean the ion flux itself reversed.

We measured the middle 12 of 16 poloidal cells, away from either end. Coherence is the fraction of mode power constant along these cells. The primary window is **+18 to +32 µs**, eight observations. The table shows the mean of the two odd-mode scores, $(P_3+P_5)/2$. A denotes the midpoint of the two controls.

| Odd-mode preference on closed lines | NT · A → B | PT · A → B |
|---|---:|---:|
| Potential coherence, percentage points | +18.77 → **−6.17** | +8.01 → **−13.49** |
| Ion density coherence, percentage points | +30.08 → **−12.69** | +0.43 → **−22.41** |
| Turbulent ion rate, 10²⁰ ions/s | +8.52 → **−0.57** | −0.51 → **−1.43** |

**The predeclared test passed for all three observables.** We predicted a decrease in $U=(P_3+P_5)/2-P_4$ larger than the entire A-repeat gap plus tolerance, in both shapes. The odd-mode average itself fell in all six comparisons. The result does not come solely from an increase in mode 4.

| Change in U, B − A | NT | NT repeat gap | PT | PT repeat gap | Open comparison, NT / PT |
|---|---:|---:|---:|---:|---:|
| Potential, pp | −7.80 | 0.62 | −34.12 | 0.07 | +14.75 / +4.59 |
| Ion density, pp | −31.08 | 0.17 | −50.69 | 0.06 | +15.21 / +3.22 |
| Ion rate, 10²⁰ ions/s | −0.926 | 0.047 | −1.531 | 0.040 | −1.937 / −3.678 |

![Individual mode scores, their odd average and the contrast with mode 4 before and after the phase change](preference.png)

**The cleanest evidence is coherence.** Both coherence contrasts moved in the opposite direction on the first eleven open radii, where the solver imposes no twist shift. The transport contrast also fell there, by more than on closed lines. In NT the odd-mode transport score fell by 9.09 while mode 4 fell by 8.16. In PT the control odd-mode score was already negative and mode 3 moved upward. These are not uniform, mode-by-mode transport reversals.

**Timing matters.** At the origin, the two connections give the same interior U to numerical precision despite different end traces. The mean odd-mode coherence scores reverse in each half and across all 16 evolved observations. But mode 4 also evolves: in the first half, NT potential and density U **increase** by 3.72 and 5.51 pp. Across all observations the NT potential U decrease (0.436 pp) narrowly misses the repeat gap (0.455 pp). Transport U drops much more in the first half (NT −13.23, PT −12.93) than the second. The response has not demonstrated stationarity.

[Individual modes and U](records.csv) · [Both repeats, changes, thresholds and open comparison](contrasts.csv)

## What survives across the separatrix

For each scale, take the **NT − PT difference** in shell-integrated turbulent ion transport. The original statistic $D$ subtracts the contribution of modes 3–5 from that of modes 1–2. Negative means the middle modes contribute more to the signed difference; positive means the longer modes contribute more. The [other two measures](../../../../e10/SEP.md#signed-scale-diagnostics) use density and drift 20 mm apart, or a smooth split at 80 mm projected wavelength.

**All four pairings of unchanged runs and the changed pair have negative closed and positive open means** for all three statistics in the primary window. The same holds with only the middle 12 poloidal cells and over the full +2 to +32 µs window. The following are full-shell late means, in 10²⁰ ions/s. Brackets span all four A pairings, not confidence intervals.

| Statistic | A closed, x1–11 | B closed | A open, x12–34 | B open |
|---|---:|---:|---:|---:|
| Original D | −5.80 [−5.87, −5.72] | −15.29 | +11.67 [+11.49, +11.85] | +17.79 |
| Two points, 20 mm | −9.93 [−9.94, −9.93] | −2.72 | +13.04 [+13.01, +13.08] | +14.13 |
| Smooth, 80 mm | −7.97 [−7.98, −7.96] | −1.65 | +12.99 [+12.95, +13.04] | +14.19 |

![Radial contrast in both connections and regional means under three scale definitions](crossover.png)

**The sign survives regionally, not at a fixed cell.** At x11, the last closed cell, D changes from +25.46 to −20.60. The two-point and smooth statistics change in the opposite direction, −8.45 → +1.03 and −3.22 → +4.81. All three remain positive at x12. The two physical-scale measures weaken substantially inside, even as the fixed-band contrast strengthens. In the first half, open D is negative even in the controls (−8.38 vs −5.21 in B); there is no original-band crossover to retain in that window.

This pair shows that the original odd-mode coherence preference **is not required for the regional signs during this short response**. It does not show that the crossover is independent of the boundary. All six runs inherit turbulence created with A. One state per shape and 32 µs cannot resolve the long-run effect. Next: clarify the intended mapping with the authors before comparing a full-turn connection, independent starts or longer runs.

[All 34 radii by window and arm](radial.csv) · [Regional and adjacent-cell contrasts](shaping.csv)

## Checks and cost

- **Six complete trajectories, 102 observations.** The closed-region potential traces matched the assigned connection at all 102 observations (worst relative error below 3.01×10⁻¹²); the alternative missed by at least 1.27. The two NT controls came from [E3](../../../E3/restart-errors.md). Four new runs used 55,370 accepted steps, 98 step caps and 254,939 right-hand-side calls. [Clocks and errors](audit.csv)
- **Validity.** From restart to final time, particle inventories changed by less than 0.11% and species kinetic energies by less than 0.65%. Each run had 309–561 nonpositive ion density observations and 1,147–1,377 nonpositive ion parallel-temperature observations at positive density across 221,184 evolved cell-times. All cells remain included. The open-end streaming estimates are not numerical sheath fluxes. No complete source or loss budget, confinement or exhaust inference. [Inventories and validity counts](inventories.csv)
- **Verification.** Two reductions reproduced the tables byte for byte. An independent direct Fourier calculation reproduced the scores and every evolved decision. Five strict outside-range flags at the origin differ under roundoff where B and both A endpoints agree within 10⁻¹². We retain the frozen outputs and interpret no such flags at time zero.
- **Resources.** 36.87 new L40S lease-hours (€54.20 GPU base). Estimated €55.99 including staging, watchdogs and the hourly disk/IP allowance, before tax, persistent storage and transfer. Not an invoice. Verified 156 new branch objects (597,447,479 bytes) at private logical prefix `e10/sep-phase-01/` and eight preparation objects at `e10/sep-prep-01/seed/`. Verified all dedicated instances, disks, IPs, security groups and temporary watchdog access absent. No training or sealed test access.

[Hoffmann et al., Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff) · [TCV ensemble](https://doi.org/10.5281/zenodo.20146930) · Research notes, not an author-endorsed correction.
