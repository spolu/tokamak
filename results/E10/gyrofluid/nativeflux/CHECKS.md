# Native pair · verification and limits

[Result](README.md) · [Plan](PLAN.md) · [Before launch](START.md) · [Scoring](SCORING.md) · [Replay interpretation](REPLAY.md) · [Directional comparison](CHANNELS.md) · [Post hoc entry analysis](ENTRY.md)

## Exact equality failed before the observer started

Both processes used the same executable and archived SM90 library on distinct H100s. Both used the stock integrator through frame 4. At frame zero, both passed the original nine-field G₀ check, with maximum scaled RMS 1.15 × 10⁻⁷ versus the 5 × 10⁻⁵ limit. That is not an exact replay. **869,943 of 995,328** raw coefficients already differed. The initial electron-density relative L2 difference was 3.90 × 10⁻¹⁶ and the largest scaled difference across any channel was 8.89 × 10⁻¹⁴. By accepted step 10, clocks differed by 0.0389 ns; by step 100, 7.22 ns. The observer did not cause these pre-switch differences. We did not isolate their source.

| Cold replay | Frame 4 (µs) | Frame 5 (µs) | k11 gain | Accepted through frame 5 | RHS calls through frame 5 |
|---|---:|---:|---:|---:|---:|
| New stock | 8.000578161 | 10.001119497 | 147.6737× | 4,217 | 19,027 |
| New observed | 8.002467733 | 10.002885365 | 147.5637× | 4,202 | 18,965 |
| Historical stock | 8.001235935 | 10.001198973 | 147.9023× | 4,211 | — |

No new packet pair was numerically identical across all nine channels at any of the ten saves. At frame 5 all 995,328 values differed. At their own native clocks, observed versus stock electron-density relative L2 was 0.00762%, electron parallel momentum 4.11% and potential 5.76%, across the full polynomials. Entry differences for those same quantities were 0.0238%, 28.24% and 22.04%. A near-perfect **one-mode density** comparison is not equality of the plasma state.

- Whole-grid cell-mean k11: observed versus stock signed cosine 0.99999949 at entry, 0.99999912 at the end. Final amplitude ratio 1.00327, relative phase −0.0541° (stock relative to observed). The joint electron-slope and joint charge cosines at frame 5 are 0.99999737 and 0.99999670.
- Both new replays pass the **historical** wave checks. Largest timestamp difference across the ten matched tags versus the archive: 0.005652 µs, below 0.01 µs. Largest relative gain discrepancy 0.229%, below 1%. Minimum whole-wave cosine for the two frames versus historical stock 0.9999959, above 0.999. Matching **accepted-step numbers** instead gives clock differences up to 36.92 ns between the new runs and 25.48 ns between observed and historical stock. No resampling or clock adjustment.
- The exact new-control requirement failed. Do not claim unchanged diagnostics or a measured observer effect. The primary decision remains unresolved. No retry, alternative tolerance or substitute trajectory. No independent estimate of a nondeterminism floor.

[Runs](runs.csv) · [Accepted clocks](clocks.csv) · [Raw equality](replay.csv) · [Fields](fields.csv) · [All ordinary k11 saves](replay_wave.csv) · [Shape comparisons](comparisons.csv)

## Stage accounting on the observed path

Accepted updates **3,355–4,202**, inclusive: 848 updates and 2,544 retained stages. The native solver called the RHS 3,837 times during this interval: 639 rejected stage-2 attempts and five rejected stage-3 attempts contributed 1,293 discarded calls. No discarded contribution entered an integral. The upstream stage-2 counter also counts stage-3 failures; subtract those before reconstructing total attempts. Accepted dt 1.1812–3.9240 ns. Native clocks and accepted stage times agree. Ten contiguous bins have 84 or 85 updates each.

| Check | Electron | Ion | Charge (ion − electron) |
|---|---:|---:|---:|
| Nodal first-face reconstruction, pooled relative RMS | 2.28 × 10⁻¹⁶ | 2.49 × 10⁻¹⁶ | — |
| Spatial sum vs collisionless RHS, pooled relative RMS | 6.14 × 10⁻¹⁴ | 4.72 × 10⁻¹⁴ | — |
| Physical density increment, relative error | 1.16 × 10⁻¹³ | 3.03 × 10⁻¹³ | 1.73 × 10⁻¹³ |
| Undivided J-weighted increment, relative error | 1.25 × 10⁻¹³ | 3.41 × 10⁻¹³ | 1.89 × 10⁻¹³ |
| Integrated power / measured increase − 1 | +1.03 × 10⁻⁵ | −9.44 × 10⁻⁵ | −5.17 × 10⁻⁶ |

The charge error using the larger species increment was 1.43 × 10⁻¹³ physical, 1.59 × 10⁻¹³ undivided. The planned flux, linear and electron squared-norm bounds were 10⁻⁸, 10⁻⁶ and 10⁻³. Whole-wave RMS at both clocks exceeded 10⁻¹³ n₀. Net two-ring electron k11 squared-norm increase: 21,930.76 times the initial norm squared. The signed background and net jump integrals were +5,478.68 and +4,443.14 initial units. All of these checks concern only the observed path.

- J differed from its y-cell average by at most 4.66 × 10⁻¹² of its global maximum. The actual undivided and average-J physical action fractions agree within 2.0 × 10⁻¹² across all three channels and the five retained rate pairs. No exact axisymmetry assumption. The raw first-face lifts cancel against continuous radial hats to 3.40 × 10⁻¹⁵ or better in the independent pooled test. This does not imply zero indirect coupling through the evolving state.
- At the **first accepted RHS, z8 only**, the independent velocity integral and both weak lifts reproduce all six measured surface terms to 3.30 × 10⁻¹⁶ relative L2 or better. The electron mean-speed term opposed k11 at all 96 velocity cells. The background part was positive in 80 and negative in 16, summing to +2.327/µs there. The ion net jump was −0.899/µs at this location, versus +0.134/µs across all z at entry. Do not generalize a local sign or infer a required number of velocity moments.
- An independent decoder used opposite-y differences, direct trigonometric sums, explicit Gauss formulas and the native clock counters. It agreed on **894 checks**, including all 627 term-by-channel signed actions over the full interval and ten bins. Maximum absolute action difference 8.89 × 10⁻¹⁵, maximum gain difference 8.53 × 10⁻¹⁴. Relative pooled defects of the individual SSPRK stage and update increments were below 3.0 × 10⁻¹⁰. An independent inversion of the two-node parallel lift checked another 152 values, maximum absolute discrepancy 3.73 × 10⁻¹². The ordinary parallel interfaces cancel to relative 1.31 × 10⁻¹⁶ (kinetic) and 7.89 × 10⁻¹⁴ (P).

[Interval](interval.csv) · [Stage errors](stages.csv) · [Increment closure](closure.csv) · [First-stage lift](witness.csv) · [Velocity contributions](velocity.csv)

## Physical and operational limits

The low-order checks below count a point once if either species fails density, parallel variance or perpendicular pressure positivity. They test stored moments, not the distribution itself. The counts agree across all three kinetic replays. There are 13,824 cell means, 110,592 Gauss sites, 110,592 one-sided corner values and 82,944 one-sided faces. A face fails if any of its four Gauss sites fails.

| Frame | Bad means | Bad Gauss sites | Bad corners | Bad faces |
|---|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 192 | 48 |
| 2 | 0 | 0 | 240 | 144 |
| 3 | 0 | 48 | 384 | 288 |
| 4 | 0 | 96 | 528 | 384 |
| 5 | 0 | 96 | 672 | 384 |

These kinetic polynomials remain **inadmissible as direct fluid restarts**. The clean P start is not the native polynomial. One selected training example, short startup, 24 binormal cells, k11 near Nyquist. No claim about developed transport, held-out accuracy, physical necessity of a particular numerical flux or solver speedup. [Validity by direction](validity.csv)

Both processes exited 0, after 4,722.24 and 4,902.53 overlapping wall seconds. Verified all 60 private objects (624,883,652 bytes) off-host. Both lease limits held. Independent checks confirmed removal of the worker and shutdown guardian, both IPs, both boot volumes and both security groups; temporary access revoked. The first local log decoder expected the layout marker at a line boundary. The native first-step prompt had no newline. The corrected decoder accepts only the known prefix or a standalone marker and still rejects duplicates. No simulation rerun. Two reductions and a separate run of the published code reproduced 27 tables (1,917 rows) and three figures; 509 tests passed.
