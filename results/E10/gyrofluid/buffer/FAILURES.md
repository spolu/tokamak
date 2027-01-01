# What stopped the buffered solver?

[Results](README.md) · [Stops](stops.csv) · [Declined proposals](declined.csv) · [Static tests](blocks.csv)

**All eight runs passed their previous refusal. The next failures were
not the same roundoff problem.** Seven lost electron parallel pressure
inside the DG core. The eighth lost a conserved ion pressure margin
at the inner boundary. Every failure occurred at stage 1. Every
arithmetic and Jacobian-weighted cell mean remained admissible.

## First flags and failed proposals

The first **active** invalid corner in every run was an ion at z0,
x2 or x3. These warnings came **before** the refused step, not at
its reported point. Six full screens failed there. The two measured
PT starts had an earlier full-only flag on electrons at inactive x12
corners (12.440 / 12.447 µs). All cold and NT measured-slope saved
frames still passed the cumulative screen: their first failures came
between the last save and the refusal. No accepted prefix passed the
full or active screen through its last step.

| Start | First active flag (µs) | First refusal location | Reason |
|---|---:|---|---|
| NT cold | 14.744 / 14.870 | x2, z0 both | Electron parallel pressure |
| NT perturbed | 14.980 / 15.086 | x2, z0 both | Electron parallel pressure |
| PT cold | 20.119 / 20.094 | x1, z0 / x0, z15 | Electron pressure / ion line total |
| PT perturbed | 20.181 / 20.581 | x1, z0 both | Electron parallel pressure |

Across the seven electron refusals, **eight** Gauss points had
nonpositive parallel temperature (two in coarse PT cold). The range
was −1.147 to −0.086 eV versus **+85.0 to +129.1 eV** in the same
cells after Jacobian-weighted averaging of the conserved fields.
At fixed density, momentum and perpendicular pressure, the two
Gauss points on each affected radial line had positive combined
thermal energy. Redistributing total energy between them can recover
Gauss positivity, but **not** full vertex positivity with those
line totals. The offending cells are outside B's x0 action.

In fine PT cold **all Gauss points were valid**. Two x0, z15 ion
vertex lines, y6 and y12, each had positive total density and
perpendicular pressure but negative parallel thermal energy. Their
weighted-line temperatures were −0.235 and −1.260 eV. This time the
preserved totals themselves rule out a positive radial-pair repair.
The ordinary x0 map independently refused precisely those two cells
and passed the other 3,070 across all eight proposals.

[All bad Gauss points](points.csv) · [Bad x0 line totals](lines.csv) · [Pair vs cell witnesses](feasibility.csv) · [Exposure](parent.csv)

## How much locality is possible?

We asked this question **after** seeing the stops. The [block scan](BLOCKS.md)
uses every untouched x0–10 cell from the eight declined proposals,
including locations the worker never reached after a refusal. These
are correlated snapshots, not 33,792 independent trajectories.

The letters identify directions in which a correction may move
material **within one cell**. For example, xz means the four vertices
at each fixed y endpoint form one block. The test preserves charge at
every vertex, and weighted density, parallel momentum, total kinetic
energy and perpendicular pressure per species in each block. This
relaxes the old x-only constraint. It does not exchange across cells.

| Allowed directions | Infeasible at 10 immediate sites | x0, of 3,072 | x1–10, of 30,720 | Total infeasible |
|---|---:|---:|---:|---:|
| x | 10 | 2 | 165 | 167 |
| y | 9 | 656 | 211 | 867 |
| z | 4 | 646 | 22 | 668 |
| xy | 8 | 0 | 64 | 64 |
| **xz** | **0** | **0** | **0** | **0** |
| yz | 3 | 267 | 9 | 276 |
| xyz | 0 | 0 | 0 | 0 |

The ten sites (eight bad Gauss cells and two bad x0 line-total cells)
are a subset, not additional observations. Only xz and full-cell
redistribution worked everywhere among these seven partitions. xz
retains both binormal endpoint totals. That does not preserve every
spatial coefficient or guarantee the correct instability.

For xz, **energy alone** sufficed at all eight immediate electron
sites. Among the 427 initially invalid x1–10 cells, 426 could admit
an energy-only repair. At x0 only 206 of the 1,176 invalid cells
could. The broader witness can also redistribute momentum and
perpendicular pressure and, where required, both densities by equal
increments. Independent re-extrapolation verified positive vertices
and Gauss states. Maximum scaled block residual 1.40 × 10⁻¹³ and
absolute charge change 8.89 × 10⁻¹⁶ n₀ across all feasible witnesses.
**No xz trajectory ran.**

## Conservative does not mean small

There were 88,994,304 accepted B x0 cell proposals, of which
17,501,828 changed. No accepted B correction saw a bad incoming x0
Gauss point. The corner rule acted earlier. The largest scaled
line/cell/charge residuals were 1.18 × 10⁻¹⁵, 2.28 × 10⁻¹⁶ and
2.27 × 10⁻¹⁶. The outer filter never used pressure exchange.

| Start | Cumulative n moved (%) | Cumulative H moved (%) |
|---|---:|---:|
| NT cold | 0.204 / 0.205 | 0.315 / 0.372 |
| PT cold | 0.387 / 0.390 | 1.25 / 1.84 |
| NT perturbed | 0.245 / 0.249 | 2.21 / 3.45 |
| PT perturbed | 0.447 / 0.483 | **17.2 / 32.4** |

These are half the absolute, volume-weighted changes of **all** inner
corrections, summed over accepted stages with weights 1/6, 2/3 and 1.
Normalize by initial whole-domain particle count or kinetic plus field
energy. Repeated movement counts repeatedly. Values are not net inputs,
nor the contribution of the extra 2⁻⁴⁰ blend alone. The movement in
the perturbed PT runs is large and sensitive to step size. At the
common 20.001 µs save, it already amounted to 15.2 / 26.1% of initial
energy. By contrast B and V agreed within 0.16% in RMS and at cosine
≥0.99975 on the 18 shared post-intervention cold saves.

Across the panel, maximum saved particle residual 2.81 × 10⁻¹³;
1 MW per species within 2.1 × 10⁻¹² MW at interval saves. Raw global
energy discrepancy reached 1.11 × 10⁻³, dominated by nonreciprocal
field work. The compensated residual was ≤2.24 × 10⁻⁶. Small global
balance errors do not establish local accuracy.

[Changes](intervention.csv) · [Shared clocks](overlap.csv) · [Trace](trace.csv) · [Full accounting](REPRODUCE.md)
