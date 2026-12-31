# E10 · Four-moment shaping atlas pilot

[Plan](PLAN.md) · [Timing and errors](pilot.png) · [Reproduction](REPRODUCE.md) ·
[Solver and reducer](../../../../e1/gyrofluid/atlas) · [Viewer template](explorer.html)

**21 matched startup snapshots, no matched transport windows.** All four
continuations stopped by 18.65 µs. The earliest requested 100-frame
window starts at 870.02 µs. The four-moment solver cannot yet supply
the late-time shaping atlas. Neither cold start passed the
[expansion gate](PLAN.md). No wider sweep ran.

The offline atlas overlays Gkeyll and four-moment radial profiles at the
two pilot coordinates. Select NT or PT, measured slopes or cold, then
a paired time. Move the linked cursor to read both values, their signed
difference and, under full precision, their ratio. The separate
**Gkeyll-only map** covers the 220 available training cases at four
powers, not 220 fluid predictions. Selecting a tile opens that case's
own terminal Gkeyll window. Missing coordinates stay blank. The
populated viewer and site-level data stay private.

![Coverage, time of the first invalid trace and last matched radial errors](pilot.png)

## What the overlap shows

Both shapes have κ=1.7 and 1 MW input per species. The solver reused
the [positive-stage benchmark](../positive/README.md) at Ny24, with
no resets or later kinetic fields. “Measured slopes” means a real
kinetic perturbation on a **modified** background with the original
two inner radial density slopes. It is not a forecast from shape and
power alone. “Cold” continues from the deck initial state without an
imposed perturbation.

| Case and start | Screened / paired saves | First invalid trace (µs) | Last pair (µs) | Last accepted time (µs) |
|---|---:|---:|---:|---:|
| NT −.60, cold | 3 / 7 | 6.177 | 14.002 | 14.442 |
| PT +.60, cold | 3 / 8 | 6.464 | 16.000 | 17.216 |
| NT −.60, measured slopes | 1 / 3 | 10.525 | 14.002 | 14.794 |
| PT +.60, measured slopes | 0 / 3 | already flagged at handoff | 18.000 | 18.640 |

All 21 pairs have density support at all 34 interior radial cells.
Only **7/21** also passed the cumulative model screen up to the
sample. A trace is the extrapolated value at a cell boundary. A
trace failure disqualifies a trajectory even if the integration
points inside the cells still have positive pressure.

For example, at 14.002 µs in NT with measured slopes, radial relative
L1 errors were **1.20% in density, 1.57% in electron temperature and
0.28% in ion temperature**. But instantaneous turbulent particle
flux, electron heat and ion heat errors were **64%, 111% and 76%**.
That snapshot was already flagged. Near-identical bulk profiles can
hide both a local pressure failure and large differences in the small
fluctuations that carry heat and particles. These are averages over
binormal position alone, not established transport. Near-zero
reference fluxes make point ratios especially unreliable.

[All dispositions](runs.csv) · [126 profile comparisons](errors.csv) ·
[21 saved states](trace.csv)

## Where the solver failed

**All four rejected updates lost ion parallel pressure at radial cell
0.** The 34-point midplane profiles use cells 1–34. They cannot see
this innermost cell. Nor would checking cell means alone have caught
the failure. The [pressure limiter](../positive/METHOD.md) only
redistributes low moments at x≥11, not in this growth region.

| Run | Bad nodes in rejected proposal | First node T∥ᵢ (eV) | T∥ᵢ from the same cell's weighted means (eV) |
|---|---:|---:|---:|
| NT cold | 1 | −0.582 | 237.1 |
| PT cold | 8 | −0.072 | 264.9 |
| NT measured slopes | 1 | −2.095 | 252.7 |
| PT measured slopes | 1 | −0.234 | 248.5 |

This post hoc check covered **all** nodes in the four rejected
first-stage proposals. All 11 bad nodes were at x0 in the ions.
Density and perpendicular pressure remained positive. Temperatures
in the right column use the Jacobian-weighted conserved variables,
not an average of temperatures. Those positive means do not show
that a correction would preserve the waves or recover transport.

In both cold runs the first invalid ion trace at x0 **preceded the
first pressure correction anywhere** (NT 6.177 vs 6.903 µs; PT
6.464 vs 9.000 µs). The earlier cold controls were also untouched.
So the new limiter did not trigger that first trace failure by acting
at the wall. This timing does not identify which unmodified term did.

[Rejections](stops.csv) · [Accepted corrections](activity.csv) ·
[Stage ledgers including the declined steps](stages.csv)

## Cost and scope

18,544 accepted steps took 1,761.7 summed lane-seconds, about
95 ms per step. If all 220 cases survived their original archive
lengths at that throughput, 180,783 intervals × 1,000 steps would
cost about 4,771 lane-hours. At four lanes per worker with perfect
packing that is 1,193 PRO2-S hours, **about €266 in worker compute**
or €420 including a dedicated guardian per worker and the planning
allowance for disks and IPs. This is a rough extrapolation from
short, failed prefixes. It excludes setup, taxes, storage, transfers
and idle time. No project-wide speedup follows.

The actual pilot posted **€0.1432 net** across six dedicated line items
at closeout, within its $25 cap. Cumulative posted investigation
charges were €148.96 (about $157.85), before later adjustments, tax,
storage and transfer. All four outputs were archived privately and
read back before retirement. Both machines, dedicated volumes,
temporary IPs, security groups and watchdog credentials were removed
and verified.

These are two previously inspected training cases, not independent
validation or an isolated triangularity effect. No network, new
Gkeyll run or sealed measurement entered the pilot.

Credit: Antoine C. D. Hoffmann and the Gkeyll TCV team.
[Dataset](https://doi.org/10.5281/zenodo.20146930) ·
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
