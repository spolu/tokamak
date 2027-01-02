# E10 · Can nine fields replace the distribution?

**[Gkeyll’s radial upwinding feeds the wave too](nativeflux/README.md).**
On the instrumented NT trajectory, the first radial jump adds 20.26%
of the increase in k11 electron-density power, versus 16.83% in the
four-moment model. At entry, the common radial slope differs mainly
at the first radial face. The opposite mixed slope differs almost
entirely at the two parallel end faces. Exact replay failed before
instrumentation: this is trajectory accounting, not an intervention.
[Entry rates](nativeflux/entry.png) · [Growth](nativeflux/growth.png) ·
[Controls](nativeflux/CHECKS.md).

**[Removing numerical transfer weakens the wave](mixing/README.md).**
Eliminating the speed variation acting on the mean density jump cuts
k11 growth from 100.4× to 24.2×, against Gkeyll’s 147.9×. The phase
improves, but the radial peak remains wrong. The first face cancels
in the field solve; differential drift converts that density pattern
into a nonzero electron source. Neither intervention recovers the wave.
[Comparison](mixing/response.png) · [Radial dynamics](mixing/timing.png) ·
[Mechanism](mixing/MECHANISM.md).

**[A numerical penalty feeds k11 while damping total squared density](projected/README.md).**
Projecting the shifted field avoids the earlier k4 surge but barely
changes the radial wave. In the first 0.2 µs the common radial slope
falls to 47% of its initial amplitude. By 10 µs the two radial coefficients
exchange power in the opposite direction to the same stencil on Gkeyll
fields. A varying numerical speed acting on the large mean density jump
adds k11 power at that snapshot. The [dynamic test](mixing/README.md)
above follows up on that observation.
[Trace dynamics](projected/radial.png) · [Slope exchange](projected/MECHANISM.md) ·
[First-face penalty](projected/NUMERICS.md).

**[The fluid loses a slope concentrated at the first radial interface](slope/README.md).**
At 10 µs the two facing traces carry 96.7% of the four squared k11
slope norms in Gkeyll, 50.4% in the fluid. None of eight conservative
changes recovers the wave. A separate static check reproduces the
kinetic lower potential trace by projecting, rather than interpolating,
the shifted upper field.
[Radial traces](slope/radial.png) · [Slope rates](slope/rates.png) ·
[Field connection](slope/MECHANISM.md).

**[Different drifts sustain k11 growth](drift/README.md).**
Giving both inner cells the same mean binormal velocity cut NT k11 gain
from 101× to 0.35×. Keeping only their velocity difference restored
the inner peak and cut the whole-mode phase error to 0.14°, but
overshot the amplitude by 51%. No variant beat the unchanged seed’s signed cosine.
[Growth](drift/growth.png) · [Sensitivity](drift/response.png) ·
[Charge and slopes](drift/MECHANISM.md).

**[Why k11 peaks in the wrong radial cell](flux/README.md).**
Changing how the field and plasma are multiplied at the first interface
increased NT k11 gain from 101× to 1,001× in 2 µs (Gkeyll: 148×).
The smaller common component carries 2.25% of kinetic power in the pair.
Replacing just that component in the saved endpoint restores the right
peak in 16/16 comparisons. No autonomous variant did.
[Face tests](flux/contrast.png) · [Two-cell split](flux/pair.png) ·
[Budget](flux/BUDGET.md).

**[Shared nodes pass short survival, not kinetic recovery](node/README.md).**
Six of eight shared-node trajectories reached 32 µs with clean screens,
including all four cold starts. No original control reached that clock.
Cold k4 lost its majority, but onset came late. With measured initial
slopes, the NT model put 93% of k11 power in the second radial cell at
14 µs vs 25% in Gkeyll. The mismatch began before the first inner
pressure correction.
[Cold starts](node/cold.png) · [Radial phase](node/phase.png) ·
[Spectra](node/spectrum.png) · [Checks](node/AUDIT.md).

**[The field connection amplifies the wrong wave](twist/README.md).**
Using one twist shift per shared radial node cut k4 gain **918× NT
and 102× PT** at 4 µs. The k11 and k7 gains changed by −1.7% and
+6.1%. Reversing the potential copy moved the k4 peak to the other
parallel end in both shapes. NT still favored k4, and the mismatched
connections left the plasma-only effect unresolved.
[Growth](twist/gain.png) · [Peak location](twist/location.png) ·
[Mechanism](twist/MECHANISM.md) · [Checks](twist/AUDIT.md).

**[Equal seeds still grow the wrong wave](buffer/README.md).**
In PT, k4 gained 1,683× more than k7 by 6 µs before any correction.
In NT, k4 gained 2,825× more than k11 by 4 µs; the 6 µs comparison
failed isolation. The seeded and spontaneous k4 waves had the same
spatial pattern up to one complex factor. The buffered correction
extended all eight starts, but none reached 32 µs.
[Probes](buffer/probes.png) · [Pattern](buffer/signature.png) ·
[Survival](buffer/timeline.png) · [Next failures](buffer/FAILURES.md).

**[Inner boundary: the cold fluid grows the wrong wave before the first correction](inner/README.md).**
At 6 µs, k4 held 84–98% of fluid fluctuation power in both shapes.
Gkeyll peaked at k11 NT and k7 PT. The conservative vertex repair
kept all four cold prefixes clean, but 0/12 trajectories reached
32 µs. A roundoff-scale margin explains why feasible vertex states
can fail conversion. A tiny extra conservative move passed all 3,072
archived cells **offline only**.
[Waves](inner/wave.png) · [Survival](inner/timeline.png) · [Method](inner/METHOD.md).

**[Shaping atlas pilot: 21 matched snapshots, no transport windows](atlas/README.md).**
Both cold starts and both measured-slope continuations stopped by
18.65 µs. The first rejected proposals all lost ion parallel pressure
at radial cell 0, outside the 34 profile radii. The preceding 2 µs
survival result did not extend to an autonomous shaping map.
[Timing and radial errors](atlas/pilot.png) · [viewer source](atlas/explorer.html).

**[Conservative pressure limiter: 104/104 seeded runs finish; 32 pass the physical screen](positive/README.md).**
Four moments amplify NT k11 on both grids within the preset bands.
On the refined grid the kinetic spectrum peaks at k22, not k11;
the fluid peaks at k17. Across all 20 physically admissible NT
trajectories the best integer alignment is a −2 cell shift, but the
unchanged start still has higher pattern cosine. These are modified
backgrounds, not unmodified native successes.
[Growth](positive/growth.png) · [spectrum](positive/waves.png) ·
[shifts](positive/shifts.png) · [method](positive/METHOD.md).

**[Subcell geometry: 79–81% less initial cooling, still 0/104 seeded completions](geometric/README.md).**
Every failed ring had positive cell averages. The local energy
marginals admit positive parallel pressure at all sampled sites,
but fixing the raw third moments rules out a compatible pressure
redistribution under the assumed fourth moments in 48/72 runs.
[Pressure test](geometric/PRESSURE.md) · [plot](geometric/pressure.png) ·
[matched survival](geometric/survival.png).

**[Limiter: 8/8 cold controls pass, 0/104 seeded runs finish](limiter/README.md).**
Using the same measured densities, reconstructing the static geometry
inside cells cut upper-end voltage-drop errors from 49–88% to 1.6–1.7%
on 27 additional snapshots. This was an offline field diagnostic,
not a correction to the trajectories.
[Voltage](limiter/VOLTAGE.md) · [plot](limiter/voltage.png) ·
[stops](limiter/stops.png).

**[Spatial DG: accurate initial field, failed growth tests](spatial/README.md).**
The 32 admitted growth runs all stopped at the limiter. At fixed
charge, a common radial density slope accounts for nearly all the
change in one initial E×B drive term. A three-average rule recovered
87–96% of that term's loss, not the instability.
[Mechanism](spatial/EDGE.md) · [plot](spatial/edge.png).

**[Autonomous 4 / 6 / 9 / 12 moments per species](hierarchy/README.md).**
None restored the early growth. Resolving charge inside spatial cells
substantially improved the instantaneous field calculation. [Growth](hierarchy/growth.png).

**A short step is much easier than radial transport.** A gyrofluid rule with
one previous observation cut the squared error of the next ion-density
fluctuation by **82% on closed lines and 55% on open lines** vs persistence.
For changes in the radial profile, the reductions were **38% and 47%**.
The same rule describes much of Deep XL's motion. It does not generate
turbulence from initial conditions.

**[Reverse transfer: fit on neural output, score on Gkeyll](REVERSE.md)** ·
[Ion heat: the same heat flux can look uphill or downhill](HEAT.md) ·
[1,020-point Deep XL map](dense.png) · [Validation and matched errors](heat.png)

[Plan](PLAN.md) · [Frozen tests](TRANSFER.md) · [Equations and literature](METHOD.md) ·
[Coefficients](fits.csv) · [Aggregate errors](scores.csv) · [Paired cases](steps.csv)

![Ion-density skill from rotation, an instantaneous equation and aligned memory](motion.png)

## Motion vs evolution

Fit on eight Gkeyll training simulations, then freeze. At each origin,
read nine fields at t and t−2 µs and the static geometry. No neural
network or distribution function is used in the forecast. Compare the
result to the next frame, 2 µs later. Repeat within each of 16 Gkeyll
validation tails, and separately within 16 stored **warm** Deep XL MSE
rollouts. Scores are ratios of squared errors to persistence, median over
runs. **Lower is better, 1 means no improvement.**

| Ion density fluctuation | Gkeyll closed | Gkeyll open | Deep XL closed | Deep XL open |
|---|---:|---:|---:|---:|
| Rotate at the mean E×B speed | .335 | .629 | .328 | .645 |
| Rotation + instantaneous moment equation | .245 | .499 | .259 | .498 |
| Same + history shifted by half a period | .245 | .499 | .260 | .498 |
| Same + aligned history | **.182** | **.450** | **.186** | **.446** |
| One rounded rule across regions and species | .185 | .454 | .190 | .452 |

The aligned rule beat the instantaneous one on **16/16** Gkeyll simulations
in **each** region. It also beat a same-size instantaneous fit with separate
electric, streaming and magnetic coefficients in all 16. With second-order
rather than fourth-order differences the first comparison still held in
16/16 per region. On Deep XL, wins were 16/16 closed and 14/16 open.
Similar numbers on neural trajectories mean similar predictability, not
that the neural fields match the simulation.

**What did history buy?** Move each ring at its own mean E×B velocity.
Let R be the predicted change left over from continuity in that frame,
L the last observed change in that frame, and R₋ the preceding predicted
change, transported to the current frame. The pilot fit on closed lines
gave **0.714 R − 0.299 L − 0.267 R₋**. R alone left 24.5% error,
R + L left 20.5%, R + R₋ left 19.4%, all three left 18.2%.
A single rounded correction **⅔ R − ¼ (L + R₋)** worked nearly as well.
None of this requires an unobserved heat flux: even the density equation,
whose leading-order drift fluxes are available, benefits from history.
Time integration and unresolved spatial structure are alternatives to
kinetic memory. A fixed-position Euler step of the same PDE at the archive
cadence left **266%** error. That is not a test of a subcycled solver.

## Does this also recover radial profiles?

Not to the same extent. Rotation alone moves an eddy without changing
the ring average. Fit coefficients separately for profile changes; integrate
over all y and the **interior** field-line segment, not a whole flux surface.
These are not the midplane profiles in the shaping atlas.

| Field · Gkeyll | Fluctuation closed / open | Profile closed / open |
|---|---:|---:|
| Electron density | .196 / .413 | .691 / .512 |
| Ion density | .182 / .450 | .619 / .526 |
| Electron magnetic-moment density | .262 / .409 | .635 / .527 |
| Ion magnetic-moment density | .180 / .432 | .610 / .533 |
| Electron perpendicular change beyond density | .345 / .526 | .640 / .559 |
| Ion perpendicular change beyond density | .246 / .510 | .699 / .532 |

## Where does the missing kinetic moment matter?

On the **four** validation runs with full third-moment labels (1 MW),
give the instantaneous equation the *true present* parallel flux of
perpendicular energy as an extra regressor. Compare the same four runs,
not the 16-run medians above. Each entry is closed / open fluctuation error.

| Field | Instantaneous | + measured M3⊥ | + history only | + both |
|---|---:|---:|---:|---:|
| Electron magnetic-moment density | .343 / .499 | .336 / .488 | .292 / .430 | .291 / .425 |
| Ion magnetic-moment density | .269 / .501 | .268 / .496 | .207 / .448 | .206 / .446 |
| Electron perpendicular change beyond density | .475 / .622 | .428 / .576 | .397 / .552 | **.362 / .510** |
| Ion perpendicular change beyond density | .336 / .592 | .329 / .590 | .283 / .538 | .278 / .535 |

**History beat adding M3⊥ alone in all four cases for all four rows in
both regions.** But after removing the part proportional to density, the
electron channel clearly benefits from both. This is a linear test of one
moment in one term, not proof that all higher moments are redundant.

For that missing parallel electron energy flow itself, gradient + field-line
transform left .503 error on closed lines and .754 on open lines. Adding
the electron–ion relative particle flow changed those to **.498 and .610**.
The same three terms left **.950 and .844** for ions. Try an electron
current term specifically in the open region before assuming that one
temperature-gradient closure fits both species. The labels here are
residuals about a linearized bulk flow, not pure kinetic heat.

## Limits

One training shape pair, two validation shape pairs, correlated time
samples. No sealed tests. The 2 µs rule uses the observed potential at
each step. It does not solve polarization, parallel momentum, parallel
energy, recycling or sheaths. No autonomous stability, conservation or
speedup claim. A decisive test would compare subcycled and two-frame
closures with self-consistent potential on the same initial conditions,
including radial fluxes and the temperature response to power.

Gkeyll TCV scan: Antoine C. D. Hoffmann, Manaure Francisquez, Tess N.
Bernard, Ammar Hakim, Gregory W. Hammett and the Gkeyll team.
[Data](https://doi.org/10.5281/zenodo.20146930) ·
[Paper](https://doi.org/10.1088/1741-4326/ae4eff). Numerical diagnostic,
not experimental validation.
