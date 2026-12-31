# E10 · Can a conservative limiter discretization reach the growth endpoint?

[Previous panel](../spatial/README.md) · [equations](../spatial/METHOD.md) ·
[initial radial drive](../spatial/EDGE.md).

All 32 previous growth integrations lost positive electron parallel
temperature at a Gauss point in the first open radial cell x12, z0 or
z15. The initial local budget at the failing native PT node pointed
to the parallel transport operator rather than the direct sheath debit.
The measured growth modes originate near x0–1 instead. Test the spatial
operator next, not a velocity-order change or a new training run.

## Intervention

Keep the same two-species four- and six-moment equations, closure,
charges, heating target (1 MW per species), time integration and
polarization solve. Still eight evolving nodal values per scalar in
every cell. On the last closed line x11 and all open lines x12–35,
replace radial and parallel polynomial transport with two equal
control volumes per direction using the same two Gauss states.
Use a shared conservative flux on each internal and external
interface and the corresponding electrostatic work. Use departure-node
moments and potential for the open-end loss, with the same escape
threshold. Keep y DG everywhere and all three DG directions on x0–10.
This is a fixed spatial scheme, **not** a detector, data-dependent
fallback, pointwise repair or removal of the failing cells.

Keep distinct the old extrapolated polynomial checks and the traces
used by the hybrid scheme. Require positivity of means and evolved
nodes at every stage; stop on first failure or nonfinite value. Check
six-moment implied fourth-order Gram compatibility independently.
Retain all failed attempts. Report the **original** face/corner screens
even if the new flux does not use a polynomial trace there. Do not
promote a run that fails an earlier screen to primary physical success.
Log loss, heating, particles, electric work and nonreciprocity. Require
a semidiscrete balance test before advancing.

## Starts

Same inspected training pilots 00194 NT and 00222 PT. Same 36 × Ny × 16,
120° sector, authentic [replay clocks](../autonomous/STARTUP.md).
No neural inputs. No future measurements. Derive potential from charge
at every stage. Both orders start with zero local central heat fluxes.
Growth origins, **not** cold or kinetic restart claims:

| Shape | Ny | Frames | Nominal µs | Sector k | Reference gain |
|---|---:|---|---|---|---:|
| NT | 24 | 4→5 | 8→10 | 11 | 147.90 |
| PT | 24 | 6→7 | 12→14 | 7 | 33.07 |
| NT | 48 | 4→5 | 8→10 | 11, 22 | 206.20, 289.73 |
| PT | 48 | 6→7 | 12→14 | 7 | 18.82 |
| PT | 48 | 5→6 | 10→12 | 22 | 183.54 |

Before any new evolution, an input-only screen confirmed the following
fixed projections admit the stated rows. **Every projection preserves
every lower moment cell mean and all eight charge coefficients** to
roundoff. No clipping or choice of favorable frames.

| Arm | Orders | Attempts | Input |
|---|---|---:|---|
| native | 4,6 | 20 | Unchanged; same eight NT rejections. PT starts already have invalid extrapolated traces. |
| ends | 4,6 | 20 | Keep every density and flow coefficient. Remove z-odd second-moment coefficients only on open lines at z0,15. Retain the original bad trace flags. |
| radial | 4,6 | 20 | Previous modified background plus measured common radial density coefficient at x0,1. |
| flat | 6 | 10 | Exact previous [modified background](../spatial/ADMISSION.md), no restored common slopes. |
| rule | 6 | 10 | Same as flat plus [two-cell estimate](../spatial/EDGE-PLAN.md) instead of measured slopes. |
| cold | 4,6 | 8 | Same frame 0→1 with no artificial perturbation. |

88 attempts; 80 admitted integrations. 1,000 and 2,000 equal SSPRK3
steps per growth interval, 1,000 for cold. The radial, flat and rule
arms have initially positive projected faces and corners; they keep
every nonzero binormal mode of every supplied coefficient. The
two-cell rule applies **only at initialization**, not repeatedly.
The ends arm changes some thermal modes. None of the modified arms
repairs or replaces a rejected primary case.

## Scoring and interpretation

1. **Numerics:** compare native PT, flat and cold against the matching
   archived runs with byte-identical input. Record accepted time and
   first failed stage, location, signs and closure tests. Count the
   2 µs numerical completions and physical passes separately. The
   intervention succeeds at removing the previously universal
   growth stop only if all matched native PT and flat trials reach
   the endpoint. Check whether failures move to another cell or
   moment. No inference that one component of the change alone caused
   an improvement.
2. **Growth:** use the previous cell-mean electron density amplitude
   metric, all x,z, prescribed modes including both NT fine modes.
   Score phase and slope separately, always against the same native
   trajectory, not its modified initial state. For complete pairs
   require both steps in 74–295 NT or 16.6–66 PT at Ny=24 and within a
   factor of two of the indicated gain at Ny=48, at most 10% step
   sensitivity (relative to finer step) and all strict physical
   screens. Report missing endpoints, not last-saved substitutes.
3. **Slope test:** compare six on radial vs flat and rule vs radial
   on each fully matched pair. Test whether restoring radial structure
   improves absolute log-gain error vs the kinetic reference and
   whether rule lies closer to measured-slope evolution than flat
   does. A difference requires two similarly initialized complete
   trials, and a physically meaningful win requires the screens.
   No training or coefficient tuning.
4. Neither the existing native comparisons nor a successful modified
   evolution would demonstrate spatial convergence, 2 ms turbulence
   or a minimum number of moments.

Credit: Antoine C. D. Hoffmann and the Gkeyll TCV team.
[Dataset](https://doi.org/10.5281/zenodo.20146930) ·
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
