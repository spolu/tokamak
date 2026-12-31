# E10 · Spatial DG resolves the starting field but fails at the limiter

[Plan](PLAN.md) · [input screen](ADMISSION.md) · [equations and work](METHOD.md) ·
[radial drive](EDGE.md) · [source](../../../../e1/gyrofluid/spatial) ·
[previous moment hierarchy](../hierarchy/README.md).

**Neither four nor six moments per species reproduced the instability.**
In all 32 growth integrations, the first nonpositive Gauss-point
temperature was electron T∥ in the first open radial cell next to the
limiter. Gkeyll's perturbation grows elsewhere, in the innermost two
radial cells. Cell averaging hid a problem at the limiter.

* The initial binormal potential gradient has **5.9–11.1% relative
  error** on the six targeted origin/mode comparisons. The solver
  reconstructs the field from the ion and electron densities, never
  from measured potential.
* An independent [background diagnostic](EDGE.md) explains why this
  does not guarantee growth. The common density slope cancels out
  of charge, **but not transport**. At the same potential, eliminating
  the binormally uniform subcell background cuts one initial E×B
  drive term by more than half.
* A two-cell reconstruction from three density averages recovered
  **87–96% of the lost term** at the six target modes and beat three
  standard stencils in all 12 additional comparisons. It has not
  been used for time evolution. These are two inspected training
  shapes, not a held-out test.

![Missing drive and reconstruction](edge.png)

## What ran

Two 1 MW training shapes from the [native replays](../autonomous/STARTUP.md),
κ = 1.7, δ = −0.60 and +0.60. Complete tensor P1 spatial polynomials
for both orders: 64 and 96 evolving scalars per cell, respectively.
Both use a bi-Maxwellian third-moment lift; only six evolves it.
The full spatial diagnostics authenticate the lower four moments per
species. They do **not** contain the complete heat-flux polynomials.
Compared with the older finite-volume hierarchy, initialization,
numerical fluxes and four-moment heat closure all differ. This is
not a controlled velocity-only or spatial-only substitution.

| Start | Planned | Rejected before evolution | Stopped during evolution | Reached target |
|---|---:|---:|---:|---:|
| Native NT growth | 8 | 8 | 0 | 0 |
| Native PT growth | 12 | 0 | 12 | 0 |
| Modified background growth | 20 | 0 | 20 | 0 |
| Cold symmetry checks | 8 | 0 | 2 | 6 |
| **Total** | **48** | **8** | **34** | **6** |

The 40 admitted integrations produced 40 receipts. The panel returned
nonzero status because solvers stopped on physical violations, not
because of an allocation timeout. No retries, clips, masked cells,
random perturbations, neural inputs or reinitialization. A stopped
trajectory is never scored as an endpoint.

## A limiter failure is not an instability measurement

At NT frame 4, every cell average passes. The electron parallel
temperature inside the first open cell is already negative at
96 Gauss points on the original grid and 192 on the refined grid.
All are in the two end cells (x12, z0 or z15). In fact, the first
such NT failures are at frame 3 on both grids. PT has positive
Gauss states through frame 8, but both shapes have bad extrapolated
traces starting at frame 1. This is stricter than the earlier
[cell-mean check](../autonomous/STARTUP.md). A negative reconstructed
point does not mean a negative cell average.

The native PT starts run as diagnostics. Their invalid face and
corner traces disqualify them at the start. In all twelve attempts
the first failing evolved node has negative electron parallel
temperature in x12 at the upper end (z15, Gauss node 4). The
first Euler substage fails after **2–3 accepted steps at ≈2 ns**
or **5–6 at ≈1 ns**. The failing trial state is only 6–8 ns past
initialization, versus the 2,000 ns target. Halving the timestep
does not remove the failure. With six moments, the implied fourth
moments already fail the necessary Gram test at the very first Euler
stage in every native PT case. This is a closure incompatibility,
not a measurement of the actual kinetic fourth moments.

### Which term cools that node?

[Initial thermal budget](thermal.csv), x12 y0 z15, Gauss node 4,
upper side of the first open cell. Compute the instantaneous rate
of t = 2(H−P)/n − u² by differentiating the conserved variables:

$$\dot t=[2(\dot H-\dot P)-2u\dot M+(u^2-t)\dot n]/n.$$

On the original PT grid the temperature starts at **4.85 eV**.
The parallel direction of the DG flux, not the direct sheath
term, gives the largest negative contribution at that instant.
The sheath term partly offsets it.

| PT frame 6, Ny 24 | Initial dT∥e/dt (eV/ns) |
|---|---:|
| Parallel volume and centered interior flux | −0.910 |
| Parallel penalty | −0.118 |
| Direct sheath flux | +0.258 |
| Collisions and sources | +0.054 |
| Radial terms | −0.022 |
| **All terms** | **−0.737** |

Both orders share the same initial low-moment rates. The parallel
flux term includes the boundary cell's weak volume integral **and**
its interior interface. The direct sheath flux is the separate
external surface contribution. The field and acceleration terms
nearly cancel in the temperature derivative. A frozen-rate crossing
time of 6.6 ns is diagnostic, not a proposed timestep. This split
does not exonerate the boundary condition or identify a unique
kinetic drive.

## Same charge and perturbations, different background

The [separate contrast](ADMISSION.md) removes binormally uniform
nonconstant spatial coefficients of the lower moments, removing only
the **common** part from the two densities. No changes to means,
nonzero y modes or charge beyond roundoff. But the change to the
background is substantial: 6.6–8.0% relative norm in nₑ and 11.9–14.4%
in electron M₂∥. On PT frame 6 the same node now starts near 75.6 eV.
These are not native restarts or substitutes for rejected cases.

![Stopped prefix amplitudes](prefix.png)

In **all 20 modified growth trials**, the first nonpositive evolved
temperature is electron T∥ at x12, now at the *lower* end. Six moments
last longer than four, but their closure-implied fourth moments fail
a necessary realizability check well before the stop. The first
six-moment Gram failure is at the **upper** end of x12, in iterations
starting 0.156–0.267 µs after initialization. Each modified trial already
has nonphysical extrapolated traces or corners by 0.101 µs.

**Six delays the temperature stop by 2.52–2.91×** across the ten matched
comparisons. The last accepted time ranges from 0.244 to 0.421 µs for
four and from 0.614 to 1.221 µs for six. Halving the timestep changes
these times by at most 4 ns. This does not establish spatial convergence
or longer physically valid evolution.

Last saved **positive Gauss-node** samples at the finer timestep:

| Shape | Ny | k | Four: time / gain | Six: time / gain | Native gain at ≈2 µs |
|---|---:|---:|---:|---:|---:|
| NT | 24 | 11 | 0.40 µs / 0.81× | 1.20 µs / 1.35× | 147.90× |
| NT | 48 | 11 | 0.40 µs / 1.33× | 1.20 µs / 5.59× | 206.20× |
| NT | 48 | 22 | 0.40 µs / 1.08× | 1.20 µs / 2.58× | 289.73× |
| PT | 24 | 7 | 0.20 µs / 0.93× | 0.60 µs / 0.93× | 33.07× |
| PT | 48 | 7 | 0.20 µs / 0.95× | 0.60 µs / 1.10× | 18.82× |
| PT | 48 | 22 | 0.20 µs / 0.58× | 0.60 µs / 1.21× | 183.54× |

**Different horizons.** Some modes do grow in the modified runs, but
the reported prefix gains above one follow earlier screen failures.
The 5.59× at k11 is neither a 2 µs gain nor a physically eligible
result. No interpolated native value or extrapolated model gain. The two NT 48 rows use one trajectory
per order and timestep. The two PT 48 rows start at different frames.

## Cold starts, conservation and limits

The four-moment solver completes all four symmetry controls to
the first output (about 2 µs). Six completes both NT controls.
Both six-moment PT controls stop on electron T∥ at x35, z0 after
556 accepted steps (1.113 µs). The cold starts have no added
perturbation. Passing the time horizon is not passing the trace
screen.

**None of the six numerical completions pass the full physical screen.**
All have at least one invalid saved trace or corner. Their final nₑ
fluctuation RMS stays below 2.5 × 10⁻¹³ n₀, versus 3.0 × 10⁻⁹ to
1.83 × 10⁻⁸ n₀ for those kinetic controls. This does not distinguish
an absent numerical seed from a missing amplifier.

Across 424 saved states, including origins and stopped prefixes:

| Check | Upper bound on absolute error relative to initial total |
|---|---:|
| Species particle balance | 5.63 × 10⁻¹³ |
| Energy including field | 5.27 × 10⁻⁵ |
| Integrated nonreciprocal field work | 5.21 × 10⁻⁵ |
| Energy residual after accounting for nonreciprocity | 2.13 × 10⁻⁶ |

The plane solve with the post-solve twist is **not self-adjoint**.
Its measured work defect is material. Realized net fluid core heating
was 1 MW per species within 1.4 × 10⁻¹³ MW in all 384 recorded
intervals, excluding the failed substage and unsaved tail.
This is not a measurement of native heating.

Neither timestep refinement nor a small energy defect makes a failed
physical trajectory usable. The comparison cannot decide how many
velocity moments suffice. It does not show convergence of the native
short-wave instability, recovery of turbulence or transport, or speedup.

**Next controlled test:** separate the field-aligned end-cell
representation from the radial drive. Preserve the two inner radial
slopes and full charge while testing a conservative boundary flux and
a basis that keeps parallel pressure positive at the limiter. Verify
the temperature budget before interpreting an instability gain.
No extended trajectory or neural training here.

## Evidence

* [Original and target input screens](admission.csv) · [all 36 native
  frame locations](location.csv) · [background changes](background.csv).
* [Attempts](runs.csv) · [first failed stages](stops.csv) ·
  [time traces](trace.csv) · [mode amplitudes](modes.csv) ·
  [selected prefixes](prefix.csv) · [initial and last saved steps](initial_steps.csv).
* [Growth bands and references](gains.csv) · [step pairs](pairs.csv) ·
  [complex mode comparisons](phase.csv) · [complete cold endpoints](fields.csv).
* [Initial rate components](components.csv) · [summaries](tendency.csv) ·
  [drive decomposition](drive.csv) · [radial estimates](radial.csv) ·
  [individual cell contributions](sites.csv) · [additional snapshots](edge.csv).

Blank cells mean undefined, not evaluated or no eligible endpoint,
never zero. All density modes use the √2 one-sided RMS convention
below Nyquist. Potential y-odd coefficients are proportional to the
binormal cell-average derivative: multiply by 2√3 × 100 V / Δy.
Both amplitudes and phase errors include all x,z including the twist
layer. Energy and time conventions: [method](METHOD.md).
[Reproduction](REPRODUCE.md).

Credit: Antoine C. D. Hoffmann and the Gkeyll TCV team.
[Dataset](https://doi.org/10.5281/zenodo.20146930) ·
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
