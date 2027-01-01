# E10 · The boundary repair preserves the wrong wave

[Plan](PLAN.md) · [Method](METHOD.md) · [Survival](timeline.png) ·
[Wave comparison](wave.png) · [Reproduce](REPRODUCE.md) ·
[Solver and scoring](../../../../e1/gyrofluid/inner)

**No trajectory reached 32 µs.** The new correction kept all four
cold trajectories free of recorded violations up to their last
accepted step. But they grew the wrong density fluctuation. By 6 µs,
**before the first correction**, mode 4 held 84–98% of the fluid
fluctuation power. Gkeyll peaked at mode 11 for negative triangularity
(NT) and mode 7 for positive triangularity (PT).

The numerical failure and the wave mismatch have different diagnoses.
All eight corrected trajectories stopped at a check sensitive to
roundoff, not because conservation made a positive state impossible.
A tiny extra conservative adjustment passed on all 3,072 archived
inner cells. That is a **static** result, not a successful trajectory.

![Mode spectra at the last matched cold snapshots and fraction of power in the first two radial cells](wave.png)

## What ran

Two previously inspected training cases, NT 00194 and PT 00222,
κ = 1.7, δ = −0.6 / +0.6, 1 MW **per species**. Four moments per species,
eight spatial coefficients per scalar, 24 binormal cells. The model
solves for potential from charge each Runge–Kutta stage. It never uses
later kinetic fields, neural predictions, or an imposed cold seed.

- **Cold:** start at frame 0. **Perturbed:** start at NT frame 4
  (8 µs) or PT frame 6 (12 µs) with measured perturbations and radial
  density slopes on a modified background. These are not fresh
  holdouts or the original inadmissible native perturbation packets.
- **G:** repair invalid integration-point pressures at x0, without
  changing density. Diagnostic only. **V:** enforce positivity at all
  eight cell corners at x0. Both preserve nodal charge and each
  species' weighted radial line totals of density, momentum, energy
  and perpendicular pressure. V can move density between endpoints.
- 1,000 or 2,000 SSPRK3 steps per native interval (about 2 or 1 ns).
  Use the original replay interval, then exact E0 output clocks.
  Each run started clean, **not** from a previous failed continuation.
  No retries, timeouts or resets.

## Frozen tests

| Test | Required | Result |
|---|---|---|
| Survival | ≥3 of 4 starts physical through frame 16 at both stepsizes | **0/4** |
| Perturbed growth | Preserve amplitude and signed phase at every old comparison | **2/12 endpoints**, neither shape passed |
| Cold onset | 1% crossing within one frame and final RMS within 2× at both stepsizes | **0/2 shapes**, no final samples |

| Start | G stop (µs) | V stop (µs) | V half-step stop (µs) | Last V frame | Full screen through accepted V steps |
|---|---:|---:|---:|---:|---|
| NT cold | 14.640 | 14.006 | 14.094 | 7 | Both passed |
| PT cold | 20.023 | 16.748 | 16.669 | 8 | Both passed |
| NT perturbed | 14.942 | 10.615 | 10.572 | 5 | Both passed |
| PT perturbed | 19.555 | 13.534 | 13.521 | 6 (origin) | Both failed |

Stop time is the last accepted clock, not the last saved frame.
All four G runs had invalid traces before stopping. Both perturbed
PT V runs first failed the full corner test on electrons at x12
(12.440/12.447 µs), before the x0 correction. These outer corners
are inactive in the hybrid scheme; the active test passed through
all eight V prefixes. It cannot waive the full test.

![Accepted duration, trace violations, first correction, refusals and cold RMS](timeline.png)

[Runs](runs.csv) · [Paired decisions](paired.csv) ·
[Stops](stops.csv) · [Saved budgets](trace.csv)

## Was growth preserved?

**Prescribed perturbation: no post-correction phase endpoint.** All
four G handoffs matched the old full states exactly. All 21 available
pre-intervention cuts and domain RMS values matched exactly. Only
these unmodified G samples stand in for the old solver. The comparison
is numerical even when an old sample had already failed its screen.

NT k11 grew 100.62× / 100.64× in V at the two step sizes versus
147.90× in Gkeyll. Both V cosines to Gkeyll were +0.714 to +0.715.
This is the one matched time that passed both comparisons. It came
at 10.001 µs, **before** the first V action at 10.525/10.526 µs.
V missed the next two NT frames and all three PT frames at both step
sizes. Those ten missing endpoints fail, not zero amplitude or phase.
At the one shared subframe after the first V action in each perturbed
run at 1,000 steps, target amplitudes differed from G by <0.002%.
Those diagnostics contain no phase vector.

**Cold: the old wave survives, not the kinetic one.** On the nine
common saved clocks after the first V action but before G acted,
V and G at 1,000 steps agreed to 2.1% in RMS; the signed, unshifted
cosine of the complete fluctuation was ≥0.9988. All nine G samples
were flagged; all nine V samples passed. That agreement does not
extend to weak individual modes. For example, PT k7 at 16 µs had
a V/G amplitude ratio of 13 and cosine +0.119, yet held only
3.1 × 10⁻¹⁰ of V power.

| Last common cold sample | Gkeyll RMS / n₀ | V / V half step | Gkeyll peak (share) | V k4 share | Gkeyll / V power in x0–1 |
|---|---:|---:|---|---:|---:|
| NT, 14.002 µs | 1.925% | 0.531% / 0.340% | k11 (32.0%) | 97.72–99.56% | 95.2% / 25.0–25.4% |
| PT, 16.000 µs | 3.017% | 0.00431% / 0.00429% | k7 (86.8%) | 99.989–99.993% | 99.5% / 32.4% |

In both shapes the strongest fluid radial bin was x3, not x0,
and its strongest parallel bin was z0, not z7. These are separate
marginals. The two end planes held 44–55% of fluid power versus
5–9% in Gkeyll. At 6 µs the same fluid peaks already appeared,
though RMS was only 3.7–5.4 × 10⁻¹¹ n₀ NT and 1.3 × 10⁻¹² n₀ PT.
The x0 correction cannot have selected the initial k4 peak. These
measurements do not distinguish seed spectrum, numerical amplification
and physical instability. The cold model has no deliberately matched
kinetic seed. Halving the step also changed late NT amplitude markedly.

First saved RMS >10⁻⁴: Gkeyll frames 5/7 (NT/PT); V frame 7 NT,
not observed PT. Gkeyll exceeded 1% at frames 6/8. No V trajectory
reached that threshold at a saved clock. The flagged G PT run reached
it at frame 10, two frames late. No extrapolation.

[Growth](growth.csv) · [Controls](controls.csv) · [Cold crossings](onset.csv) ·
[Power](density.csv) · [All modes](spectrum.csv) · [Location](location.csv) ·
[Post-action comparison](effect.csv) · [Short prefixes](prefix.csv)

## Why did V stop?

G continued past the old Gauss pressure failures by 0.148–2.807 µs,
then refused a nonpositive incoming ion density at x0 in all four runs.
V never saw a bad x0 Gauss point in the accepted updates or the
eight refused proposals. Instead every refusal occurred on an
**inner ion corner** during the check after converting the repaired
vertices back to Gauss values. The checks were right to stop.

Positivity and conservation were compatible on these proposals. In all 3,072 V cells, a
constructive interior state preserved both species' line totals and
nodal charge while making all vertices positive. No whole-cell fallback
was necessary. What failed was the numerical margin of this particular
map near a nearly empty endpoint.

1. Re-evaluating the eight reported sites at 60 and 90 decimal digits
   gave identical rounded diagnostics. The incoming extrapolated ion
   densities were negative. The shared correction left small positive
   values, 2.30 × 10⁻⁸ to 1.36 × 10⁻⁶ in units of n₀. All eight
   then used the energy-only branch, leaving momentum unchanged.
2. At fixed momentum m, total energy H and perpendicular pressure P,
   parallel thermal energy is $Q=H-P-m^2/(2n)$. A density decrease
   $nQ/(H-P)$ reaches Q = 0. At these sites that decrease was only
   **9.70 × 10⁻¹⁷ to 4.73 × 10⁻¹⁶** in units of n₀. All eight were
   below one unit roundoff times the sum of absolute contributions
   to the extrapolated density. Rounding just the high-precision
   Gauss state to binary64 flipped one sign on re-extrapolation.
   The original worker did not save its failed intermediate projection;
   this test diagnoses sensitivity, not its exact rounding path.
3. **Post hoc static test:** after the analytic repair, move each
   affected pair a further 2⁻⁴⁰ of the distance toward a state with
   the same charge and strictly positive pressure. Of 3,072 cells, 607 needed repair.
   Two algebraically equivalent vertex evaluations flagged 13 cells
   in union before this extra move and none after. The maximum extra
   change to any Gauss component divided by the largest incoming
   component in that cell was 3.58 × 10⁻¹³. Maximum scaled line
   residual <5.2 × 10⁻¹⁶, absolute charge drift <4.5 × 10⁻¹⁶ n₀.
   The C++ map accepted all 3,072 results unchanged. **No buffered
   trajectory ran.** Positivity alone does not make the inferred
   near-vacuum velocity physical.

[Feasibility](feasibility.csv) · [Conditioning](reserve.csv) ·
[Analytic check](../../../../e1/gyrofluid/inner/reserve.py)

## Conservation, profiles and scope

Of 60,249,600 accepted V inner cell proposals across three stages,
7,688,874 changed. Cumulative direct redistribution moved at most
0.198% of the initial whole-domain particle inventory and 0.203%
of initial total energy. These are weighted half-absolute changes,
not net sources. Maximum scaled line/cell/charge residuals across
both schemes were 1.15 × 10⁻¹⁵ / 1.99 × 10⁻¹⁶ / 2.03 × 10⁻¹⁶.
No perpendicular-pressure exchange occurred in the outer filter.
Small positive temperatures can still be very close to zero.

Across the 55 saved intervals, deposited power agreed with 1 MW
per species within 1.9 × 10⁻¹² MW. Maximum relative particle
residual 3.16 × 10⁻¹³. Raw energy discrepancy reached 1.18 × 10⁻³
(1.85 × 10⁻⁵ in V alone); after subtracting the measured
nonreciprocal field work, ≤2.24 × 10⁻⁶. These are global checks,
not evidence of correct local transport.

All 67 matched snapshots (12 origins, 55 forecasts) supported 34
interior radii. 51 passed the cumulative full screen, including all
origins. At the last cold V samples, radial relative L1 density errors
were 0.97–0.98% NT and 3.31% PT, but the particle-flux errors were
105–118% and about 100%. The electron heat-flux signs at x12 disagreed
for both NT timesteps. These are single-frame binormal covariances;
a sign near zero is not a resolved transport measurement. There are
no 200 µs means and no basis for a wider shaping sweep or a speedup
claim. The offline viewer includes signed profiles and 220 terminal
Gkeyll references. Only its [empty template](explorer.html) is public.

[Radial errors and signs](errors.csv) · [Direct impulses](intervention.csv) ·
[Previous shaping pilot](../atlas/README.md) · [Previous positivity test](../positive/README.md)

**Next discriminating test:** separate seed selection from amplification
by comparing matched tiny k4 and k11/k7 disturbances before the first
correction. Keep radial and parallel support fixed. A larger run is
not a substitute for that comparison.

Reference: Antoine C. D. Hoffmann and the Gkeyll team,
[dataset](https://doi.org/10.5281/zenodo.20146930) and
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
