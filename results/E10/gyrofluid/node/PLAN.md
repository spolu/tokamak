# E10 · Does the shared-node field recover the later wave?

**Freeze before integration.** At 4 µs, a [shared-node twist](../twist/README.md)
cut the response to an artificial k4 seed by factors of 918 NT and 102 PT.
That is neither a cold-start result nor a comparison to later Gkeyll
phases. Test those questions separately. No new kinetic runs.

## Fixed panel

Reuse the four original, initially clean [buffered starts](../buffer/PLAN.md),
not the signed probes, stopped states or late restarts. Two inspected
training cases: 00194 NT and 00222 PT, κ = 1.7, δ = −0.6 and +0.6,
1 MW per species. For each shape:

- **Cold:** replay frame 0, no imposed fluctuation, random noise or reset.
- **Measured slopes:** original admissible radial contrast from the native
  replay at frame 4 NT (~8 µs) or 6 PT (~12 µs). This keeps the initial
  nonzonal modes and the innermost measured radial density slopes. It is
  not the full native polynomial or a continuation from the cold lane.

Run both C (original cell-centered field shift) and N (same shift law at
shared radial nodes) at 1,000 and 2,000 SSPRK3 steps per output interval.
Use one executable. Both keep the identical plasma connection, four
moments per species, Ny24, geometry, source, numerical flux and work,
[buffered pressure rule](../buffer/STATIC.md), full and active screens.
Use the selected field map on charge and charge rate at every stage.
The initial potential can differ between C and N; the conserved inputs
must be identical. Verify both maps against independent real-space plane
solves at every origin. No kinetic or neural inputs after initialization.

Use the first native replay interval, then actual E0 clocks through frame
16 (~32 µs from cold, not 32 µs after the perturbation). **16 trajectories,
324,000 maximum steps**: 2 maps × (16 + 16 + 12 + 10) intervals ×
(1,000 + 2,000). One bounded CPU panel, no retries or adaptive additions.
Keep the archive of the prior B trajectories as an independent reference;
C is the contemporaneous control. Preserve the previous [admission and
failure accounting](../inner/PLAN.md). A declined proposal advances no
clock. Never turn a stopped prefix into a terminal observation.

## Decisions

Use electron density cell means, equal weights over x and z, the
one-sided nonzero binormal spectrum of each y ring and Nyquist once.
Mode gain is amplitude divided by the **actual** starting amplitude;
report no gain or phase for an unresolved mode (RMS ≤10⁻¹³ n₀).
For the complex mode vectors a (fluid) and b (kinetic), report the real
part, magnitude and argument of ⟨a,b⟩/(‖a‖‖b‖), conjugating a. No fitted
phase, position or time shifts. For comparisons use the same origin and
clock, replay for the first endpoint, E0 thereafter. A pass requires
cumulative full physical screens at each stated endpoint, including
intermediate accepted stages. Report the active screen separately.

1. **Cold k4.** At the last full saves of the prior cold B runs, frame 7
   NT and 10 PT, require C to reproduce a resolved k4 with ≥90% of
   nonzero power. At both timesteps call k4 suppressed if N's k4 RMS
   is ≤0.1 times its paired C value and its share is <50%. Missing or
   failed controls are unresolved. Report k4 returns separately: every
   resolved, k4-dominated (≥50%) N save from frame 3 to 16, maximum
   amplitude and power share, first 10⁻⁴ and 1% total fluctuation
   crossings, and the replacing peak, x,z location and power. Absence
   through an early stop is not absence through frame 16. A quiet
   plasma does not count as correct onset.
2. **Measured growth and phase.** Test the same three successive
   endpoints as [before](../buffer/growth.csv): frames 5–7 at k11 NT
   and 7–9 at k7 PT. Compare **directly to Gkeyll**, not just the old
   fluid. Require gain within a factor two of kinetic, signed cosine
   ≥0.70 and higher than holding the initial mode fixed, at all three
   endpoints and both timesteps. Report the amplitude and phase tests
   separately, the last endpoint in particular, and the paired change
   from C. Require the two numerical gains to agree within 10% of the
   finer result. Show raw values even on flagged prefixes. Check C
   against archived B at all six shape–frame pairs per timestep (gain
   difference ≤1%, signed C/B cosine ≥0.999); mark affected historical
   comparisons unresolved on failure. A failed C screen precludes a
   physical paired improvement but cannot erase a direct N comparison
   to Gkeyll. Include spectra, k4 competition and whole-pattern cosine.
3. **Survival and cold onset.** As before, count a start only if it
   reaches frame 16 fully clean at both timesteps. Test ≥3/4 starts.
   For each shape also require both cold 1% crossings within one frame
   of Gkeyll and both frame-16 RMS values within a factor two of it.
   Report time and cause of every stop, first corrections and flags,
   conserved totals, heating, nonreciprocal field work and signed
   midplane snapshot comparisons wherever genuine matching data exist.

Never pool the two shapes to rescue a failed test. Distinguish a missing
or contaminated endpoint from an observed miss. These are short, already
inspected training examples, not evidence for a new physical boundary,
late transport, a shaping map or a speedup.
