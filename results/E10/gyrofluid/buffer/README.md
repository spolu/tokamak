# E10 · Equal seeds still grow the wrong wave

[Plan](PLAN.md) · [Buffered solver](STATIC.md) · [Failure analysis](FAILURES.md) · [Reproduce](REPRODUCE.md)

**The fluid amplifies k4 preferentially.** A larger starting disturbance
alone cannot explain the mismatch with Gkeyll. In positive triangularity
(PT), the same initial density amplitude gave **1,683× more gain** in
k4 than in k7 after 6 µs. In negative triangularity (NT), k4 had
**2,825× more gain** than k11 after 4 µs. The planned 6 µs NT comparison
is **unresolved**: the k11 experiment no longer isolated that mode.

The new conservative margin removed the previous conversion failures.
All eight autonomous runs lasted longer, but **none reached 32 µs**.
The model preserved the earlier fluid growth scores at 12/12 prescribed
endpoints. That did not fix the incorrect phase or transport.

## Same seed strength, different amplification

![Amplitude gains and eligibility for k4 versus the kinetic peak in each shape](probes.png)

We used the same two training cases as [before](../inner/README.md):
00194 NT and 00222 PT, κ = 1.7, δ = −0.6 and +0.6, 1 MW per species.
The electrostatic fluid evolves four moments per species, each with
eight spatial coefficients per cell. It recomputes potential from
charge at each stage. The solver receives no later kinetic fields,
measured potential or neural predictions. These are not new holdouts.

**24 controlled probes.** At the cold start, add a density cosine to
both species without changing charge, velocity or temperatures. Use
the same spatial support for each mode: all parallel cells and the
inner 11 radial cells, uniform within each cell. The mode number counts
cycles across the 24 binormal cells. Run both signs separately and take
half the difference in electron density. This isolates the response
that reverses with the seed. Compare its mode RMS to its own initial
RMS. These are fluid response tests, not kinetic growth rates.

| Shape and time | k4 gain | Kinetic peak mode gain in fluid | Ratio | Decision |
|---|---:|---:|---:|---|
| NT 2 µs | 7.78 | k11 · 0.269 | 28.9 | k4, intermediate |
| NT 4 µs | 1,112 | k11 · 0.394 | 2,825 | k4, intermediate |
| NT 6 µs | 135,205 | k11 · 0.259 | — | **Unresolved** |
| PT 2 µs | 2.04 | k7 · 0.644 | 3.17 | k4, intermediate |
| PT 4 µs | 81.75 | k7 · 0.910 | 89.9 | k4, intermediate |
| PT 6 µs | 3,151 | k7 · 1.872 | 1,683 | **k4** |

Table: primary seed 10⁻¹⁰ n₀ RMS on its support, 1,000 steps per
interval. All 24 probes completed. Neither the probes nor the matching
cold controls needed any correction through frame 3. Halving either
the step or the seed gave the same decisions. At 6 µs all PT gain
ratios were 1,683.04–1,683.18. Even the NT k11 gain itself agreed
across settings, but **42–85%** of nonzero response power had leaked
out of k11. The sign-independent residual was 91–237% of the signed
response, well above the 10% limit. We did not filter the result or
replace the failed endpoint with the earlier one.

[Responses](responses.csv) · [Ratios](ratios.csv) · [Decisions](decisions.csv) · [Conventions](CONVENTIONS.md)

## The imposed and spontaneous k4 waves have the same spatial pattern

![Separate radial and parallel power marginals of the direct k4, unforced k4 and kinetic peak](signature.png)

At 6 µs a single complex multiple of the directly seeded k4 response
accounts for **at least 99.997% of the unforced fluid's k4 power** in
all six comparisons. This is a match of the full complex spatial
pattern after allowing one overall amplitude and phase. It does **not**
mean the waves share an absolute phase: the unshifted cosines were
+0.33 to +0.58 NT and −0.98 to −0.96 PT. No alignment changes a score.

For both shapes the strongest fluid k4 bins were x3 radially and z0
along the field. The initial density cosine had no such localization.
At the primary setting, z0 alone held 45% of seeded k4 power in NT
and 40% in PT. Gkeyll's **own peak modes**, measured rather than
seeded, peaked at x0 and z8 NT or z7 PT. The end planes here touch
the twist connection on closed field lines, not a material wall.

**Why the NT leakage matters.** For a pure odd mode on a uniform
background, shifting y by 12 cells swaps the two signs. If the update
commutes exactly with that shift, the signed difference contains only
odd modes, even with nonlinear evolution. Yet at 6 µs even modes held
1.9–49.4% of NT k11-probe response power. The k4 component matched the
direct k4 spatial response at >99.98% squared coherence. It was not
the only contaminant: k5 was the strongest leak in the half-step test.
The initial packets already broke the ideal symmetry at rounding scale.
These observations identify a strongly amplified spatial response,
not its unique seed, an eigenmode or a particular numerical bug.

[Pattern data](signature.csv) · [Symmetry check](PARITY.md) · [Leakage](parity.csv)

## Longer survival, still no physical completion

![Last accepted clocks with the previous stops and the signed similarity to Gkeyll for measured perturbations](timeline.png)

**Eight autonomous B runs.** B adds a fixed fraction 2⁻⁴⁰ of the
distance toward a strictly positive conservative state to the previous
vertex repair V, at x0 only. Original cold starts had no imposed seed.
Perturbed starts used the original clean measured-slope packets, not
a previously failed restart. They retain the measured disturbance on
a modified background. Each start used 1,000 and 2,000 steps per native
interval. No retries.

| Start | Previous V stop (µs) | New B stop (µs) | Last matched frame | First full flag (µs) |
|---|---:|---:|---:|---:|
| NT cold | 14.006 / 14.094 | 14.892 / 15.046 | 7 | 14.744 / 14.870 |
| PT cold | 16.748 / 16.669 | 20.343 / 20.349 | 10 | 20.119 / 20.094 |
| NT perturbed | 10.615 / 10.572 | 15.188 / 15.294 | 7 | 14.980 / 15.086 |
| PT perturbed | 13.534 / 13.521 | 20.621 / 21.050 | 10 | 12.440 / 12.447 |

Entries give coarse / half step. Stops are last accepted clocks, not
last snapshots. The [survival gate](paired.csv) required ≥3/4 starts
physical through frame 16 at both step sizes; **0/4** passed. All eight
had an active corner failure before stopping. Seven stops lost electron
parallel pressure at x1 or x2, z0. The eighth had an inadmissible ion
line total at x0, z15. No stop repeated the old roundtrip rejection.

**The next numerical constraint is directional.** A static scan of
33,792 core cells from these refusals found 167 where radial exchange
alone could not make every corner physical. Allowing exchange over x
and z, separately at each y endpoint, gave a conservative positive
witness in every cell. That retains the binormal marginals. It has not
been tested in time evolution and cannot explain the earlier k4 growth.
[Detailed failures and conservation](FAILURES.md) · [Extension](extension.csv) · [Runs](runs.csv)

### Preserving a bad forecast

All 12 prescribed perturbation comparisons met the numerical tolerance
relative to the old fluid, versus only two available last time. Ten
were after the first B correction. Amplitude ratios were 0.846–1.457;
the signed cosine to Gkeyll fell by at most 0.0044 relative to the old
solver. **Only the six NT comparisons passed the full physical screen.**
PT had already failed at inactive x12 corners.

- **NT k11:** at 14.002 µs B agreed with the old mode at cosine +0.9994
  at both step sizes, yet its cosine to Gkeyll was **−0.364**, with a
  phase difference of about −135°. The unchanged starting pattern
  scored +0.607. The correction preserved the wrong phase.
- **PT k7:** at 18 µs B put 0.65–1.68% of power in k7 versus 94.5% in
  Gkeyll. Its cosine to Gkeyll was −0.431 / −0.316. This scored better
  than the old −0.812, even though B's direct cosine to the old mode
  fell to +0.409 / +0.576. Passing a one-sided tolerance is not the
  same as reproducing the old wave.

[Controls](controls.csv) · [Preservation](growth.csv) · [Phase](phase.csv) · [All modes](spectrum.csv)

### Cold starts and matched profiles

Both shapes crossed 10⁻⁴ RMS two saved frames late. NT never reached
1% at a save. PT reached it at frame 10, two frames late. Neither
shape reached the final comparison. **0/2 cold gates passed.**

| Last cold save | Fluid RMS / n₀ | Gkeyll RMS / n₀ | Fluid k4 share | Gkeyll peak | Full fluctuation cosine |
|---|---:|---:|---:|---|---:|
| NT 14.002 µs | 0.340–0.531% | 1.925% | 97.7–99.6% | k11 · 32.0% | −0.032 to −0.031 |
| PT 20.001 µs | 3.63–3.65% | 2.93% | 98.7% | k7 · 96.7% | −0.011 to −0.010 |

PT reached a plausible fluctuation magnitude with almost no spatial
agreement. At that last PT snapshot the radial density error was 5.0%
but turbulent particle-flux error was 489–508%, with the opposite
sign at x12. NT errors were 0.97–0.98% and 105–118%, respectively.
Both NT runs had the wrong electron heat-flux sign at x12. These
are single-frame covariances, **not** time-averaged transport.

All 56 matched B snapshots supported 34 interior radii; 48 passed the
cumulative full screen, including eight origins. The local viewer also
retains all 67 old snapshots, not the artificial probes. No 200 µs
average, shaping sweep or speedup claim.

[Onset](onset.csv) · [Spatial power](location.csv) · [Errors](errors.csv) · [Prior atlas](../atlas/README.md)

**Next discriminating test:** isolate how the closed-line twist and
field solve amplify k4 near z0. Measure the same early response while
changing one numerical coupling at a time. Extending the pressure
repair alone cannot remove a wave selected before the first repair.

Reference: Antoine C. D. Hoffmann and the Gkeyll team,
[dataset](https://doi.org/10.5281/zenodo.20146930) and
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
