# Which comparisons survived the checks?

[Results](README.md) · [Plan](PLAN.md) · [Scoring](SCORING.md) · [Reproduction](REPRODUCE.md)

## Every start accounted for

196 trajectories, 496,007 accepted steps out of 532,000 requested.
No retries, timeouts or missing trials. All 154 completed trajectories
passed both the full and hybrid-active screens through the last step.
None needed a pressure correction. This does not guarantee that the
seeded mode remained isolated.

| Connection | NT finished | PT finished | Accepted steps | Eligible 4 µs sign pairs / 12 |
|---|---:|---:|---:|---:|
| C · original | 14 | 14 | 76,000 | 12 |
| T · straight plasma | 14 | 0 | 68,943 | 0 |
| F · straight field | 0 | 0 | 47,064 | 0 |
| Z · both straight | 14 | 14 | 76,000 | 12 |
| O · free nonzonal ends | 14 | 14 | 76,000 | 12 |
| R · reverse field | 14 | 14 | 76,000 | 12 |
| N · shared nodes | 14 | 14 | 76,000 | 12 |

Each shape and connection has two cold controls and six sign pairs.
At 4 µs, 60 of 84 pairs passed, six had both signs but failed isolation,
and 18 lacked endpoints. The earlier 2 µs saves also give 60 usable
pairs; none replaces a missing primary endpoint. [Roster and budgets](runs.csv).

## Both mismatches caused failures at the same radius

All 42 stopped runs first refused a proposal with nonpositive **electron
parallel temperature at x7**, at a parallel end. This is a closed line,
not the inner radial boundary (x0) or a sheath. The proposals had positive
densities and perpendicular pressures. Temperatures below describe the
reported rejected node, not an accepted plasma state.

| Shape · rule | Last accepted time (µs) | First full flag (µs) | z0 / z15 | Electron T∥ (eV) |
|---|---:|---:|---:|---:|
| NT · F | 2.894–2.930 | 2.878–2.914 | 4 / 10 | −4.30 to −0.015 |
| PT · F | 2.040–2.057 | 2.028–2.044 | 9 / 5 | −4.79 to −0.320 |
| PT · T | 3.212–3.322 | 3.194–3.298 | 14 / 0 | −10.33 to −0.008 |

41 refusals occurred at stage 1 and one at stage 3. Each log marks a
pending proposal. We checked the recorded node against the declined
state and reconciled committed and declined ledgers separately. Across
the entire 42 proposals, 184 species–Gauss points lost parallel thermal
positivity, all at x1–10. No x0 proposal needed a correction in any
accepted step. The 42 failed runs used the outer limiter before stopping;
it first acted **before** 2 µs in all 14 PT F runs. All 546 saved frames
passed the cumulative full screen at their own clocks; 532 were also
untouched. The later flags occurred between the last save and refusal.

Why not use the 14 T completions in NT? At 4 µs the injected mode held
at most 0.00090% of the odd nonzonal power. The even/odd RMS ratio was
0.314–8.63, above the 0.1 ceiling. The raw T/C k4 ratio was 1.92–2.90,
**not** an isolated gain comparison. Neither T nor F isolated a mode
at 2 µs in either shape. F had no 4 µs saves, so no estimate of the
plasma × field interaction is available.

## Controls, fields and conservation

- **Replication.** All [24 comparisons](replication.csv) of C against
  the archived signs passed: two shapes × two modes × three settings
  × two clocks. Maximum relative gain error 2.53 × 10⁻¹⁰ or less;
  minimum unshifted signed cosine above 0.99999999999999.
- **Isolation.** Among the 60 eligible endpoint pairs, minimum injected
  share 99.9747%, maximum even/odd RMS 0.02712, maximum relative gain
  change across sensitivities 3.52 × 10⁻⁵, minimum sensitivity cosine
  above 0.99999997. All 12 primary and intermediate receiver checks
  passed. The half-step and half-amplitude settings test sensitivity;
  they are not statistical replicates.
- **Field.** Independent physical-space finite-element solves checked
  [350 post-start fields](field_check.csv) against their own saved charge.
  Maximum relative L2 error 9.66 × 10⁻¹⁵; maximum point error below
  4.16 × 10⁻¹² V. The interpolation formula predicted the signed trace
  jump within 7.62 × 10⁻¹⁵ V. The largest relative signed trace error
  was 2.89 × 10⁻⁶ after subtracting the two nearly equal fields.
- **Budgets.** Heating 1 MW per species within 2.4 × 10⁻¹³ MW on saved
  intervals. Maximum relative particle residual 2.82 × 10⁻¹³. Maximum
  raw energy discrepancy 1.024 × 10⁻⁵ of initial energy. The field
  operator is not reciprocal: the two charge–potential work products
  need not match. Subtracting the measured discrepancy leaves at most
  1.86 × 10⁻⁸. This accounting does not establish local energy accuracy.
  Among C, N, O and R the peak absolute nonreciprocal work fraction was
  about 1.58 × 10⁻⁶ in each, despite their very different k4 gains.
- **Independent reduction.** Direct sine/cosine sums and a separate
  screen reader checked all 252 pair–clock records, 7,800 marginal
  shares, 72 comparison decisions, specificity and receiver switches.
  Maximum relative gain difference below 8.35 × 10⁻¹⁴, including the
  contaminated T and F responses. The maximum absolute marginal
  difference was 3.06 × 10⁻¹³ in a failed T comparison and below
  3 × 10⁻¹⁶ for isolated responses. For weak components the roundoff
  bound scales inversely with the square root of the mode's power
  share. Neither cross-check changed any scientific threshold.

Private archives and declined states stay off Git. The CPU worker,
independent shutdown host and their dedicated disks and IPs were
removed after off-host verification. No GPU work or new kinetic runs.
