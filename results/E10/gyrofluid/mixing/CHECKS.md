# Physical, numerical and reproducibility checks

[Experiment](README.md) · [Plan](PLAN.md) · [Method](START.md) · [Reproduction](REPRODUCE.md).

## A stable short run does not establish a safe flux

X preserves aggregate dissipation of both total and combined nonzero squared electron density at the first face. It does **not** preserve the magnitude of total dissipation or a local characteristic bound. In 6,700,934 of 13,824,000 measured stage-site evaluations, D times the applied penalty was smaller than D times the original. It was even negative at **six** sites (five fine, one coarse), despite nonnegative aggregate losses. These are counts of evaluations, not distinct physical locations. No threshold was applied to the sign counter. The records do not retain the magnitudes of those six events.

At the common starting state, eight of 1,536 sites fail the frozen-speed product comparison in X. At each final X state, 60 do. This comparison checks D F against ρ D², where ρ is the maximum frozen flux-Jacobian spectral radius over the four local Gauss sites. It does not divide by D. The maximum measured ρ/λ is .9964. N, P and M pass at both endpoints. These local checks cannot guarantee nonlinear stability. [Bounds](bounds.csv) · [Stage counts](balance.csv) · [Frozen characteristic proof](START.md).

## Short k4 challenge

The cold state and each signed pair were evolved separately. The k4 response is the half-difference of the two electron densities, relative to its own starting amplitude. Frame 2, nominally 4 µs:

| Arm | Full seed, 1,000 | Half seed, 1,000 | Full seed, 2,000 | Guard vs P |
|---|---:|---:|---:|---|
| N | 1.21168× | 1.21167× | 1.21169× | Comparable |
| P | 1.11272× | 1.11271× | 1.11272× | Control |
| X | 1.10882× | 1.10881× | 1.10883× | Comparable |
| M | 1.11025× | 1.11024× | 1.11026× | Comparable |

Every sign and cold control passed cumulative physical screens with no corrections. Minimum k4 fraction of nonzonal odd power >.9999999997. Maximum gain discrepancy vs full coarse <.0013%, minimum signed cosine >.999999997. X/P = .996499–.996503 and M/P = .997778–.997783. Archived N and P checks passed in all six settings. No test of late spontaneous k4 growth. [Responses](probes.csv) · [Guard](guard.csv).

**A warning for M.** The even response is the average of both signs minus the cold run. At 4 µs its RMS is 3.91% of the odd RMS, within the prespecified 10% limit. For the other arms it is at most .0052%. In M more than 99.9999% of the even squared norm lies in the y mean, and 98.17% lies in the first two cells. The maximum is in x1. The absolute signal is tiny, 2.40 × 10⁻¹² n₀ at full seed. The full/half RMS ratio is **2.00004**, not four, and the two patterns have cosine .9999996. At 2 µs the ratio is 1.99993. This is consistent with the maximum selecting opposite extrema under a sign flip, shifting the background at first order in absolute seed amplitude. Two seed sizes cannot establish an asymptotic law. The other arms’ even residuals are near roundoff. [Post hoc definition](EVEN.md) · [Symmetry](even.csv) · [Scaling](scaling.csv).

## Numerical audit

- Eight measured forecasts and 32 compact probes. **40/40 complete, 100,000 accepted SSPRK3 steps and 300,000 RHS evaluations**. No refusals, retries, timeouts, missing saves or pending stages. All 112 saves passed both cumulative screens. No inner action in 115,200,000 two-species stage cells. Outer corrections began at 8.075–8.076 µs in the measured runs. No pressure exchange. Minimum saved Gauss temperature above 3.07 eV. All 96 measured profile errors use 34 radii. These are single-frame covariances, not turbulent averages. [Runs](runs.csv) · [Inner](intervention.csv) · [Outer](parent.csv) · [Errors](errors.csv).
- Heating within 1.20 × 10⁻¹³ MW of 1 MW per species. Largest relative particle residual 1.81 × 10⁻¹³. Maximum absolute raw energy discrepancy 9.40 × 10⁻⁶ of starting energy, nonreciprocal field work 1.02 × 10⁻⁵, compensated discrepancy 2.24 × 10⁻⁶. Maximum scaled instantaneous work mismatch 6.44 × 10⁻¹⁵. A small global balance error does not prove local pressure accuracy.
- Physical-space reconstructions checked starting and ending fields, including all 64 nonorigin compact solves (maximum discrepancy 1.91 × 10⁻¹² V). The origin ledger and coupling errors were below 4.45 × 10⁻¹⁴ and 1.20 × 10⁻¹⁴. Complex closure residual ≤1.72 × 10⁻¹¹ relative to each observed increment. Stage-integrated power vs actual increase differed by at most 1.65 × 10⁻⁸ for weighted k11 and 1.31 × 10⁻⁷ for joint power over the full interval, scaled by the larger endpoint power. The corresponding largest single-bin discrepancies were 6.58 × 10⁻⁶ and 1.40 × 10⁻⁵. [Closure](closure.csv) · [Checks](probe_checks.csv) · [Changes](changes.csv).
- N and P replicated archived whole, full-slope and joint gains within 1.76 × 10⁻¹² relative; signed cosines >.99999999999999. Whole gain differed between steps by ≤.069% of fine; signed cosine between settings >.9999998 for the whole wave and >.999998 for the joint vector. Two timesteps on one inspected training pilot are not independent cases.
- An independent trigonometric calculation checked 4,544 scores and projections, including 960 term-channel records and 24 signed comparisons. Largest absolute gain difference 2.34 × 10⁻⁹. A further 27,920 checks covered face harmonics, lifts, actions, squared norms, constrained projections and loads. An independent source and seed check covered 204 values. The integrated load from the direct pattern agreed within 4 × 10⁻¹⁴ on the real projection, imaginary projection and relative size. These checks do not constitute an independent integration.
- 465 extended regression tests passed, including the 187 focused tests. Duplicate reductions and a separate run from the public code reproduced 42 aggregate tables and one private profile table byte for byte. Four figures reproduce from the public tables. Private packets, fields and detailed receipts remain outside Git.

## Resources

One eight-lane CPU panel. About 25 minutes from dispatch of the payload to collection, 11,456 overlapping lane-seconds. Independent provider shutdown protection verified before worker boot. Verified the 197,536,053-byte private archive off-host before parking. Both instances, temporary IPs, dedicated boot volumes, security groups and temporary watchdog identity removed; independent resource checks passed. Six scoped billing lines total €0.187305014 net. Cumulative €151.499490565, or US$160.54 at 1.0597, excluding storage, transfer and tax. This supersedes lease estimates. The protected admission was $591.65 of $1,000; it is not an invoice.
