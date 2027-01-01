# Later waves · what the checks establish

[Results](README.md) · [Plan](PLAN.md) · [Scoring](SCORING.md) · [Reproduction](REPRODUCE.md)

## Survival, stopped prefixes and previous controls

One panel, 16 trajectories, **237,932 / 324,000** SSPRK3 steps accepted. The controller returned the combined numerical failure status because nine lanes refused an update. No missing requests, retries, timeouts or replacements. The worker saved 171 states including the 16 origins. All 171 passed the cumulative hybrid screen at their clocks; 144 passed the stricter full screen. A failure after a save does not backdate an invalidity to the save.

| Field | Accepted steps | Saves | Full-screen saves | Numerical completions | Full completions |
|---|---:|---:|---:|---:|---:|
| C | 77,019 | 56 | 48 | 0/8 | 0/8 |
| N | 160,913 | 115 | 96 | 7/8 | 6/8 |

- **C:** all eight runs had a hybrid flag *after* their last saved clock, before the final refusal. The first active failures involved ions at x2 or x3 on the lower parallel end. These are closed lines, not the material wall.
- **PT measured, both maps:** the first full-only flag was in electrons at x12, z0 at 12.440 / 12.447 µs. Both N runs kept passing the hybrid screen through their last accepted step. This cannot cancel a prior full-screen failure.
- **Historical replication:** compare C against archived [B](../buffer/README.md), identical inputs and steps. All six NT measured comparisons met the 1% gain and 0.999 signed-cosine requirements. PT met both numerical requirements only at 14 µs. At 16 µs C/B cosines were 0.99790 / 0.99870. At 18 µs they were 0.245 / 0.064, with gain differences of 13.5 / 38.9%. No PT measured comparison passed the full screen. Do not mix historical B with contemporary C to fill missing comparisons. No unique cause of the historical divergence is established.

[Runs](runs.csv) · [Cumulative checks](trace.csv) · [Outer actions and first events](parent.csv) · [Historical and contemporary contrasts](replication.csv)

## Nine refused updates

All nine failures occurred in **stage 1** with `PROPOSING 1`. The ledger accounts separately for work before rejection. The failed updates advanced neither clock nor accepted totals. No time limit or later restart entered the comparison.

- Seven C proposals each contained one nonpositive electron parallel pressure at a Gauss point at z0, x2 NT or x1 PT. Parallel temperature there ranged from −1.486 to −0.063 eV. No failed proposal had a nonpositive Gauss density or perpendicular pressure.
- Fine PT cold C refused an ion line at x0, z15, y12. Its raw Gauss states were valid. The offending weighted radial vertex total had parallel temperature **−0.933 eV**. The aggregate cell was physical. The positive-pressure constraint and keeping that line total are incompatible.
- Fine PT measured N refused a different constraint at 30.915 µs: x0, z0, y8. Both species’ line totals passed, and the raw Gauss states passed. But the weighted mean of the lesser density on the reported vertex line was **−3.477 × 10⁻⁴ n₀**, versus **+1.030 n₀** for the cell. At each endpoint, keeping charge fixed requires adding the same amount to both densities. That moves the lesser density by the same amount. Keeping the species line totals fixes the weighted sum of those amounts to zero. A negative mean therefore cannot become two positive values. This is not a roundoff refusal or proof of failure under different constraints.

The `node` index for a radial refusal identifies a vertex pair, not a bad Gauss node. [Refusals](stops.csv) · [All four vertex lines in both cells](lines.csv) · [Constraint test](../../../../e1/gyrofluid/node/detail.py)

## Large internal corrections despite small budget residuals

The x0 pass processed **274,097,664** accepted joint-species stage cells, changing **71,858,127**. No incoming accepted x0 Gauss point failed. The changes addressed extrapolated traces. Maximum relative line, cell and charge errors were 1.75 × 10⁻¹⁵, 2.46 × 10⁻¹⁶ and 2.44 × 10⁻¹⁶ or less. All 48 first-event examples passed independent positivity and conservation checks. Maximum scaled difference from the independent calculation: 1.07 × 10⁻¹³. No outer pressure exchange occurred.

| N start | Cumulative x0 number movement | Cumulative x0 energy movement |
|---|---:|---:|
| NT cold | 0.796 / 0.797% | 27.1 / 55.0% |
| PT cold | 0.911 / 0.876% | 25.5 / 26.1% |
| NT measured | 0.685 / 0.866% | 7.59 / 17.4% |
| PT measured, flagged | 0.909 / 0.950% | 42.2 / 85.6% |

Values are half the absolute weighted changes, summed with direct stage weights 1/6, 2/3 and 1 and divided by initial whole-domain particle count or kinetic plus field energy. This counts repeated redistribution, **not net injection**. The last row compares unequal durations. In NT cold, halving the timestep nearly doubled energy movement despite similar number movement. Passing positivity and conservation does not imply a small or timestep-independent intervention.

**Audit correction.** The first reduction rejected a zero minimum retained fraction in the NT cold N ledgers: coarse stage 1 and fine stage 2. The [executed pressure bisection](../../../../e1/gyrofluid/inner/project.hpp) validates the anchor first and starts at zero. If none of the 42 positive trials succeeds, zero is the specified answer. It is not zero pressure. A [synthetic C++ regression](../../../../e1/tests/test_node_anchor.py) reproduced that branch and verified strictly positive Gauss and vertex outputs. The [ledger reader](../../../../e1/gyrofluid/inner/ledgers.py) now accepts zero only with a recorded pressure action. The recorded minimum does not identify a count, site or species. The solver, physical screens and scientific gates did not change. No trajectories reran.

Across 155 saved intervals, heating was 1 MW per species within 4.6 × 10⁻¹² MW. Maximum saved relative particle residual: 3.97 × 10⁻¹³. The raw energy discrepancy reached 1.11 × 10⁻³; subtracting the separately accumulated nonreciprocal field work left at most 2.24 × 10⁻⁶. The shared-node map does not make the field solver reciprocal. Neither quantity tests local phase accuracy.

[Inner actions](intervention.csv) · [Example residuals](examples.csv) · [Budgets](trace.csv)

## Why a phase shift is not enough

This [secondary analysis](DETAIL.md) does not change any decision. Let $a$ and $b$ be the model and kinetic k11 vectors over x and z. For a radial band $S$ define

$$
q_S=\frac{\sum_{(x,z)\in S}\overline{a_{xz}}b_{xz}}{\|a\|\,\|b\|}.
$$

The signed cosine is the real part of the sum over disjoint bands. Its upper bound under one global rotation is the modulus of that sum. With one independent rotation per band it is at most the sum of the moduli. Neither calculation changes the measured cosine. Use only `x0`, `x1`, `x2-35` for the partition, not the overlapping `x1-35` or `all` checks.

| NT N at 14 µs, fine step | Model k11 power | Gkeyll k11 power | Within-band phase | Contribution to global cosine |
|---|---:|---:|---:|---:|
| x0 | 6.25% | 71.51% | +178.9° | −0.1863 |
| x1 | 93.05% | 24.94% | −115.3° | −0.1680 |
| x2–35 | 0.70% | 3.54% | −119.8° | −0.0071 |

For both steps the negative contributions from x0 and x1 dominate. Even without x0, the cosine is −0.339. The three-band bounds are **0.59388 / 0.59366**, less than the **0.60659** cosine of the unmodified initial k11 wave. One spatial complex multiple accounts for only 26.3% of the kinetic k11 power at 14 µs (squared coherence).

The discrepancy appears earlier. At 10 µs N already had only 44.9% of the kinetic k11 amplitude at x0 and 86.5–86.6% at x1. By 14 µs these were 22.8% and 149%. Compute each from the whole-mode amplitude ratio times the square root of the corresponding power-share ratio. These are spatial comparisons, not evidence that power physically flowed from x0 to x1.

At 32 µs the two clean NT measured runs both peaked at k3 (89.5 / 88.7%), with total RMS within 1.4% of each other. Their whole-pattern cosine was **−0.543**. This late disagreement is distinct from the repeatable 10–14 µs phase miss. [Band contributions](bands.csv) · [Matched step comparisons](steps.csv)

## Matched snapshots, not transport windows

All 171 saves supported both species at all 34 interior midplane radii. Comparisons include origins and flagged saves, identified in the tables. The six clean final snapshots gave the following relative radial L1 errors. Each row uses identical clocks and independent potentials for model and reference.

| 32 µs N | Density | Electron T | Ion T | Particle flux | Electron heat flux | Ion heat flux |
|---|---:|---:|---:|---:|---:|---:|
| NT cold | 3.09 / 3.04% | 10.5 / 10.5% | 1.87 / 1.84% | 92 / 101% | 215 / 94% | 268 / 102% |
| PT cold | 6.65 / 6.68% | 22.3 / 22.3% | 4.26 / 4.25% | 196 / 201% | 191 / 333% | 154 / 242% |
| NT measured | 2.58 / 2.57% | 7.34 / 7.31% | 1.27 / 1.25% | 1,080 / 729% | 2,085 / 1,496% | 481 / 1,594% |

At x12, both NT cold runs reversed the electron heat-flux sign. Single-frame covariances can have small denominators. These errors describe startup snapshots, not steady transport, thermal confinement or a shaping model. [Signed checks and errors](errors.csv).
