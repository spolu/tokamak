# E4-B · 200 µs from the same four observed frames

[Experiment and decision](../README.md) · [Frozen E3 definitions](../../E3/fidelity/README.md) · [Scoring](../free.py)

**All 32 trajectories completed numerically. Neither model passed the physical screen.** We reused the 16 original nine-field XL 400k trajectories and scored 16 new 13-field XL 400k trajectories. Both start from the final four frames of Gkeyll window A and predict the following window B, one step every 2 µs. No clipping, masking, restarts or solver updates. The numerical stop checks all predicted channels. The physical comparison uses the common nine. Both replays used FP32, but the [stored control](../../E3/free-runs.md) ran on an L40S and the new trajectories on an H100 PCIe. The clocks and windows match; this is not a same-device reproducibility test.

![200 µs endpoint comparison](comparison.png)

## Stability and forecast horizon

| Panel | Stable runs, 9 → 13 | Power checks, 9 → 13 | Density horizon | Electron M1 horizon | Potential horizon |
|---|---:|---:|---:|---:|---:|
| All 16 | 11 → 3 | 12 → 4 | 22 → 16 µs | 17 → 14 µs | 31 → 25 µs |
| κ = 1.2, \|δ\| = 0.15 · 8 runs | 5 → 0 | 11 → 5 | 19 → 14 µs | 14 → 12 µs | 26 → 23 µs |
| κ = 1.8, \|δ\| = 0.60 · 8 runs | 6 → 3 | 13 → 5 | 22 → 19 µs | 18 → 16 µs | 34 → 29 µs |

Horizon is the median **first saved lead** with forecast–Gkeyll fluctuation correlation below 0.5. Remove the instantaneous binormal mean at each radial and parallel position. All 288 field–trajectory pairs crossed. The plot displays median correlations at selected leads, not the median crossing calculation. Gkeyll's correlation with its own starting frame is a different quantity.

The 13-field run retained 80.0%, 73.9% and 61.7% of the electron density, electron M1 and potential fluctuation RMS at +200 µs. The control retained 86.6%, 88.4% and 76.6%. This measures amplitude, not agreement on where individual structures were.

[Outcomes](outcomes.csv) · [Run-level validity](validity.csv) · [First crossings](crossings.csv) · [Horizon, RMS and MSE](horizon.csv) · [Radial MSE](radial.csv)

### Why the stability check failed

Each trajectory contributes 100 × 36 × 24 × 16 = 1,382,400 samples. Count nonpositive densities separately. At positive density, parallel temperature requires `M0 × M2par > M1²`; perpendicular temperature requires `M2perp > 0`. Count every cell. Each grid limit is twice the worst corresponding train32 full-record fraction, not zero. The separate three-site midplane limits are unchanged. No trajectory exceeded a midplane limit or had a blocked density ratio.

| Nonpositive quantity | Samples, 9 fields | Samples, 13 fields | Runs over grid limit, 9 → 13 |
|---|---:|---:|---:|
| Electron density | 384 | 2,350 | 0 → 1 |
| Ion density | 17,568 | 13,096 | 0 → 1 |
| Parallel electron temperature | 9,106 | 62,803 | 3 → 13 |
| Parallel ion temperature | 100,032 | 94,392 | 0 → 0 |
| Perpendicular electron temperature | 8,043 | 56,075 | 0 → 10 |
| Perpendicular ion temperature | 184,929 | 23,701 | 3 → 0 |

Failures overlap. Every one of the 13 failing new trajectories exceeded the parallel-electron-temperature limit (at most 1,562 samples per trajectory). The three that passed also passed with the control. No trajectory was dropped from the physical comparisons.

**The extra errors cluster near the outer boundary.** With 13 fields, cells 30–35 contain 97.0% of parallel-electron-temperature violations. Cell 34 alone has 30,940 violations out of 614,400 samples (5.04%), versus 777 (0.13%) for the control. Across the whole grid, 61,399 of 62,803 violations already have nonpositive `M2par`; only 1,404 have a positive second moment too small for the first moment. This is not just amplification by dividing by a small density.

[Counts by cell and lead](invalid_support.csv) · [13-field split](positivity.csv) · [Original control split](../../E3/fidelity/positivity.csv)

## Turbulence and signed transport

Physical sites are edge / separatrix / scrape-off layer (SOL), radial indices 5 / 12 / 26 at parallel index 8. Each mean uses the E0 time and binormal weights. Power compares squared fluctuation RMS for five scalars and non-DC binormal and temporal E×B energy. At each site, the median absolute log power ratio must not exceed the training A/B 90th percentile. Only the pooled 16-run checks count toward eligibility. The group rows are diagnostics, not separate selections.

- **Edge:** electron density power fell from 0.785 to 0.498 of Gkeyll; binormal E×B energy fell from 0.752 to 0.478. Seven checks passed with nine fields, two with 13.
- **Separatrix:** potential power fell from 0.727 to 0.598, but ion temperature power rose from 1.026 to 1.651. The forecast is not uniformly damped. Four checks passed with nine fields, one with 13.
- **SOL:** electron density power improved from 0.659 to 0.749, while potential power fell from 0.454 to 0.372. Both passed one check, but for different signals. High-binormal-band E×B energy fell from 0.380 to 0.332; spectral thirds are diagnostic only.

These are medians of paired ratios, not the tolerance statistic. [Power and spectral bands](power.csv) · [All 173 metric/location comparisons, including distributions, tails, spectra and sampling flags](physics.csv)

### Where transport changed

**Scaled mean absolute error, nine → 13 fields.** Compute signed window means in each run, take the absolute forecast–Gkeyll difference, average over the 16 runs and divide by the fixed training scale for that site and flux. Smaller is better. These are not percentages of the validation flux.

| Site | Electron Γ | Ion Γ | Electron Q | Ion Q |
|---|---:|---:|---:|---:|
| Edge | 0.298 → 0.926 | 0.306 → 0.943 | 0.252 → 0.578 | 0.303 → 0.651 |
| Separatrix | 0.204 → 0.259 | 0.328 → 0.416 | 0.220 → 0.254 | 0.926 → 0.702 |
| SOL | 0.453 → 0.463 | 0.560 → 0.658 | 0.430 → 0.415 | 0.640 → 0.952 |

The two improvements are separatrix ion heat flux and SOL electron heat flux. At the edge the 13-field model predicted less electron particle flux than Gkeyll in all 16 cases, with seven sign errors. The control had none. Positive flux points outward. Γ includes E×B and grad-B contributions, not just turbulent covariance. Q is conductive heat flux from the covariance of temperature and particle flux, **not** an M3 channel.

[Signed medians, biases, direction counts and scales](transport.csv). All 12 pooled flux comparisons for both models carry sampling or drift flags somewhere in the comparison or reference data. Read the differences as descriptive, not statistically resolved effects or a valid overall ranking.

## Verification

The control rows in all eight shared tables reproduce the [E3 tables](../../E3/fidelity/README.md) exactly. Independent checks on the new trajectories covered all grid and midplane counts, radial errors at eight leads, 4,800 Fourier correlations for electron density, electron M1 and potential, 21 power checks using variances, and 12 flux comparisons using signed means and the transported-energy identity. The original E3 panel and thresholds are unchanged.
