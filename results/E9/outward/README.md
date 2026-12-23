# E9 · What reaches the scrape-off layer?

[Next: E10 · Local transport efficiency, phase and triangularity](../../E10/alignment/README.md)

**Knowing the size of fluctuations at the separatrix helps predict outer turbulence. Knowing the signed turbulent ion flux adds little once those amplitudes are known.** The effect is clearest four cells outside the separatrix. It weakens farther out. This is a forecast comparison, not a causal test.

[Plan frozen before scoring](https://github.com/spolu/tokamak/commit/15d7fdceb29936a800a2deaca9590f9b2a261ead) · [Earlier timing observation](../README.md#2--which-side-leads) · [Model inputs](PLAN.md) · [Implementation](../../../e9/outward.py)

![Six forecast comparisons and lead scans](outward.png)

## What the flux itself adds

At each forecast origin, **A** sees the outer ring’s own profiles, amplitudes, flux, alignment and history plus triangularity and power. **B** adds four frames of separatrix RMS amplitudes and the product H = σn σv. **C** also sees turbulent ion flux G = cov(ni, vE,x) at the separatrix. Since G = Hρ, C supplies the signed density–velocity correlation implicitly. Giving H to B keeps multiplication alone from winning the comparison.

Percent MSE reduction, equal average of six task-specific ratios. Positive favors the second model. “Centered” removes each run's mean forecast and mean target for evaluation only.

| Change | Ridge | Centered | Transformer | Centered |
|---|---:|---:|---:|---:|
| Local → + amplitudes (A→B) | **6.23** | **6.91** | **12.61** | **7.39** |
| Local → + amplitudes and G (A→C) | 6.45 | 7.06 | 12.96 | 7.10 |
| + amplitudes → also G (B→C) | **0.24** | **0.16** | **0.41** | **−0.31** |
| + amplitudes → also ρ | 0.00 | 0.00 | −0.60 | −0.51 |
| All separatrix inputs 80 µs old → current (D→C) | 5.93 | 7.46 | 11.91 | 8.97 |
| Only G 80 µs old → current (OldG→C) | 0.12 | 0.09 | 0.16 | 0.00 |

- **Amplitudes:** A→B improved the six-task average in both validation geometry groups, both triangularity signs and all four powers. Transformer seed gains 11.85%, 11.56%, 13.93%. Sampling every 25th origin gave 7.39% for ridge and 13.66% for the transformer.
- **Additional flux:** B→C transformer seed gains −2.76%, +2.14%, +1.89%. The sparse check gave −0.30%. At high elongation, centered MSE rose 0.56%. The effect fails the consistency checks; it does not justify a separate flux input here.
- **Potential and velocity matter:** post-hoc, delay just those two RMS inputs to the fitted B ridge by 80 µs, recompute H, do not refit. Current readings reduce MSE by 5.60% versus this control. Analogous changes for densities and temperatures give 3.09% and 0.09%. Replacing all six gives 11.34%. Effects are not additive: substitutions break input correlations. [Stale groups](stale.csv)

## Where it works

| Target · cell | Lead | A→B ridge | A→B transformer | B→C ridge | B→C transformer |
|---|---:|---:|---:|---:|---:|
| Ion density RMS · 16 | 12 µs | +14.55% | +15.81% | +0.47% | −0.23% |
| Radial velocity RMS · 16 | 14 µs | +6.29% | +11.23% | −0.05% | +0.04% |
| Ion density RMS · 19 | 16 µs | +9.90% | +12.29% | +0.20% | −1.21% |
| Radial velocity RMS · 19 | 30 µs | +3.66% | +14.04% | ~0% | +0.21% |
| Ion density RMS · 26 | 22 µs | +2.01% | +8.01% | +0.43% | +1.19% |
| Radial velocity RMS · 26 | 40 µs | +0.99% | +14.28% | +0.37% | +2.42% |

**Cell 16, +13.3 mm in the simulation coordinate.** For density RMS, adding amplitudes reduced ridge error in 16/16 runs and transformer error in 15/16. Ridge RMSE fell from 4.20 to 3.88 × 10¹⁷ m⁻³. Velocity RMSE fell from 293 to 284 m/s. B ridge beat the pilot mean by 20.2% and 23.1% in MSE. Within-run skill reached 14.0% and 14.7%. Among 102 density and 310 velocity windows above the respective pilot 90th percentiles, B ridge ranked 24.5% and 17.1% above threshold at ≤5% empirical false positives. A ridge reached 21.6% and 11.9%. This is modest event discrimination, not a calibrated alarm.

**A relative gain need not give a good forecast.** Cell 19 velocity still had negative within-run skill with both B models. At cell 26, both B transformer forecasts lost to the constant pilot mean. On a further 24 training runs excluded from the fits, B ridge improved over A by only 1.10% on average across the two cell-26 tasks; G added 0.21% (0.01% centered). There, B velocity RMSE was 407 m/s versus 371 for the last 100 µs mean. No strong far-SOL claim.

**Timing, exploratory.** In a post-hoc 2–50 µs scan, the largest A→B ridge gains occurred progressively later at cells 16, 19, 26: **8, 16, 30 µs** for density and **12, 20, 46 µs** for velocity. With run means removed the peaks were 8, 14, 24 and 10, 20, 36 µs. On the other 24 runs they were 26 and 32 µs at cell 26 before centering. Peaks are broad, chosen after seeing validation and not measurements of a travel speed. Shared driving and differing autocorrelation times remain possible. [Complete lead scan](sweep.csv)

## Evidence and reproduction

One training geometry group, two familiar validation groups, three further groups only at cell 26. Last 400 µs, 126 matched origins per run, no time wrap. Targets are future snapshots of absolute binormal fluctuation RMS. Density in m⁻³; E×B velocity in m/s. The 2,016 validation forecasts per task are not independent. No held-out tests. Geometry-specific timing and fresh-run replication remain open.

[Validation scores](validation-scores.csv) · [Contrasts](validation-contrasts.csv) · [Run errors](validation-runs.csv) · [Additional runs](other_train-scores.csv) · [Contrasts](other_train-contrasts.csv) · [Errors](other_train-runs.csv)

Use the [E9 private cache layout](../../../e9/README.md#authorized-local-inputs-only). The original panel hash is pinned. Reconstruct the x = 12 and 26 records from E0 native cuts, independently check agreement, then append 24 additional cases only for cell 26. `paired.py` standardizes active slots on pilot observations. Each transformer sees 36 columns × 4 times. Ridge fixes the penalty at 0.05 × 1,008 × 112 in standardized coordinates. Three seeds per ring/view predict both targets; average losses before comparing. The [SVD audit](../../../e9/outward_check.py) reconstructs all ridge forecasts at the six frozen leads before measuring the exploratory controls. Use a fresh private destination:

```bash
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
py=e1/.venv/bin/python
d=.cache/e9-outward-replay
$py -Bu -m e9.outward e1/.private .cache/e9-ion/data "$d"
$py -Bu -m e9.outward_check e1/.private .cache/e9-ion/data "$d" "$d/tables"
# Public tests and plot need no simulation data.
$py -B -m pytest -q -c e1/pyproject.toml e9/test_outward.py
(cd e1 && uv run --offline --locked --no-sync --with matplotlib==3.11.2 python -B ../results/E9/outward/plot.py)
```

Scientific discussion only. [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff) · [TCV scan](https://doi.org/10.5281/zenodo.20146930).
