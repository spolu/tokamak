# E3-1 · Setup

**Complete · 20 December 2026.** All 14 selected checkpoints and all 16 validation windows passed preflight. The rules below were fixed before scoring model trajectories. No E3 forecast, ranking or new fit yet. Tests remain sealed.

[Plan](PLAN.md) · [Frozen values and source hashes](setup.json) · [Implementation](../../e1/freerun/) · [Tests](../../e1/tests/test_freerun.py)

## What passed

| Check | Evidence |
|---|---|
| [E2 checkpoints](../E2/checkpoints.json) | 14/14, 1,386,482,890 bytes. Checked storage versions, byte counts and SHA-256. Loaded every state strictly on CPU. Verified finite weights, architecture including the shift variant, parameter count, training revision, update, split, export markers and transforms. |
| Inputs | 32 training and 16 validation markers matched the checkpoints. Rehashed indices, geometry and reference cuts. Matched field order, units, controls, clocks, solver revisions and midplane indices. All 16 validation runs support the final 200 consecutive frames without moving either window. |
| Validation volumes | Checked the live markers and all 32 field-array headers, shapes, byte counts, ETags and SHA-256 metadata against the [previously verified exports](../E0/train32.md). Rehashed the eight locally cached validation arrays. This was not a fresh download of all 28.76 GB. The replay loader requires a full checksum of every staged input before use. |
| Training calibration | Reconstructed the nine field scales from 374,989,824 cells per field and the static transforms from train32. Reproduced all 15 extreme thresholds and 12 signed-flux scales. Independently checked fluxes on both windows of all 32 training runs. |
| Physical diagnostics | Recomputed 16 windows from the eight full pilot training exports. The moment-based midplane fields and signed fluxes matched the E0 reference cuts exactly. The largest drift-velocity component difference was 2.79 × 10⁻¹⁵ of the peak. Derived metrics agreed within 4.12 × 10⁻¹⁴ relative to the corresponding scalar or vector peak. |
| Replay | Synthetic fixtures verified causal feedback, targets and timestamps, no reads of unused observations, immutable output, failure records and rejection of swapped or incomplete results. No inference on the E3 panel. |

## Forecast horizon

A and B are the penultimate and final 100 Gkeyll frames. C predicts B from the last four frames of A. Keep 32 consecutive frames of support, but show the network only four. Run one trajectory at a time in FP32, without autocast or TF32. Retain all standardized predictions, the origin, native target clocks and input/checkpoint identities privately. Feed predictions back unchanged. The fifth prediction (+10 µs) is the first with no observed dynamic input.

At every saved lead, score all nine fields over the full grid and separately by radial cell. Divide native differences by the training standard deviation **once**. For fluctuations, remove each snapshot's own binormal mean at every x and z. Compute normalized inner product and predicted/observed RMS. Compare C vs B to the **last Gkeyll frame of A vs B** at the same lags. This single-origin decorrelation diagnostic differs from the E0 temporal correlation scale, which averages overlapping pairs within a window.

Report +2, 4, 8, 16, 32, 64 and 128 µs, plus the first saved lead strictly below 0.5. Distinguish no crossing, undefined correlation and truncated trajectory. Never assign a zero time or interpolate through an undefined value.

## Physical fidelity

Use the [E0 procedure](../E0/train8-method.md#observables) on the same three radii. Derive C's drift from **its own** potential and the fixed geometry. Never substitute native Gkeyll temperatures, velocities or fluxes. The shared pair code uses internal keys `A` and `B` for left and right: the left operand is C for a model comparison. Keep the two comparisons labeled separately.

Report signed means, gradients, fluctuation distributions and tails, correlation scales, E×B kinetic energy spectra and bands, and median/P90 discrepancies across complete matched runs. Preserve uncertainty and drift flags. For each observable and location, divide the median C–B discrepancy by the median A–B discrepancy only if the latter exceeds 10⁻⁶ times the train32 median discrepancy. Otherwise report absolute errors and the training reference. Missing support stays inconclusive. The [training reference](setup.json) contains 173 entries; edge potential correlation length has only 13/32 resolved pairs and no pooled tolerance.

## Selection

Wait for all 224 outcomes, including failures. The following eligibility checks are screening decisions, not claims about physical accuracy or confidence bounds.

1. **Reset skill.** Full matched validation MSE must beat persistence (0.16075662551803963 on 12,144 origins). Use the selected E2 endpoint's full score, not a monitor or C's first lead.
2. **Stability.** All 16 trajectories must pass the numerical and physical checks below.
3. **Fluctuation power.** All 21 field/radius comparisons below must pass. A model cannot win by suppressing turbulence.

### Stability

Stop on the first nonfinite output or if any field's standardized spatial RMS exceeds 100. Save the offending frame and lead. Retain earlier usable forecasts, but do not score a shortened physical window as a complete one. The 100× cutoff is a numerical guard, not a turbulence tolerance.

Count nonpositive densities and, at positive density, nonpositive directional temperatures by lead and radius. Never mask, clip or repair cells. Gkeyll itself produces some invalid cells away from the measurement plane. For each quantity, the whole-grid fraction over the 100 leads may not exceed twice the largest full-record training fraction. The factor of two allows variation in shorter windows. At the three midplane samples combined, allow no more invalid cells per 100 frames than the worst individual train32 A or B window.

| Quantity | Full-grid limit (%) | Midplane count limit |
|---|---:|---:|
| Electron density | 0.05746 | 0 |
| Ion density | 0.27869 | 0 |
| Electron parallel temperature | 0.11306 | 0 |
| Ion parallel temperature | 1.76695 | 1 |
| Electron perpendicular temperature | 0.16442 | 0 |
| Ion perpendicular temperature | 1.04344 | 0 |

Use the unrounded [limits](setup.json). Any nonpositive midplane density blocks the ratio-based physical comparison. Nonfinite diagnostics fail stability. A checksum, identity or alignment error stops the audit; it is not a model failure.

### Power

For each field and radius, compute the absolute log ratio of window powers. Use squared E0 fluctuation RMS for the five scalar signals and total non-DC spectral energy for each E×B spectrum. Require positive finite powers in every run. Compare the **median** absolute log ratio across validation runs (C/B) to the **P90** across training runs (A/B). This allows ordinary window variation but rejects systematic collapse or excess. Report spectral shape and small-eddy bands separately.

The table gives the allowed multiplicative factor in either direction, i.e. the exponential of the frozen log tolerance. For example, the separatrix electron density limit is a factor of 1.299 in **power**, not RMS.

| Power | Edge | Separatrix | SOL |
|---|---:|---:|---:|
| Electron density | 1.325 | 1.299 | 1.488 |
| Ion density | 1.356 | 1.340 | 1.359 |
| Electron temperature | 1.414 | 1.321 | 1.525 |
| Ion temperature | 1.349 | 1.520 | 1.476 |
| Potential | 1.815 | 1.307 | 1.584 |
| E×B, binormal | 1.522 | 1.349 | 1.529 |
| E×B, temporal | 1.790 | 1.314 | 1.504 |

### Transport ranking

For each run, radius and signed flux, take the absolute difference **after** computing the two signed window means. Divide by the median absolute train32 A mean of that flux at that radius. Never divide by the signed validation mean. Average all 192 terms equally: 16 runs × 3 radii × 2 species × 2 fluxes (particle and conductive heat). Report both geometry groups separately.

Rank eligible checkpoints by ascending transport error, breaking exact ties by checkpoint ID. Advance at most two, possibly none. If the two geometry groups disagree on the ordering, hold selection for training-only cross-validation. Do not open the tests. Train64 and three-seed confirmation are separate work under E3-4.

## Reproduction

Run from `e1/` with private, authenticated inputs. `RECEIPTS` contains the 48 `v1` marker folders with both indices, geometry and `reference.npz`. `WEIGHTS` contains `<checkpoint-id>.pt` from the frozen manifest. `PILOT` holds the eight complete training exports. The command only reads staged files and prints aggregate JSON.

```sh
uv sync --locked
uv run --locked python -B -m pytest -q tests/test_freerun.py
PYTHONPATH=.. uv run --locked python -B -m freerun.setup RECEIPTS WEIGHTS PILOT
```

Use `freerun.setup.frozen()` to check code and calibration hashes before evaluation. Do not regenerate thresholds on validation results. Private fields, reference cuts, checkpoints, per-run records and access details stay out of Git.

Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use. Author approval and co-authorship for publication remain unconfirmed.
