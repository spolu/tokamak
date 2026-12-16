# E0-noise-floor · scoring restarts like a one-step forecast

**Interim snapshot (7/9).** The two pending entries describe the collection state at the time of this table, not missing solver branches. See [final status](README.md) and [offline scoring instructions](README.md#running-and-scoring-on-blackwell).

**A/B measures sensitivity to a small perturbation, not a lower bound on model loss.** Over three starts in run `00193`, the discrepancy is **0.003269 standardized MSE**, 2.67% of persistence. Electron M1 accounts for 88.16% of this discrepancy and potential for 11.84%. The binormal mean accounts for 99.03% of the discrepancy, but only 4.13% of persistence loss.

We use the [E1 objective](../../PROTOCOL.md#shared-training-objective) at H = 1 with **provisional scales**. The official train32 statistics are unavailable. For each of nine channels, pool the 41,472 cells of the three **archived starting frames** (25, 125, 550) to estimate one population standard deviation. Do not fit on the endpoints or the new branches. The shared centering mean cancels. Use the same scales for every pair; never normalize by each field's step size. These selected frames need not represent the training distribution. With one start at a time omitted from the scale fit but all three origins still scored, the A/B to persistence ratio ranges from 2.58% to 2.71%. That is a sensitivity check, not a confidence interval.

For fields `X` and `Y`, the [scorer](../../e0/noise_loss.py) calculates `mean(((X − Y) / σ)²)` across all 124,416 field-cell values. Convert native cell means to float32 as in the export, then subtract and accumulate in float64. No clipping, masking or filtering. We independently reproduced the results from the serialized blocks by centering and standardizing each side separately. No model was trained, no eight-frame history was supplied and these are not validation scores.

## Provisional one-step scores

| Start | Persistence | A/B | A/C | A/archive |
|---|---:|---:|---:|---:|
| 25 | 0.10279 | 0.0010804 (1.05%) | 0.0017002 (1.65%) | 0.0079598 (7.74%) |
| 125 | 0.14846 | 0.0035569 (2.40%) | pending | 0.0059178 (3.99%) |
| 550 | 0.11565 | 0.0051700 (4.47%) | pending | 0.0088938 (7.69%) |

Parentheses: percentage of the **archived persistence MSE** for that row, not relative RMS. Persistence copies the archived origin and compares it with the archived next frame. The pairs compare two next frames. A/archive includes the two flagged controls; they were not replaced or omitted.

| Pair | Origins | Mean MSE | Matched persistence | Ratio | Binormal mean share of pair MSE |
|---|---|---:|---:|---:|---:|
| A/B | 25, 125, 550 | 0.00326907 | 0.122298 | 0.02673× | 99.033% |
| A/C | 25 | 0.00170020 | 0.102790 | 0.01654× | 99.990% |
| A/archive | 25, 125, 550 | 0.00759045 | 0.122298 | 0.06206× | 99.387% |

Each mean weights the available origins equally within this one run. The ratio divides the two means on matching origins. For the last column, average the standardized difference over y at each (x, z) **before squaring**, then divide this mean-component MSE by the total MSE. The mean and fluctuation contributions add to the full score; neither is discarded.

### Which fields drive the loss?

Mean per-field standardized MSE over the origins listed above. The loss is the arithmetic mean of the nine rows.

| Field | Persistence | A/B | A/C | A/archive |
|---|---:|---:|---:|---:|
| elc_M0 | 0.01255 | 7.792e-9 | 6.124e-9 | 1.340e-8 |
| ion_M0 | 0.01952 | 1.231e-8 | 1.711e-9 | 1.585e-8 |
| elc_M1 | 0.8885 | 0.02594 | 0.003323 | 0.05771 |
| ion_M1 | 0.08096 | 3.510e-7 | 9.549e-8 | 7.307e-7 |
| elc_M2par | 0.007304 | 2.374e-7 | 6.890e-7 | 2.031e-7 |
| ion_M2par | 0.02286 | 1.329e-8 | 2.048e-9 | 1.614e-8 |
| elc_M2perp | 0.01109 | 1.344e-8 | 2.199e-8 | 1.255e-8 |
| ion_M2perp | 0.01855 | 1.163e-8 | 3.268e-9 | 1.532e-8 |
| phi | 0.03935 | 0.003484 | 0.01198 | 0.01060 |

## Interpretation

- **A/B — sensitivity.** B makes a finite, directed change of roughly 6 × 10⁻¹¹ relative L2 to the 5D coefficient arrays. The starting nine-field MSE is 9.16 × 10⁻¹⁹ to 1.64 × 10⁻¹⁸, but 1,622, 437 and 421 stored values differ at the three origins, respectively. It is not an identical-input repeat. The result includes adaptive integration and numerical effects.
- **A/C — hidden state.** At frame 25 the two float32 snapshots have zero starting MSE. Their next-frame MSE is 0.001700. If a predictor had to return one answer for that single snapshot and the only two equally weighted targets were A and C, the best answer would be their midpoint. Its average loss would be **one quarter** of the pair MSE, 0.000425. This hypothetical two-target task is not E1. C is constructed, the history is not matched, and 25-C ran on a different physical GPU.
- **A/archive — restart fidelity.** Restarting the reference from a checkpoint is not the same numerical experiment as continuing the original simulation. This difference is not a bound on predicting the archived data.

For a real population MSE floor, condition on the **complete model input** (including eight frames and controls). The best predictor under squared loss is the conditional mean. If two futures are independent draws from the same conditional distribution, their expected pair MSE is **twice** the expected loss of that predictor: the cross term between the two independent, centered residuals vanishes. None of these branch pairs establishes that sampling assumption. Do not halve the A/B loss or subtract it from A/C to estimate an irreducible closure term.

## Reproduce

Use the [private restart layout](README.md#running-and-scoring-on-blackwell) with all three A receipts and the available completed B/C cases. Do not use live previews. The JSON includes per-field scores, scales, starting discrepancies and counts; keep it private.

```sh
uv run --locked python -m e0.noise_loss PRIVATE
```
