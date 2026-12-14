# MAST C2/D2 · three-seed screen resumed on four H100s

**13 December 2026, 21:57 CET.** All four H100s are training again. We reduced the screen from 60 to **36 fits**, keeping seeds 17, 18 and 19 for every model. No fit on seed 20 or 21 had started. The four active runs resumed from verified AdamW checkpoints: five epochs each for C2.0 seeds 17/18, four each for D2.0 seeds 17/18. All **3,978 completed optimizer updates** carried over.

First paired results for seeds 17 and 18 expected around **22:50 tonight**, before CPU verification. All three seeds for the scale comparison should finish around **23:40**, with the complete grid around **06:55 tomorrow morning**.

## Expected duration and result times

Times are CET on 13–14 December. Minutes are per fit; GPU-hours are the sum of three fits. The last column estimates when both models have finished all three seeds. CPU replay, paired scoring and email follow.

| Cumulative stage | C2 min/fit | D2 min/fit | C2 GPU-h | D2 GPU-h | Both complete |
|---|---:|---:|---:|---:|---:|
| .0 Scale | 48 | 63 | 2.41 | 3.16 | 23:38 |
| .2 Magnetic geometry | 50 | 62 | 2.48 | 3.11 | 00:41 |
| .3 Flux-surface context | 52 | 66 | 2.59 | 3.31 | 02:38 |
| .1 Thermodynamic state | 53 | 66 | 2.67 | 3.29 | 03:46 |
| .4 Conservative shells | 53 | 67 | 2.63 | 3.35 | 05:43 |
| .5 Conductive transport | 54 | 66 | 2.69 | 3.31 | 06:54 |

Each node retains nine assignments in its original order. Stages overlap. Estimates use the [measured update times](https://github.com/spolu/tokamak/blob/26457d0/artifacts/m/CD2-admission.json), selection, checkpoint and reporting allowances, subtracting already completed epochs from the remaining time. Early stopping can shorten these estimates.

The estimate is **35.0 aggregate GPU-hours** of fits including prior epochs, plus setup and profiling. The revised reservation is **42.70 aggregate GPU-hours** including the 1.071 hours already charged before rescheduling, down from 69.83. No new profiling. Unused capacity will not fund more fits.

## What changed

The three-seed amendment supersedes the [five-seed launch](https://github.com/spolu/tokamak/blob/26457d0/artifacts/m/CD2-launch-status.md). The [model definitions and losses](https://github.com/spolu/tokamak/blob/6e135c6/artifacts/m/CD2-protocol.md), 26-epoch ceiling, early stopping, masks, batch order and cohort are unchanged. The two-seed preview is provisional. Compare all three seeds with exactly the same three archived M-1 seeds, reporting seed spread, wins and whole-shot bootstrap intervals. The old four-of-five decision rule cannot apply; these results are descriptive. No official test evaluation.

[Restart code](https://github.com/spolu/tokamak/blob/7b0d4f4/scripts/cd_screen.py) · Amendment SHA-256: `3317beb54f023061c91d22936f944ca3b0649ac550f2857736912403beb031ec`.
