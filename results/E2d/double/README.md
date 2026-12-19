# FAFT zero-shift · 400k versus 1M targets

**Interim · 20 December 2026, 00:43 CET.** At 200k targets, the 400k schedule reduced M's next-frame error by **6.68%** versus the 1M schedule but raised its fourth-step error by **4.59%**. The rollout advantage at 100k did not hold. Neither schedule has finished.

[Matched curves](comparison.png) · [400k curves](curves.png) · [400k CSV](losses.csv) · [1M results](../big/README.md) · [Plan](PLAN.md) · [Plot code](compare.py)

## Full validation at matched targets

| Size | Targets | Plan | Reset train | Reset validation | Four-step mean | +8 µs alone | Electron M1 corr. | RMS retained | GPU-min |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| M | 200k | 2× | 0.011202 | **0.012034** | 0.046119 | 0.088483 | 0.927 | 94.6% | 39.77 |
| M | 200k | 5× | 0.012218 | 0.012895 | **0.045675** | **0.084598** | 0.922 | 93.1% | 40.06 |
| M | 100k | 2× | 0.015281 | **0.015407** | **0.042186** | **0.071200** | 0.904 | 88.6% | 19.86 |
| M | 100k | 5× | 0.016047 | 0.016079 | 0.047498 | 0.082741 | 0.901 | 88.6% | 19.95 |
| L | 100k | 2× | 0.012546 | **0.012959** | **0.038383** | **0.066880** | 0.919 | 90.2% | 29.44 |
| L | 100k | 5× | 0.013093 | 0.013480 | 0.039480 | 0.068406 | 0.917 | 90.6% | 29.40 |

- **M, 200k:** 2× won on reset in 16/16 runs, but only 8/16 on the four-step mean and 5/16 on the fourth step. Four-step mean MSE rose by 0.97%.
- **M, 100k:** 2× lowered reset MSE by 4.18% (16/16), the four-step mean by 11.18% (16/16) and fourth-step MSE by 13.95% (15/16).
- **L, 100k:** 2× lowered reset MSE by 3.86% (16/16), the four-step mean by 2.78% (8/16) and fourth-step MSE by 2.23% (7/16).

Reset uses 12,144 origins; the four free predictions use 12,096. Average runs equally. Correlation and retained RMS refer to electron M1 fluctuations about the binormal mean at reset. M and L used H100 SXM, peaking at 20.74 and 22.22 GiB on both schedules. XL has a 100k monitor but no full 2× score yet.

[![Matched validation curves for the two schedules by model size](comparison.png)](comparison.png)

**Fixed-window view.** The 400k schedule had lower reset MSE at every shared nonzero checkpoint so far: 28/28 for M, 19/19 for L and 10/10 for XL. These are repeated measurements on the same 256 validation windows, not independent trials. Fourth-step results vary more. The rows cover different target ranges; compare schedules within a row.

[![Training and validation curves on the 400k schedule, by targets and training minutes](curves.png)](curves.png)

**What changed:** both fits start from scratch with the same model, seed, ordered draws, H=1, C=4 and B=4. The 2× and 5× labels refer to the original 200k target budget. The 2× schedule warms up for 2,000 updates instead of 5,000 and decays faster. This comparison does not isolate warmup from decay.

Checked model settings, frozen inputs and scales, stored score digests and per-run means. Verified model, optimizer and sampler states for each full evaluation in the table. A schedule's endpoint and best full reset checkpoint are separate quantities. No test cases were accessed.

Regenerate both plots from the repository root with `uv run --no-project --with matplotlib==3.11.2 python -m results.E2d.double.compare`.
