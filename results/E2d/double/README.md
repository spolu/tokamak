# FAFT zero-shift · 400k versus 1M targets

**Interim · 19 December 2026, 23:59 CET.** M is the first size with a full validation score on both schedules. At 100k targets, the 400k schedule reduced M's reset error by **4.18%** and its fourth-step error by **13.95%**. Neither schedule has finished.

[Matched curves](comparison.png) · [400k curves](curves.png) · [400k CSV](losses.csv) · [1M results](../big/README.md) · [Plan](PLAN.md) · [Plot code](compare.py)

## M · full validation at 100k targets

| Planned targets | Reset train | Reset validation | Four-step mean | +8 µs alone | Training GPU-min |
|---|---:|---:|---:|---:|---:|
| 400k (2×) | 0.015281 | **0.015407** | **0.042186** | **0.071200** | 19.86 |
| 1M (5×) | 0.016047 | 0.016079 | 0.047498 | 0.082741 | 19.95 |

The 2× fit won on reset and four-step mean in 16/16 validation runs, and on the fourth step in 15/16. The four-step mean fell by 11.18%. Reset uses 12,144 origins; the four free predictions use 12,096. All scores average runs equally.

[![Matched validation curves for the two schedules by model size](comparison.png)](comparison.png)

**Fixed-window view.** The 400k schedule had lower reset MSE at every shared nonzero checkpoint so far: 11/11 for M, 9/9 for L and 4/4 for XL. These are repeated measurements on the same 256 validation windows, not independent trials. Fourth-step results vary more. The rows cover different target ranges; compare schedules within a row.

[![Training and validation curves on the 400k schedule, by targets and training minutes](curves.png)](curves.png)

**What changed:** both fits start from scratch with the same model, seed, ordered draws, H=1, C=4 and B=4. The 2× and 5× labels refer to the original 200k target budget. The 2× schedule warms up for 2,000 updates instead of 5,000 and decays faster. This comparison does not isolate warmup from decay.

Checked model settings, frozen inputs and scales, stored score digests and per-run means. Verified M's 25,000-update checkpoint, optimizer and sampler state on each schedule. A schedule's endpoint and best full reset checkpoint are separate quantities. No test cases were accessed.

Regenerate both plots from the repository root with `uv run --no-project --with matplotlib==3.11.2 python -m results.E2d.double.compare`.
