# E5 · Gkeyll vs FAFT XXL 1.6M

**[Deep XL MSE C8](dxl-mse-c8-eddies.md)** shows the eight-frame model’s free rollout, one-step reset and eddy outlines against Gkeyll.

**[Deep XXL 3.2M replay](deep-eddies.md)** compares the 12-block model with the six-block XXL below on these same four clips.

[Replay code](../../e1/eddies/) · [Earlier viewers and method](../E2/eddies.md) · [Aggregate CSV](eddy-alignment.csv) · [Plot code](eddy_alignment.py) · [Matched E5 physics results](physics/README.md)

**At +16 µs, XXL improved mean electron density fluctuation correlation from 0.700 to 0.801** relative to the previous XL 1M viewer. By +40 µs both correlations were near zero. The models still produced fluctuations of roughly the right amplitude, but the maps no longer placed the same structures at the same locations.

![Mean electron density fluctuation correlation over the first 48 µs and RMS retained over all 200 µs](eddy-alignment.png)

## Inspect the private replay

From `e1/.private/eddies/xxl-1.6m/`, open:

- `viewer/index.html#models` — Gkeyll, XXL 1.6M and XL 1M. Both forecasts use the same feedback mode. The graph compares each to Gkeyll; the top metrics describe XXL.
- `viewer/index.html#outlines` — white Gkeyll contours and dashed lime XXL contours at the same levels (±1.5 times Gkeyll’s clip-wide fluctuation RMS on the chosen plane). These show excursions, not measured vortex boundaries.
- `comparison.mp4` — both free rollouts. `eddies.mp4` — XXL free rollout versus XXL reset. Neither movie interpolates in time.

Keep `maps/` beside `index.html`. The full viewer covers all nine fields and 16 planes. `midplane.html` contains plane 9 only and works on its own.

**Try +16 µs on `00050`, then `00254`.** In the first clip, correlation rose from 0.617 to 0.847; in the second, it fell from 0.789 to 0.737. The first sampled correlation below 0.5 came 4 µs later for XXL in three clips and 2 µs earlier in the fourth.

| Run | XXL 1.6M | XL 1M |
|---|---:|---:|
| `00046` | 26 µs | 22 µs |
| `00050` | 24 µs | 20 µs |
| `00226` | 24 µs | 20 µs |
| `00254` | 24 µs | 26 µs |

## What the numbers measure

The four 1 MW validation clips use the same fixed Gkeyll frames as the earlier viewers. The free rollout sees frames 347–350 once, then feeds back all nine predicted 3D fields through frame 450. Reset uses the four real predecessors of every target and always forecasts only 2 µs. No test cases, clipping, masking or phase alignment.

At each lead, subtract each plane’s own binormal mean at each radius. Compute the normalized dot product with Gkeyll and the ratio of forecast to solver RMS on the 36 × 24 native cells of plane 9. Average the four clip scores equally. Display smoothing never enters the numbers.

| Elapsed | XXL free correlation | XL free correlation | XXL RMS retained | XL RMS retained |
|---:|---:|---:|---:|---:|
| 2 µs | 0.996 | 0.994 | 100.1% | 100.0% |
| 8 µs | 0.960 | 0.927 | 99.4% | 97.2% |
| 16 µs | 0.801 | 0.700 | 97.9% | 96.0% |
| 20 µs | 0.635 | 0.555 | 99.8% | 98.4% |
| 24 µs | 0.424 | 0.355 | 97.1% | 98.3% |
| 32 µs | 0.188 | 0.182 | 104.8% | 102.9% |
| 40 µs | 0.037 | 0.002 | 107.6% | 101.4% |
| 64 µs | 0.098 | −0.058 | 98.2% | 97.7% |
| 200 µs | −0.126 | 0.133 | 102.3% | 91.0% |

During the last 50 steps, XXL averaged 112.4% of Gkeyll’s fluctuation RMS, versus 95.5% for XL. Neither retained spatial alignment over that interval. These clips do not establish a general forecast horizon, physical stability or transport accuracy.

**This comparison does not isolate model size.** XXL 1.6M (95,958,088 parameters) trained on 220 runs, including startup targets. XL 1M (28,049,704 parameters) trained on 32 runs with different sampling. Both replays use CPU FP32 and each checkpoint’s own training transforms. Convert back to physical units before comparing on a shared scale. For a controlled capacity comparison, see [XL and XXL trained on the same 1.6M targets](physics/README.md).

## Reproduce

The selected terminal XXL checkpoint is `e5/train220/xxl-1.6m/recover/400000.pt`. Use its verified SHA-256 from the E5 selection record. The predictor checks the ordered training roster, startup policy and digest of the complete training scale record. It needs no local training fields. For XL use `faft-zero-xl-1m` in the [E2 registry](../E2/checkpoints.json).

With authorized inputs under `e1/.private/eddies/inputs/` and each checkpoint at `.private/eddies/<model>/faft-zero.pt`, run from `e1/`. Skip prediction for any existing trajectory cache.

```sh
umask 077
uv run --locked python -m eddies.predict --model xxl-1.6m --sha256 "$XXL_SHA256"
uv run --locked python -m eddies.predict --model xl-1m --sha256 "$XL_1M_SHA256"
uv run --locked python -m eddies.render --model xxl-1.6m --compare xl-1m
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -m results.E5.eddy_alignment --export
```

Omit `--export` to redraw the plot from the public CSV alone. For movies follow the [Chromium instructions](../E2/eddies.md#reproduction-with-authorized-local-data) with `--model xxl-1.6m`; add `--compare-models` for the two-model movie.

**Private research use only.** Keep fields, predictions, viewers and movies out of Git. Data: Antoine C. D. Hoffmann et al., [Gkeyll TCV Miller scan](https://doi.org/10.5281/zenodo.20146930), [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Respect the dataset’s non-commercial use and authorship terms.
