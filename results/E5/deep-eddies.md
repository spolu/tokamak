# E5 · Gkeyll vs Deep XXL

[Viewer code](../../e1/eddies/) · [Previous XXL replay](eddies.md) · [Aggregate CSV](deep-eddy-alignment.csv) · [Plot code](eddy_alignment.py) · [Deep XXL training and physics](https://github.com/spolu/tokamak/blob/35bc31d00bf0e233b4b90dcd3d0e7d87486babff/results/E5/deep/README.md)

**At +24 µs, mean electron density fluctuation correlation rose from 0.424 to 0.640.** Deep XXL stayed above 0.5 longer in three of four clips. At +40 µs it still reproduced 99.9% of Gkeyll’s fluctuation RMS on average, but correlation was only 0.125. Similar amplitude did not mean the same structures stayed aligned.

![Free-rollout correlation and RMS retained on the four validation clips](deep-eddy-alignment.png)

## Inspect the private viewer

Open `e1/.private/eddies/xxl-d12-3.2m/viewer/index.html?run=00050&us=32#models`. At +32 µs, correlation with Gkeyll is **0.531 for Deep XXL vs 0.231 for XXL**. Switch to `00254` at the same time for a counterexample: 0.244 vs 0.283.

- **Compare outlines** (`#outlines`): Gkeyll in white, Deep XXL in dashed lime. Both use thresholds of ±1.5 times Gkeyll’s fluctuation RMS over the clip on the chosen plane. The lines trace excursions, not measured vortex boundaries.
- **XXL · 1.6M** (`#models`): put the previous viewer’s forecast on the right. Turn on both outline checkboxes to compare each forecast against Gkeyll. The graph shows both correlations. The top metrics describe Deep XXL.
- **Free rollout** uses four real frames once, then feeds back predictions for all nine fields on the full 3D grid. **Reset** uses four fresh real predecessors for each target, so it only forecasts 2 µs ahead.

Keep `maps/` beside `index.html` for all 16 planes. `midplane.html` works alone for plane 9. `comparison.mp4` shows both free rollouts; `eddies.mp4` shows Deep XXL free rollout and reset.

## Four fixed 1 MW validation clips

Inputs 347–350, targets 351–450. Subtract each plane’s own mean over periodic y at each radius. Compute the normalized dot product with Gkeyll and the ratio of forecast to solver RMS on the 36 × 24 native cells of plane 9. Average the four clip measurements equally. No time interpolation, phase alignment, clipping, masking or test data.

First sampled free-rollout correlation below 0.5:

| Run | Deep XXL | XXL |
|---|---:|---:|
| `00046` | 26 µs | 26 µs |
| `00050` | 34 µs | 24 µs |
| `00226` | 34 µs | 24 µs |
| `00254` | 26 µs | 24 µs |

| Elapsed | Deep XXL correlation | XXL correlation | Deep XXL RMS retained | XXL RMS retained |
|---:|---:|---:|---:|---:|
| 2 µs | 0.999 | 0.996 | 99.9% | 100.1% |
| 8 µs | 0.982 | 0.960 | 99.2% | 99.4% |
| 16 µs | 0.871 | 0.801 | 97.9% | 97.9% |
| 24 µs | 0.640 | 0.424 | 96.2% | 97.1% |
| 32 µs | 0.411 | 0.188 | 98.7% | 104.8% |
| 40 µs | 0.125 | 0.037 | 99.9% | 107.6% |
| 64 µs | 0.104 | 0.098 | 95.8% | 98.2% |
| 200 µs | 0.120 | −0.126 | 113.0% | 102.3% |

**This does not isolate depth.** Both FAFT zero-shift models trained on the same 220 runs for 400,000 AdamW updates. Deep XXL has 12 blocks and 191,632,456 parameters, trained with relative L2, batch 8 and 3.2M targets. The previous viewer uses the six-block, 95,958,088-parameter **MSE** model, batch 4 and 1.6M targets, not the six-block relative L2 control. These clips do not establish a general forecast horizon, physical stability or transport accuracy.

## Reproduction

Use the verified terminal checkpoint `e5/deep-03/xxl-d12-relative-b8/recover/400000.pt` at `e1/.private/eddies/xxl-d12-3.2m/faft-zero.pt`. Check its SHA-256 against the E5 selection record. The previous [XXL cache](eddies.md#reproduce) supplies the comparison. The viewer checks identical timestamps, validation export markers and solver frames before combining the two replays. A separate check against the archived GPU warm runs at their own origins reproduced each of the first two predictions with relative L2 discrepancy below 5.3 × 10⁻⁷ in standardized units.

From `e1/` with authorized inputs, skip prediction if the cache exists:

```sh
umask 077
uv run --locked python -m eddies.predict --model xxl-d12-3.2m --sha256 "$DEEP_SHA256"
uv run --locked python -m eddies.render --model xxl-d12-3.2m --compare xxl-1.6m
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -m results.E5.eddy_alignment --deep --export
```

Omit `--export` to redraw the plot from the public CSV. For movies follow the [Chromium instructions](../E2/eddies.md#reproduction-with-authorized-local-data) with `--model xxl-d12-3.2m`; add `--compare-models` for the two-model movie.

**Private research use only.** Keep fields, predictions, viewers and movies out of Git. Data: Antoine C. D. Hoffmann et al., [Gkeyll TCV Miller scan](https://doi.org/10.5281/zenodo.20146930), [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Respect the dataset’s non-commercial use and authorship terms.
