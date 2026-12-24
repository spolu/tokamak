# E2 · Comparing Gkeyll and neural turbulence movies

[Offline viewer and replay code](../../e1/eddies/) · [1M schedule](../E2d/big/README.md) · [400k schedule](../E2d/double/README.md) · [200k schedule](README.md) · [FAFT zero-shift](../E2d/FAFT.md)

**[XXL 1.6M replay and comparison](../E5/eddies.md):** open `.private/eddies/xxl-1.6m/viewer/index.html#models` from `e1/` for Gkeyll, XXL 1.6M and XL 1M. Each model uses its own training scales.

**Earlier XL 1M replay:** open `.private/eddies/xl-1m/viewer/index.html` from `e1/`. Choose **XL · 400k** on the right or open `index.html#models` for Gkeyll, XL 1M and XL 400k at the same instant. Both models use the selected feedback mode. The labels and graph compare each model to Gkeyll; the top metrics describe XL 1M.

**Inspect electron density fluctuations first.** Each map shows a radial × binormal plane through the same simulation time. Remove the binormal mean at each radius to reveal structures hidden by the density profile. Choose **Compare outlines** on the right, or open `index.html#outlines`. Solid white traces Gkeyll; dashed lime traces FAFT zero-shift. Step through +2, +8 and +16 µs, then switch between free rollout and reset at the same target.

## What the viewer compares

- **Left:** Gkeyll cell averages. The dashed line marks the last closed flux surface. Radius increases outward; the vertical coordinate is periodic. Square cells on screen do not imply equal physical grid spacing.
- **Middle:** FAFT zero-shift XL (28,049,704 parameters), trained at H=1 on one million targets. Full validation reset MSE selected the final checkpoint `e2/big-01/xl/recover/250000.pt`. In free rollout it sees four initial frames once, then feeds back predictions for all nine fields over the full 3D grid. At +10 µs all four input frames are model outputs.
- **Right:** forecast minus Gkeyll. Switch the right map to **One-step reset** to see how well the same weights predict the same target from the preceding four *observed* frames. Reset always predicts just 2 µs ahead, even at the end of the movie.

The comparison uses the independently trained XL 400k endpoint `e2/double-01/xl/recover/100000.pt`, **not** the 400k milestone in the 1M run. Both XL models have the same architecture. Each schedule scales warmup and cosine decay to its own budget. The viewer verifies identical Gkeyll frames, export markers and timestamps before combining predictions.

The earlier XL 400k viewer still compares against M 200k (`e2/matched-01/faft-zero/recover/50000.pt`, 3,615,240 parameters). Both model size and training budget differ in that comparison.

**Gkeyll outlines** and **FAFT outlines** independently control overlays on the heatmaps. Solver contours follow the solver field. Each forecast uses its own fluctuation field, including the alternate forecast when shown. The outlines-only panel compares Gkeyll to the middle forecast regardless of the heatmap toggles. All contours use the same two levels, ±1.5 times the Gkeyll fluctuation RMS over the clip on the selected plane. Holding that threshold fixed makes amplitude loss visible. Contours use the native grid, wrap in y only, and describe excursions, not measured vortex boundaries. No predicted contours appear before the first forecast.

Four validation runs at 1 MW cover both held-out shape groups and both triangularity signs: `00046`, `00050`, `00226`, `00254`. Fixed frame IDs, not selected by forecast quality: input 347–350, targets 351–450. The 100 steps cover 200 µs. Inputs, geometry and controls use the checkpoint’s training transforms. This replay uses FP32 on CPU, not the BF16 full-validation scoring path. The examples illustrate behavior; they do not replace the full validation panel or the E3 transport evaluation. No test cases.

The viewer supports all 16 parallel planes and nine native channels. The default plane is cell 9, centered at +11.25° near the outer midplane. Maps share a symmetric asinh color scale across all times, included models, both prediction modes and their errors for each run, field, view and plane. Bilinear display interpolates between centers, wrapping y only; **Native cells** shows the original samples. Hover to probe a cell across all maps.

The graph measures alignment on the displayed plane. At each time subtract each field’s own mean over y at fixed x. Correlation is the normalized dot product of these two fluctuations, without any phase shift or spatial registration. RMS retained is the forecast fluctuation RMS divided by the solver fluctuation RMS. The RMSE follows the active display (fluctuations or full field). All metrics use the 36 × 24 native cells, not interpolated pixels. Similar RMS alone does not establish that the same structures moved to the right locations.

## What to look for

On plane 9, the mean free-rollout correlation of electron density fluctuations at +16 µs rose from **0.602 to 0.700** with the longer XL schedule. The gain varied by clip. In `00254` correlation rose from 0.486 to 0.789, while in `00050` it fell from 0.672 to 0.617.

**First sampled correlation below 0.5.** XL 1M crossed later than XL 400k in two clips, at the same time in one and earlier in one. These four windows do not establish a population forecast horizon.

| Run | XL 1M | XL 400k | M 200k |
|---|---:|---:|---:|
| `00046` | 22 µs | 18 µs | 12 µs |
| `00050` | 20 µs | 20 µs | 12 µs |
| `00226` | 20 µs | 22 µs | 14 µs |
| `00254` | 26 µs | 16 µs | 12 µs |

**Free-rollout correlation with Gkeyll**

| Elapsed | XL 1M | XL 400k | M 200k |
|---:|---:|---:|---:|
| 2 µs | 0.994 | 0.990 | 0.967 |
| 8 µs | 0.927 | 0.888 | 0.728 |
| 16 µs | 0.700 | 0.602 | 0.239 |
| 20 µs | 0.555 | 0.452 | 0.189 |
| 24 µs | 0.355 | 0.291 | 0.110 |
| 32 µs | 0.182 | 0.140 | −0.026 |
| 64 µs | −0.058 | −0.137 | −0.002 |
| 200 µs | 0.133 | −0.013 | −0.082 |

**Fluctuation amplitude and reset predictions.** At +32 µs XL 1M retained 102.9% of the solver RMS on average, but free-rollout correlation was only 0.182. Similar amplitudes did not imply that individual eddies stayed aligned.

| Elapsed | XL 1M free RMS | XL 400k free RMS | M 200k free RMS | XL 1M reset corr. | XL 400k reset corr. | M 200k reset corr. |
|---:|---:|---:|---:|---:|---:|---:|
| 2 µs | 100.0% | 100.0% | 99.8% | 0.994 | 0.990 | 0.967 |
| 8 µs | 97.2% | 94.5% | 93.6% | 0.994 | 0.991 | 0.970 |
| 16 µs | 96.0% | 88.3% | 90.2% | 0.995 | 0.992 | 0.971 |
| 20 µs | 98.4% | 91.5% | 93.8% | 0.995 | 0.993 | 0.972 |
| 24 µs | 98.3% | 93.0% | 97.3% | 0.994 | 0.993 | 0.971 |
| 32 µs | 102.9% | 89.7% | 97.8% | 0.995 | 0.993 | 0.973 |
| 64 µs | 97.7% | 76.0% | 92.6% | 0.993 | 0.990 | 0.966 |
| 200 µs | 91.0% | 93.3% | 84.9% | 0.994 | 0.992 | 0.973 |

The two time series weight all four clips equally at each time. Reset uses fresh solver history, so its correlation is **not** 200 µs forecast skill.

## Reproduction with authorized local data

Use the SHA-256 values for `faft-zero-xl-1m` and `faft-zero-xl-400k` in the [checkpoint registry](checkpoints.json). From `e1/`, place each verified XL checkpoint under `.private/eddies/<model>/faft-zero.pt` (`xl-1m` or `xl-400k`). The original M checkpoint uses `.private/eddies/faft-zero.pt`. Keep validation exports under `.private/eddies/inputs/v1/validation/<run>/`. The predictor verifies the trusted checkpoint SHA-256, training scales, export markers, file hashes, clocks and contiguous support. It does not retrieve data, train weights, overwrite trajectories or serve a network endpoint.

```sh
umask 077
uv run --locked python -m eddies.predict --model xl-1m --sha256 "$XL_1M_SHA256"
uv run --locked python -m eddies.render --model xl-1m

# Optional: generate 400k trajectories only if absent, then combine.
uv run --locked python -m eddies.predict --model xl-400k --sha256 "$XL_400K_SHA256"
uv run --locked python -m eddies.render --model xl-1m --compare xl-400k
```

Open the generated `viewer/index.html` in the model folder, keeping `maps/` alongside it. Use `--model m-200k` for the original replay or `--model xl-400k --compare m-200k` for the previous comparison. `midplane.html` is self-contained for plane 9. Space plays or pauses; arrow keys step by 2 µs; Shift plus arrow steps by 20 µs. Click the correlation plot to jump. Use `--case 00254` on both commands to build a single example.

For an optional side-by-side video, use an installed Chromium executable and the same local viewer:

```sh
uv run --no-project --python 3.12 --with playwright==1.58.0 --with imageio-ffmpeg==0.6.0 \
  python eddies/movie.py --model xl-1m --chromium "$CHROMIUM"
```

`eddies.mp4` shows the solver, free rollout and one-step reset in sync. Add `--compare-models` to the movie command after rendering with `--compare xl-400k` to create `comparison.mp4` with both free rollouts instead. Playback slows for the first 16 µs of each case. The processing never interpolates in time.

**Private research use only.** Keep all field data, forecasts, rendered pages and media out of Git. Data: Antoine C. D. Hoffmann et al., [Gkeyll TCV Miller scan](https://doi.org/10.5281/zenodo.20146930), [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Follow the dataset’s non-commercial use and authorship terms before any publication, presentation or redistribution.
