# E2 · Comparing Gkeyll and neural turbulence movies

[Offline viewer and replay code](../../e1/eddies/) · [Matched model results](README.md) · [FAFT zero-shift](../E2d/FAFT.md)

**Inspect electron density fluctuations first.** Each map shows a radial × binormal plane through the same simulation time. Remove the binormal mean at each radius to reveal structures hidden by the density profile. Choose **Compare outlines** on the right, or open `index.html#outlines`. Solid white traces Gkeyll; dashed lime traces FAFT zero-shift. Step through +2, +8 and +16 µs, then switch between free rollout and reset at the same target.

## What the viewer compares

- **Left:** Gkeyll cell averages. The dashed line marks the last closed flux surface. Radius increases outward; the vertical coordinate is periodic. Square cells on screen do not imply equal physical grid spacing.
- **Middle:** the selected 3,615,240-parameter **FAFT zero-shift** model (`e2/matched-01/faft-zero/recover/50000.pt`), trained at H=1 on 200k examples. In free rollout it sees four initial frames once, then feeds back predictions for all nine fields over the full 3D grid. At +10 µs all four input frames are model outputs.
- **Right:** forecast minus Gkeyll. Switch the right map to **One-step reset** to see how well the same weights predict the same target from the preceding four *observed* frames. Reset always predicts just 2 µs ahead, even at the end of the movie.

**Gkeyll outlines** and **FAFT outlines** independently control overlays on the heatmaps. Solver contours follow the solver field. Each forecast uses its own fluctuation field, including the alternate forecast when shown. The outlines-only panel compares Gkeyll to the middle forecast regardless of the heatmap toggles. All contours use the same two levels, ±1.5 times the Gkeyll fluctuation RMS over the clip on the selected plane. Holding that threshold fixed makes amplitude loss visible. Contours use the native grid, wrap in y only, and describe excursions, not measured vortex boundaries. No predicted contours appear before the first forecast.

Four validation runs at 1 MW cover both held-out shape groups and both triangularity signs: `00046`, `00050`, `00226`, `00254`. Fixed frame IDs, not selected by forecast quality: input 347–350, targets 351–450. The 100 steps cover 200 µs. Inputs, geometry and controls use the checkpoint’s training transforms. This replay uses FP32 on CPU, not the BF16 full-validation scoring path. The examples illustrate behavior; they do not replace the full validation panel or the E3 transport evaluation. No test cases.

The viewer supports all 16 parallel planes and nine native channels. The default plane is cell 9, centered at +11.25° near the outer midplane. Maps share a symmetric asinh color scale across all times, both prediction modes and their errors for each run, field, view and plane. Bilinear display interpolates between centers, wrapping y only; **Native cells** shows the original samples. Hover to probe a cell across all maps.

The graph measures alignment on the displayed plane. At each time subtract each field’s own mean over y at fixed x. Correlation is the normalized dot product of these two fluctuations, without any phase shift or spatial registration. RMS retained is the forecast fluctuation RMS divided by the solver fluctuation RMS. The RMSE follows the active display (fluctuations or full field). All metrics use the 36 × 24 native cells, not interpolated pixels. Similar RMS alone does not establish that the same structures moved to the right locations.

## What to look for

On plane 9 the electron density patterns initially track Gkeyll, then drift apart. The first sampled free-rollout correlation below 0.5 occurred at +12 µs in three clips and +14 µs in one. By +32 µs the free forecasts retained almost all the fluctuation amplitude on average but no longer located the same structures. This is a description of these four windows, not a population forecast horizon.

| Elapsed | Free correlation | Free RMS retained | Reset correlation |
|---:|---:|---:|---:|
| 2 µs | 0.967 | 99.8% | 0.967 |
| 8 µs | 0.728 | 93.6% | 0.970 |
| 16 µs | 0.239 | 90.2% | 0.971 |
| 32 µs | −0.026 | 97.8% | 0.973 |
| 64 µs | −0.002 | 92.6% | 0.966 |
| 200 µs | −0.082 | 84.9% | 0.973 |

Each entry averages the four displayed plane measurements at that time, weighting the clips equally. Reset uses fresh solver history, so its correlation is **not** 200 µs forecast skill.

## Reproduction with authorized local data

From `e1/`, use the verified checkpoint at `.private/eddies/faft-zero.pt` and validation exports under `.private/eddies/inputs/v1/validation/<run>/`. The predictor verifies the trusted checkpoint SHA-256, training scales, export markers, file hashes, clocks and contiguous support. It does not retrieve data, train weights, overwrite trajectories or serve a network endpoint.

```sh
umask 077
uv run --locked python -m eddies.predict --sha256 "$CHECKPOINT_SHA256"
uv run --locked python -m eddies.render
```

Open `.private/eddies/viewer/index.html` directly, keeping `maps/` alongside it. `midplane.html` is self-contained for plane 9. Space plays or pauses; arrow keys step by 2 µs; Shift plus arrow steps by 20 µs. Click the correlation plot to jump. Use `--case 00254` on both commands to build a single example.

For an optional side-by-side video, use an installed Chromium executable and the same local viewer:

```sh
uv run --no-project --python 3.12 --with playwright==1.58.0 --with imageio-ffmpeg==0.6.0 \
  python eddies/movie.py --chromium "$CHROMIUM"
```

The MP4 shows the solver, free rollout and one-step reset in sync. Playback slows for the first 16 µs of each case. The processing never interpolates in time.

**Private research use only.** Keep all field data, forecasts, rendered pages and media out of Git. Data: Antoine C. D. Hoffmann et al., [Gkeyll TCV Miller scan](https://doi.org/10.5281/zenodo.20146930), [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Follow the dataset’s non-commercial use and authorship terms before any publication, presentation or redistribution.
