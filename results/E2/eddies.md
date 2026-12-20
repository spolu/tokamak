# E2 · Comparing Gkeyll and neural turbulence movies

[Offline viewer and replay code](../../e1/eddies/) · [400k schedule](../E2d/double/README.md) · [200k schedule](README.md) · [FAFT zero-shift](../E2d/FAFT.md)

**XL replay:** open `.private/eddies/xl-400k/viewer/index.html` from `e1/`. Choose **M · 200k** in the right map or open `index.html#models` for Gkeyll, XL and the original M forecast at the same instant. Both use the selected feedback mode. The graph then compares both models to Gkeyll; the top metrics still describe XL.

**Inspect electron density fluctuations first.** Each map shows a radial × binormal plane through the same simulation time. Remove the binormal mean at each radius to reveal structures hidden by the density profile. Choose **Compare outlines** on the right, or open `index.html#outlines`. Solid white traces Gkeyll; dashed lime traces FAFT zero-shift. Step through +2, +8 and +16 µs, then switch between free rollout and reset at the same target.

## What the viewer compares

- **Left:** Gkeyll cell averages. The dashed line marks the last closed flux surface. Radius increases outward; the vertical coordinate is periodic. Square cells on screen do not imply equal physical grid spacing.
- **Middle:** FAFT zero-shift XL (28,049,704 parameters), trained at H=1 on 400k targets. This is the completed 100,000-update checkpoint `e2/double-01/xl/recover/100000.pt`, **not** the 400k milestone in the 1M run. In free rollout it sees four initial frames once, then feeds back predictions for all nine fields over the full 3D grid. At +10 µs all four input frames are model outputs.
- **Right:** forecast minus Gkeyll. Switch the right map to **One-step reset** to see how well the same weights predict the same target from the preceding four *observed* frames. Reset always predicts just 2 µs ahead, even at the end of the movie.

The original M replay uses `e2/matched-01/faft-zero/recover/50000.pt` (3,615,240 parameters, 200k targets). Its viewer stays separate. The combined viewer verifies identical Gkeyll frames and timestamps before adding M. Model size **and** training budget differ.

**Gkeyll outlines** and **FAFT outlines** independently control overlays on the heatmaps. Solver contours follow the solver field. Each forecast uses its own fluctuation field, including the alternate forecast when shown. The outlines-only panel compares Gkeyll to the middle forecast regardless of the heatmap toggles. All contours use the same two levels, ±1.5 times the Gkeyll fluctuation RMS over the clip on the selected plane. Holding that threshold fixed makes amplitude loss visible. Contours use the native grid, wrap in y only, and describe excursions, not measured vortex boundaries. No predicted contours appear before the first forecast.

Four validation runs at 1 MW cover both held-out shape groups and both triangularity signs: `00046`, `00050`, `00226`, `00254`. Fixed frame IDs, not selected by forecast quality: input 347–350, targets 351–450. The 100 steps cover 200 µs. Inputs, geometry and controls use the checkpoint’s training transforms. This replay uses FP32 on CPU, not the BF16 full-validation scoring path. The examples illustrate behavior; they do not replace the full validation panel or the E3 transport evaluation. No test cases.

The viewer supports all 16 parallel planes and nine native channels. The default plane is cell 9, centered at +11.25° near the outer midplane. Maps share a symmetric asinh color scale across all times, included models, both prediction modes and their errors for each run, field, view and plane. Bilinear display interpolates between centers, wrapping y only; **Native cells** shows the original samples. Hover to probe a cell across all maps.

The graph measures alignment on the displayed plane. At each time subtract each field’s own mean over y at fixed x. Correlation is the normalized dot product of these two fluctuations, without any phase shift or spatial registration. RMS retained is the forecast fluctuation RMS divided by the solver fluctuation RMS. The RMSE follows the active display (fluctuations or full field). All metrics use the 36 × 24 native cells, not interpolated pixels. Similar RMS alone does not establish that the same structures moved to the right locations.

## What to look for

On plane 9, XL tracked the electron density fluctuations longer in all four clips. In run order, the first free-rollout correlation below 0.5 came at **+18, +20, +22 and +16 µs** for XL, versus +12, +12, +14 and +12 µs for M. At +32 µs XL retained 89.7% of the fluctuation amplitude on average, yet correlation had fallen to 0.140. These four windows do not establish a population forecast horizon.

| Elapsed | XL free correlation | M free correlation | XL free RMS retained | M free RMS retained | XL reset correlation | M reset correlation |
|---:|---:|---:|---:|---:|---:|---:|
| 2 µs | 0.990 | 0.967 | 100.0% | 99.8% | 0.990 | 0.967 |
| 8 µs | 0.888 | 0.728 | 94.5% | 93.6% | 0.991 | 0.970 |
| 16 µs | 0.602 | 0.239 | 88.3% | 90.2% | 0.992 | 0.971 |
| 32 µs | 0.140 | −0.026 | 89.7% | 97.8% | 0.993 | 0.973 |
| 64 µs | −0.137 | −0.002 | 76.0% | 92.6% | 0.990 | 0.966 |
| 200 µs | −0.013 | −0.082 | 93.3% | 84.9% | 0.992 | 0.973 |

Each entry averages the four displayed plane measurements at that time, weighting the clips equally. Reset uses fresh solver history, so its correlation is **not** 200 µs forecast skill.

## Reproduction with authorized local data

From `e1/`, place the XL checkpoint at `.private/eddies/xl-400k/faft-zero.pt`, optional M at `.private/eddies/faft-zero.pt`, and validation exports under `.private/eddies/inputs/v1/validation/<run>/`. The predictor verifies the trusted checkpoint SHA-256, training scales, export markers, file hashes, clocks and contiguous support. It does not retrieve data, train weights, overwrite trajectories or serve a network endpoint.

```sh
umask 077
uv run --locked python -m eddies.predict --model xl-400k --sha256 "$XL_SHA256"
uv run --locked python -m eddies.render --model xl-400k

# Optional: generate M trajectories only if not already present, then combine.
uv run --locked python -m eddies.predict --model m-200k --sha256 "$M_SHA256"
uv run --locked python -m eddies.render --model xl-400k --compare-m
```

Open the generated `viewer/index.html` in the model folder, keeping `maps/` alongside it. The original viewer uses `--model m-200k`. `midplane.html` is self-contained for plane 9. Space plays or pauses; arrow keys step by 2 µs; Shift plus arrow steps by 20 µs. Click the correlation plot to jump. Use `--case 00254` on both commands to build a single example.

For an optional side-by-side video, use an installed Chromium executable and the same local viewer:

```sh
uv run --no-project --python 3.12 --with playwright==1.58.0 --with imageio-ffmpeg==0.6.0 \
  python eddies/movie.py --model xl-400k --chromium "$CHROMIUM"
```

`eddies.mp4` shows the solver, free rollout and one-step reset in sync. Add `--compare-models` to the movie command after rendering with `--compare-m` to create `comparison.mp4` with both free rollouts instead. Playback slows for the first 16 µs of each case. The processing never interpolates in time.

**Private research use only.** Keep all field data, forecasts, rendered pages and media out of Git. Data: Antoine C. D. Hoffmann et al., [Gkeyll TCV Miller scan](https://doi.org/10.5281/zenodo.20146930), [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Follow the dataset’s non-commercial use and authorship terms before any publication, presentation or redistribution.
