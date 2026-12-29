# E5 · Gkeyll vs Deep XL MSE C8

[Viewer code](../../e1/eddies/) · [Aggregate CSV](dxl-mse-c8-eddy-alignment.csv) · [Plot code](eddy_alignment.py) · [Training and physics report](https://github.com/spolu/tokamak/blob/88ea1e109aaa23e9b815e35cc059136cb5be11b4/results/E5/deep-xl/README.md)

**One checkpoint, two forecast modes.** Both use `dxl-mse`, the 12-block FAFT zero-shift model with eight input frames, 96,005,032 parameters and standardized MSE training. This is the 3.2M-target terminal checkpoint used for the physics evaluation. The 2.4M checkpoint had lower one-step MSE, but the terminal model had lower fourth-step MSE.

## Inspect the private replay

From `e1/.private/eddies/dxl-mse-c8-3.2m/`, open:

- `viewer/index.html?run=00050&us=16#forecasts` — Gkeyll, free rollout and one-step reset. Step forward once to see the first forecast based entirely on predicted inputs.
- `viewer/index.html?run=00050&us=16#outlines` — solid white Gkeyll contours and dashed lime model contours. Both use ±1.5 times the solver fluctuation RMS over the clip on the selected plane. These are excursions, not measured vortex boundaries.
- `viewer/index.html` — solver, model and signed error, with nine fields and 16 planes. Keep `maps/` alongside it. `midplane.html` works alone on plane 9.
- `eddies.mp4` — both forecast modes. `outlines.mp4` — Gkeyll, free rollout and their outlines.

**Free rollout** starts with Gkeyll frames 343–350, then feeds back all nine predicted 3D fields. At +16 µs one real frame remains in the input; at +18 µs all eight are predictions. **Reset** always predicts 2 µs ahead from the eight actual frames preceding each target. Both modes use targets 351–450. The first prediction is identical.

## Electron density fluctuations

On plane 9 the mean free-rollout correlation with Gkeyll was **0.746 at +16 µs** and **0.228 at +32 µs**. It first fell below 0.5 at +22 µs in `00046`, `00050` and `00226`, and at +26 µs in `00254`. These are four fixed 1 MW validation clips, not a population forecast horizon.

![Deep XL MSE C8: correlation and RMS retained for free and one-step reset forecasts](dxl-mse-c8-eddy-alignment.png)

| Elapsed | Free correlation | Free RMS retained | Reset correlation |
|---:|---:|---:|---:|
| 2 µs | 0.997 | 99.9% | 0.997 |
| 8 µs | 0.964 | 99.0% | 0.997 |
| 16 µs | 0.746 | 101.4% | 0.998 |
| 18 µs | 0.658 | 103.5% | 0.998 |
| 20 µs | 0.578 | 104.4% | 0.998 |
| 24 µs | 0.364 | 102.1% | 0.998 |
| 32 µs | 0.228 | 103.1% | 0.998 |
| 40 µs | 0.156 | 98.4% | 0.998 |
| 64 µs | −0.088 | 97.6% | 0.997 |
| 200 µs | −0.087 | 122.8% | 0.998 |

Subtract each map’s mean over periodic y at fixed radius. Compute the normalized dot product with Gkeyll and the forecast/solver RMS ratio on the native 36 × 24 cells. Weight the four clips equally. No time interpolation, phase alignment, clipping, masking or test data. During the final 50 steps the free rollout averaged 116.2% of solver RMS but only 0.009 correlation. Amplitude alone does not establish correct eddy locations or transport.

## Reproduction

Place the verified `e5/deep-xl-01/dxl-mse/recover/400000.pt` checkpoint at `.private/eddies/dxl-mse-c8-3.2m/faft-zero.pt` under `e1/`. Use the **terminal** SHA-256 from the training record and authorized validation exports in `.private/eddies/inputs/`. The CPU FP32 replay checks the training roster, startup sampling, transforms, case markers and model architecture. At the archived GPU warm-run origins, the first two predictions matched within 8.1 × 10⁻⁷ relative L2 in standardized units for all four cases.

From `e1/`, skip prediction if the cache exists:

```sh
umask 077
uv run --locked python -m eddies.predict --model dxl-mse-c8-3.2m --sha256 "$DXL_TERMINAL_SHA256"
uv run --locked python -m eddies.render --model dxl-mse-c8-3.2m
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -m results.E5.eddy_alignment --dxl-c8 --export
```

Omit `--export` to redraw the plot from the public CSV. Follow the [Chromium instructions](../E2/eddies.md#reproduction-with-authorized-local-data) with `--model dxl-mse-c8-3.2m`; add `--outlines` for the contour movie.

**Private research use only.** Keep fields, predictions, viewers and movies out of Git. Data: Antoine C. D. Hoffmann et al., [Gkeyll TCV Miller scan](https://doi.org/10.5281/zenodo.20146930), [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Respect the dataset’s non-commercial use and authorship terms.
