# E4b · Learning from frame zero

**Completed 23 December 2026.** [Startup and shaping results](README.md) · [All 16 cases](cases.png) · [Short forecasts](forecasts.md) · [Matched scores](forecasts.csv)

**Data engineering, not a new architecture.** Does training on the initial transient let FAFT develop turbulence and recover the effect of shaping from a single Gkeyll initialization? Compare one new nine-field FAFT zero-shift XL 400k fit with the [existing nine-field XL 400k](../E2d/double/README.md). Neither receives the [E4-B third moments](../E4/PLAN.md) or kinetic distributions.

## Training support

`I` is the run's actual frame zero. `0` is an all-zero dynamic tensor **after train32 standardization**, not zero physical density, a repeated initial condition or a learned token. Keep the true geometry and prescribed controls in every example. Each step is nominally 2 µs.

| Target | Four input slots, oldest first |
|---|---|
| G₁ | 0, 0, 0, I |
| G₂ | 0, 0, I, G₁ |
| G₃ | 0, I, G₁, G₂ |
| G₄ | I, G₁, G₂, G₃ |
| Gₜ, t ≥ 5 | Gₜ₋₄, Gₜ₋₃, Gₜ₋₂, Gₜ₋₁ |

Training uses observed histories and the same H=1 objective. Never pad a gap or borrow a preceding run's frames. The original model saw four frames but required **32** to exist, so its first target was G₃₂. The new sampler admits every target from G₁: 96 padded and 896 additional unpadded examples across train32, **26,102 → 27,094** eligible targets. The 48 native training/validation clocks all start at 0 and are contiguous. No change to normalization, split, field exports or training budget. This is a joint test of padding and early transient coverage, not an ablation of padding alone.

Same 28,049,704 parameters, initialization seed 17, physical batch four, 100,000 AdamW updates, original 2% warmup and cosine schedule, BF16 autocast and FP32 parameters/loss. Uniform run then uniform target within run. The same seed need not give the same training targets on different support. A sampler-only replay projects 522 / 505 / 505 draws at G₁ / G₂ / G₃, 13,833 at G₄–G₃₁ and 384,635 later. No special oversampling. Verify the sampler against checkpoints. Keep the original monitors and 32-frame eligibility for all reported reset and four-step evaluations (12,144 / 12,096 validation origins). Publish minimum full reset selections separately; compare the two **actual 400k endpoints**, not checkpoints from 1M schedules.

## Matched evaluation

Use all 16 validation simulations. No test access. Reuse the [frozen original](../E2/checkpoints.json); do not refit it. Both endpoints start once from `[0,0,0,I]`. Append only predictions, with no new observations, synthetic noise, clipping, masking or physical correction. G₅ is the first forecast based entirely on predicted frames. The original model never trained on a null history. This tests whether training for that start helps, not whether one model wins for every initialization.

1. **Startup:** run continuously through each archive's last frame. Primary age-matched comparison uses frames 400–499 (800–998 µs), with A = 300–399, as in [E3B](../E3B/PLAN.md). Compare both models to Gkeyll at identical ages, including the early time histories and edge decay. Keep the frame-500 revision transition separate. The only observed input baseline is I held constant; the three null slots are not physical samples. Zero-variance standardized moments are undefined.
2. **Final windows:** also evaluate the same two startup trajectories on each case's last 100 frames against the previous 100 and the archived target. This matches the time support in [E3 shaping](../E3/shaping.md), not necessarily the same age across cases.
3. **Warm control:** separately initialize the new endpoint on the last four true frames of A for a 200 µs continuation. Reuse the original XL 400k's verified [E3-2](../E3/free-runs.md) trajectory. Compare to the same Gkeyll future, earlier window and four-input baseline. Never splice the warm control into a cold trajectory.

Use the 15 [outboard-midplane diagnostics](../../e1/freerun/startup_metrics.py) at all 34 interior radial cells: density, electron and ion temperatures, relative density and potential RMS, density skewness, turbulent E×B flux and skewness, uncentered E×B flux, density–velocity correlation, radial velocity RMS, both signed species particle fluxes and both conductive heat fluxes. Recompute drift from each trajectory's own potential. Carry five-block jackknife errors, drift and sampling flags. Count nonpositive densities and directional temperatures. Preserve numerical failures, offending frame, time and usable prefix; never give a shortened run a full-window score.

For the eight opposite-triangularity pairs at fixed κ, |δ| and heating power, compare **positive minus negative** statistics. Report direction, magnitude, zero-change and input baselines, earlier Gkeyll variability, matched median and P90 errors and support at edge, separatrix and SOL. Show both geometry groups and pooled results. Flag unresolved signs; the 24 pair–site comparisons are correlated. No model selection or future observations from these comparisons.

## Reproduce the comparison

Use the verified private E0 receipts, full validation exports, previous E3-2 panel and terminal E4b job evidence. Keep private data outside Git. From `e1/`:

```sh
export PYTHONPATH=..
uv run --locked python -B -m results.E4b.compare RECEIPTS FULL E3_PREDICTIONS E3_METADATA E4B_JOB
uv run --locked --with matplotlib==3.11.2 python -B -m results.E4b.plots
uv run --locked --with matplotlib==3.11.2 python -B -m results.E4b.cases
```

`E4B_JOB` holds the audited `complete.json`, `results.json` and `evidence/` folder. `E3_PREDICTIONS` contains the original `faft-zero-xl-400k/<run>.npz` files. The `--cached` option accepts the original verified Figure 11 window cache instead of `FULL`. Neither command launches inference. The tables label common-age cold runs `age`, final-window cold runs `tail` and matched four-frame continuations `warm`. `original` and `trained` refer to the original and expanded-support 400k endpoints respectively. A blank is undefined, never zero. Report support with every comparison, including how many cases have a defined input baseline.

[Training](../../e1/nullstart/fit.py) · [Rollout and measurements](../../e1/nullstart/replay.py) · [Comparison](compare.py) · [Plots](plots.py) · [Sampler tests](../../e1/tests/test_nullstart.py) · [Comparison tests](../../e1/tests/test_nullstart_compare.py). Store raw trajectories and checkpoints privately under `e4b/nullstart-01/xl/`. Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
