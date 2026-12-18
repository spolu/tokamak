# E1 · +8 µs loss versus training compute

Every point measures the **fourth forecast alone**. Starting from eight real frames, append each prediction to the history and drop the oldest frame. Do not feed back observations. All models use the same nine-field train32 normalization and equal run weights.

![Fourth-step train and validation MSE on logarithmic compute and loss axes](lead4-overlay.png)

[Separate panels on linear compute](lead4.png) · [Log-scale plot code](h4_stages.py)

[GPU-minute plot](lead4-gpu.png) · [Aggregate measurements](lead4.csv) · [Plot code](lead4.py) · [Replay method](h4.md) · [H=1 fit](h1.md)

## Matched full validation · 12,480 windows across 16 runs

- At **100,000 predicted frames**, direct H=4 versus H=1: 13.37% higher MSE (1/16 runs lower). This matches predicted frames, not GPU time or optimizer updates.
- With **100,000 additional frames** of H=4 training, continuation versus its H=1 parent: 18.99% lower MSE (16/16 runs lower).
- At the ends of the two H=4 stages, continuation versus direct training: 28.54% lower MSE (16/16 runs lower). The continuation used twice as many total predicted frames.

| Path | Stage updates | Cumulative frames | Training GPU-min | Validation MSE at +8 µs |
|---|---:|---:|---:|---:|
| H=1 | 1,000 | 4,000 | 3.43 | 0.108556 |
| H=1 | 5,000 | 20,000 | 17.18 | 0.108829 |
| H=1 | 10,000 | 40,000 | 34.40 | 0.120478 |
| H=1 | 15,000 | 60,000 | 51.61 | 0.087497 |
| H=1 | 20,000 | 80,000 | 68.82 | 0.077761 |
| H=1 | 25,000 | 100,000 | 86.04 | 0.072779 |
| H=1 → H=4 | 625 | 120,000 | 93.75 | 0.075943 |
| H=1 → H=4 | 1,875 | 160,000 | 109.11 | 0.065915 |
| H=1 → H=4 | 3,125 | 200,000 | 124.47 | 0.058961 |
| Direct H=4 | 625 | 20,000 | 7.74 | 0.092240 |
| Direct H=4 | 1,875 | 60,000 | 23.16 | 0.084779 |
| Direct H=4 | 3,125 | 100,000 | 38.59 | 0.082511 |

The full-panel markers score all eligible four-step windows. Lines show 16 fixed windows per run (512 training, 256 validation), with no smoothing. Random initialization is omitted. The last H=1 checkpoint and the H=4 warm start coincide: their per-run, per-lead and per-field losses agree within tolerance on both fixed panels. These retrospective results do not change checkpoint selection.

All 50 saved H=1 checkpoints were reloaded by SHA-256 on H100s; all six main checkpoints also received full validation. For the H=4 stages, the fourth-step scores come directly from the same rollout evaluator during training. Cumulative predicted frames count one per H=1 training example, four per H=4 example. Training time excludes validation, checkpoint replay, storage and setup. H=1 used an RTX 4500 and H=4 used H100s. No +2 µs restart values are used as +8 µs references.
