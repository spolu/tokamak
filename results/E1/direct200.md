# E1 · Matched training work: direct H=4 and H=8

**Question.** Does the advantage of [H=1 → H=4](h4.md) persist when both direct models get the same cumulative number of predicted training frames? Predicting four or eight steps costs more per example than predicting one. This comparison matches forward/backward frame count, not exact FLOPs, wall time or distinct origins.

## Design frozen 18 December 2026

| Training path | Batch | Sampled origins | AdamW updates | Predicted frames |
|---|---:|---:|---:|---:|
| [H=1](h1.md) → [H=4](h4.md) | 4 then 8 | 100,000 + 25,000 | 25,000 + 3,125 | 200,000 |
| Direct H=4, new fit | 8 | 50,000 | 6,250 | 200,000 |
| Direct H=8, new fit | 4 | 25,000 | 6,250 | 200,000 |

Both new models start from the same random weights (seed 17), **not** by extending a decayed schedule. Each update predicts 32 frames. AdamW, weight decay 0.01, linear warmup to 0.0003 for 250 updates then cosine decay to 0.00003 at update 6,250. BF16 autocast, FP32 weights, no activation recomputation. Before each fit, run two disposable updates on real training windows to check memory, discard model, optimizer and sampler, then reset seeds. No compiler or custom kernels.

Each example starts with eight real frames. Append model outputs directly. Compute unmasked standardized MSE equally over all leads, fields and cells, with gradients through the complete rollout. Use all 32 training runs. Uniform run then uniform eligible origin, with replacement (sampler seed 117). Different batches and supports mean different draws despite the same seed. H=4 has 26,774 eligible training origins, H=8 has 26,646. Normalization uses train32 only. No test cases.

## Scoring and comparison

- Every 125 updates (4,000 frames) plus initialization: matched +2 µs and four-step measurements on the original fixed train and validation windows. Every 625 updates also score the full eight-step trajectory on fixed windows from the eight-step support, **for both models**.
- At 40k, 100k and 200k predicted frames: full reset +2 µs scores on 26,870 training and 12,528 validation windows, and four-step scores on all **12,480** eligible validation windows. Select by full reset validation MSE, ties to earlier checkpoints. Report the final 200k point independently of selection.
- Compare **+8 µs** using lead four alone from the same 12,480 origins as the [earlier replay](h4.md#retrospective-8-µs-comparison), not the shorter H=8 support. At 200k also compare leads through **+16 µs** and the eight-step average on 12,416 validation windows. Average windows within each run before equal weighting of runs. The validation set has two geometry groups and is not the sealed test panel.
- Publish overlaid train and validation losses against cumulative predicted frames (log scale). Report measured GPU time separately. An advantage over direct H=4 at equal frames would not isolate curriculum alone: the H=1 phase also has more optimizer updates and starting histories.

## Initialization and memory checks

[Fit revision](https://github.com/spolu/tokamak/commit/0d19f7db18b43b09e8a8b53f4695ac775d3ef399) · [Plot code](direct200.py) · [Reproduction and column definitions](../../e1/README.md#matched-200k-fits)

Both H100s used the same verified 90,384,356,533 bytes of input and reproduced the train32 transforms and persistence baselines. With all frames resident, the two-update memory checks peaked at **59.49 GiB for H=4** and **59.27 GiB for H=8**. Both fit without activation recomputation. After resetting the seeds, the two models agreed before training on both fixed panels, by run, lead and field. Initial validation MSE was 1.351127 at +8 µs and 1.348982 at +16 µs.

## Execution

One dedicated Paris dual-H100 SXM worker, one independent process per GPU. Both read the same verified inputs. Store immutable logs and snapshots privately under logical IDs `e1/direct200-01/h4` and `e1/direct200-01/h8`. Log every update and checkpoint every 125 updates. Verify outputs before deleting the worker, 160 GB boot volume, temporary IPv4 and dedicated SSH group. Three and a half hours maximum, €23.26 before tax at planned rates, no automatic replacement.

[Schedule and capacity check](../../e1/forecast/matched.py) · [Training](../../e1/forecast/fit.py) · [Window support](../../e1/forecast/panels.py)
