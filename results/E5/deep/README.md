# E5 · Double the depth of XXL

**25 December 2026 · Exact restart passed; training pending.** The [second preflight](preflight.md#second-attempt) reproduced the update exactly on all eight ranks, but the measured rate did not fit the remaining time. No production updates on either attempt. The next attempt keeps the strict replay requirements. It allows cuDNN attention under deterministic PyTorch, avoids filling allocations that get fully overwritten, and reads immutable checkpoint ranges concurrently before verifying the complete digest. The extended lease can accommodate the previous timing estimate. Private logical root: `e5/deep-03/`.

**Second attempt · deterministic replay.** This isolated attempt used the same model, initialization, ordered draws, optimizer schedule and exact-restart gate. The [restart checks at that revision](https://github.com/spolu/tokamak/blob/29ffece8845ea4c66edb0ee8107dace4fcbd92df/e1/forecast/e5_repeat.py) required deterministic PyTorch operations, the cuBLAS workspace setting `:4096:8`, ring collectives with the Simple protocol, and no NVLS, CollNet or cuDNN attention. Probe and fit use the same numerical policy. During the two untimed replay steps only, compare each rank's prediction, local and reduced gradients, optimizer and model states before and after the step. No production gradient hooks. The production interval check now requires an explicit physical batch size; otherwise it would have incorrectly checked B8 as B4. This is separate from the first preflight failure. The [regression test](../../../e1/tests/test_e5_repeat.py) covers B4 and both B8 layouts. Private logical root: `e5/deep-02/`.

**First attempt · [Preflight stopped](preflight.md). No production updates.** The next optimizer step after checkpoint restore differed by up to 1.49 × 10⁻⁸ in the weights. This fails the exact restart gate. Both hosts were released. No forecast or physics result for this model.

**Planned comparison.** One new scratch fit: 12 blocks at width 1,024, compared with six in the [original XXL](../PLAN.md). Same nine-field FAFT zero-shift architecture within each block, 32 temporal heads and 512 spatial channels. **191,632,456 parameters** vs 95,958,088. No change to native grid, history or prediction horizon.

| Relative L2 fit | Blocks | Width | Global batch | Targets | Steps | Peak LR |
|---|---:|---:|---:|---:|---:|---:|
| [XXL C](../norms/README.md) | 6 | 1,024 | 4 | 1.6M | 400k | 3.00 × 10⁻⁴ |
| [XL B8](../batch/README.md) | 6 | 544 | 8 | 3.2M | 400k | 4.24 × 10⁻⁴ |
| Deep XXL | 12 | 1,024 | 8 | 3.2M | 400k | 4.24 × 10⁻⁴ |

Compare with C at matched optimizer updates and separately at matched exposure. C holds width fixed but changes batch, LR and training budget. XL B8 matches the optimization schedule but changes both width and depth. Neither comparison isolates depth. Keep the [original XXL MSE endpoint](../endpoints/README.md) as the cold-start transport reference.

## Training contract

Use E5 train220 and validation16. Training-only normalization, seed 17, four inputs, real frame zero and literal standardized null prehistory. Predict the next frame directly. Compute a spatial L2 norm of the standardized residual for each field of each example, divide by the corresponding target L2 norm plus 10⁻⁶ and average the 72 ratios equally. No masking, clipping, additional labels, gradient accumulation or activation recomputation. No sealed tests.

- One ordered stream; combine two consecutive four-target draws before each optimizer step. Split across one independent eight-H100 SXM host, one target per rank. DDP averages gradients once. Compare every 10k-update interval with an independent serial replay and the XL B8 stream.
- BF16 autocast, FP32 parameters and objective. AdamW decay 0.01; 8,000 linear warmup updates to 0.0003 × √2, cosine to 10% of peak. Budget 3.2M targets, 17.70 nominal passes. Log all updates. Save recovery plus fixed monitors every 10k updates, full validation every 50k.
- Verify the original six-block CPU initialization in the locked worker environment before pinning the new 12-block CPU digest. Check all three null histories, loss and gradient parity, memory, timing, checkpoint readback and exact next-update recovery before production. For the FP32 check only, split eight examples into four disjoint pairs, compute their independent gradients without DDP and average explicitly. Compare against BF16 DDP over the same examples. Discard all probe updates.
- One guarded attempt. No production if the measured preflight fails the timing or numerical gates. The first attempt's private checkpoint remains under `e5/deep-01/`; never overwrite it. Verify off-host results before deleting dedicated resources. No shared GPU, controller or scratch disk.

## Evaluation

Use standardized MSE, not the optimizer objective. Report full validation reset at +2 µs, four-step mean and fourth step at +8 µs; full training reset once at termination. Preserve the three-score stopping rule and minimum full reset checkpoint separately from the actual terminal checkpoint. Replay the latter only: 16 warm windows and 16 cold trajectories with common-age and final-window analysis. Measure strict grid and midplane rates, correction MSE, 21 power checks, signed transport, radial support, shaping contrasts and the ion-temperature hole. Keep failures and unavailable metrics explicit. No physical selection or intermediate grid.

[Configuration](../../../e1/xxl_deep.py) · [Objective](../../../e1/xxl_norms.py) · [Probe](../../../e1/forecast/e5_probe.py) · [Tests](../../../e1/tests/test_xxl_deep.py)
